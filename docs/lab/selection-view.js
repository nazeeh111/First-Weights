// Read a small, checked projection of the public experiment. URLs carry
// three integers only. Neither a link nor a chart interaction trains a model.
import {asset} from './source.js'
import {button,esc,fmt,icon,pct,select,signed,token} from './ui.js'
import {publicBase} from './guided.js'
import {render} from './render.js'

const glyph=id=>token(['','A','B','C','D','E','F','G','H','|'][id])
const two=number=>Number(number).toFixed(1)
const scale=x=>x/1e6
const present=x=>x==null?'No split':x===129?'At fork':x
const paper='https://github.com/nazeeh111/First-Weights/blob/main/'
const link=(path,label)=>'<a class="link" href="'+paper+path+'" target="_blank" rel="noopener">'+label+' '+icon('external')+'</a>'

export function dateRoute(hash) {
  if(hash==='#selection')return {}
  const matched=/^#selection\/(740(?:0[1-9]|[12]\d|3[0-2]))\/([1-9]|1\d|2[0-4])\/([1-9]|1\d|2[0-4])$/.exec(hash)
  return matched?{seed:+matched[1],prompt:matched[2]-1,date:matched[3]-1}:null
}

const locationFor=s=>'#selection/'+s.seed+'/'+(s.prompt+1)+'/'+(s.date+1)
const observation=(row,k)=>row.observations.find(s=>s.step===row.events[k])

export function dateCase(data,choice) {
  const row=data.rows.find(r=>r.seed===choice.seed)
  if(!row || ![choice.prompt,choice.date].every(k=>row.eligible.includes(k)))return null
  const i=choice.prompt, t=observation(row,choice.date)
  return {seed:row.seed,prompt:data.prompts[i],step:t.step,
    control:t.b,alternative:t.changed,from:+t.from[i],to:+t.to[i],
    originalP:scale(t.p[i]),changedP:scale(t.alternative[i]),gap:scale(t.gap[i]),
    address:locationFor(choice)}
}

function summary(data) {
  const {own,others,interval,difference}=data.primary
  const n=data.counts.primary
  return `<header class="selection-intro">
    <div class="spread"><span class="caption">Copying · 32 seeds · 24 new prompts</span>
      ${button('lab','Back to lab','prev','link')}</div>
    <h1>When does one update matter?</h1>
    <p>Give branch B a smaller learning rate for just one step. How often does that change its next letter? It depends on how you chose the step.</p>
    <div class="selection-result">
      ${[[own,'At the prompt’s first disagreement','own'],[others,'At a different prompt’s date','other']].map(([p,text,key])=>
        `<div class="rate-result ${key}"><span>${text}</span><strong>${two(p)}%</strong><i aria-hidden="true"><i style="width:${p}%"></i></i></div>`).join('')}
      <div class="selection-gap"><span>Difference in reversal rate</span><strong>${signed(difference,1)} pp</strong>
        <span>95% interval ${two(interval[0])} to ${two(interval[1])} pp</span></div>
    </div>
    <p class="selection-context">Same models, prompts and dates. Only the pairing changes. Each seed gets equal weight across ${n} eligible cases. A different guess can still be wrong.</p>
    </header>`
}

const caption=(s,labels,step)=>labels[s]+' · step '+step
function matrix(data,row,choice) {
  const {prompts}=data
  const {eligible,events}=row
  const cols=eligible.map(i=>observation(row,i))
  const cells=eligible.map((id,r)=>{
    const line=cols.map((s,c)=>{
      const a=s.from[id],b=s.to[id],hit=a!==b
      const active=choice.prompt===id && eligible[c]===choice.date
      const text=prompts[id]+' at step '+s.step+', '+(r===c?'own date':'date from '+prompts[eligible[c]])+
        '. '+(hit?glyph(a)+' changed to '+glyph(b):'Still '+glyph(a))
      return `<td data-i="${r}" data-j="${c}" tabindex="${active?0:-1}" aria-selected="${active}"
        aria-label="${text}" title="${text}" class="${r===c?'own ':''}${hit?'flip':''}"><i aria-hidden="true"></i></td>`
    }).join('')
    return `<tr><th scope="row">${prompts[id]}</th>${line}</tr>`
  }).join('')
  return `<div class="date-viewport"><table role="grid" class="date-matrix" aria-label="One change on branch B. Use arrow keys to select a prompt and date." style="--count:${eligible.length}">
    <thead><tr><th scope="col">Prompt</th>${eligible.map((id,i)=>`<th scope="col" title="${caption(id,prompts,events[id])}"><span>${events[id]}</span></th>`).join('')}</tr></thead>
    <tbody>${cells}</tbody></table></div>`
}

function replayPanel(data,row,choice) {
  const entry=dateCase(data,choice)
  const {from,to,prompt,step,originalP,changedP,gap}=entry
  const same=choice.prompt===choice.date
  const rowText=choice.prompt===choice.date?'This prompt set the date.':
    'The date comes from '+data.prompts[choice.date]+'.'+(step===row.events[choice.prompt]?' Both split on this step.':'')
  const columns=row.eligible.map(i=>[i,caption(i,data.prompts,row.events[i])])
  return `<section class="date-probe" aria-label="Test a prompt and date">
    <div class="spread"><h2>Inspect one update</h2>
      ${select('seed','Seed',data.rows.map(r=>[r.seed,r.seed]),choice.seed,'id="date-seed"')}</div>
    <div class="date-selectors">
      ${select('prompt','Test prompt',row.eligible.map(i=>[i,data.prompts[i]]),choice.prompt,'id="date-prompt"')}
      ${select('date','Take the date from',columns,choice.date,'id="date-source"')}</div>
    <div class="date-switch" role="group" aria-label="Choose which date to test">
      ${button('ownDate','Own date',null,'','aria-pressed="'+same+'"')}
      ${button('otherDate',same?'Try another date':'Next other date',null,'','aria-pressed="'+!same+'"')}
    </div>
    <div class="date-focus" role="status" aria-atomic="true">
      <div class="spread"><span>Step <b>${step}</b></span><span>${rowText}</span></div>
      <div class="date-prompt"><bdi>${prompt}</bdi><span>Target <bdi>${prompt[2]}</bdi></span></div>
      <div class="date-comparison">
        <div><small>Usual rate · 0.005</small><bdi>${glyph(from)}</bdi></div>
        ${icon('arrow')}
        <div><small>One step · 0.001</small><bdi>${glyph(to)}</bdi></div>
        <strong>${from===to?'Same winner':'Winner changed'}</strong>
      </div>
      <p>P(${glyph(from)}) went from <b>${pct(originalP)}</b> to <b>${pct(changedP)}</b>. Before the change, the top two letters were ${fmt(100*gap,2)} percentage points apart.</p>
    </div>
    <div class="date-tools">
      ${button('repeatDate','Train and check step '+step,'play','primary')}
      ${button('shareDate','Copy link','share','secondary')}</div>
    <p class="small">Train both branches from random weights on this device. The lab rewinds to this step and checks both predictions against the published result.</p>
    <div id="date-link"></div></section>`
}

function methods(data,fixed) {
  const {counts,gap,shift,primary}=data
  return `<details class="selection-method">
    <summary>How were the dates matched?</summary>
    <p>Each seed trained on repeating loops for 128 shared steps. A then used 0.001 and B used 0.005 for 32 steps with identical data order. We inspected 24 previously unseen seven-letter prompts after every step.</p>
    <p>For each prompt, find the first step at which A and B chose different letters. On that step, restart B from its previous weights, replay its batch at A’s rate and check whether B’s top letter changes. Each diagonal cell uses a prompt’s own date. The other cells test the same prompt at every other prompt’s date, including coincident dates.</p>
    <p>Of ${counts.total} prompt histories, ${counts.none} had no disagreement through step 160. Another ${counts.immediate} disagreed on the first update after the fork. We exclude them because using A’s rate then reproduces A exactly. Every remaining prompt contributes once to each average within a seed.</p>
    <p>All ${primary.positive} of ${primary.seeds} seeds had a higher reversal rate on the diagonal. We resampled whole seeds 10,000 times to estimate uncertainty. The interval measures variation across seeds on these prompts. The dates and prompts can repeat across cells.</p>
    <h3>A close race is easier to flip</h3>
    <p>The top two letters were ${fmt(gap.own,2)} percentage points apart on average on a prompt’s own date, versus ${fmt(gap.others,2)} elsewhere. The average absolute probability movement for B’s original winner was ${fmt(shift.own,2)} versus ${fmt(shift.others,2)} points.</p>
    <p>The one-step substitution is controlled. The smaller margin is an association. Selecting a disagreement can make reversals look especially common. These results concern these small models and prompts.</p>
    <h3>What if we had fixed the endpoint?</h3>
    <p>In a separate study of ${fixed.primary.seeds} seeds on BEACHBE, changing only the last rate at step 137 flipped ${fixed.primary.byPosition.at(-1).reversals} winners. At the first disagreement it flipped ${fixed.last.length} of ${fixed.firstDisagreements}. The planned comparison of early and late changes was inconclusive.</p>
    <div class="actions">${link('research/selection-plan.md','Protocol')}${link('results/selection.csv','Per-prompt CSV')}${link('results/selection.json','Raw measurements')}${link('research/decision.md','Study and limitations')}</div>
    </details>`
}

export async function loadDates() {
  const fetchResult=async id=>{
    const response=await asset('./runs/'+id+'.json')
    if(!response.ok)throw Error('Cannot open the study. Try the offline lab or reload the page.')
    return response.json()
  }
  const [data,fixed]=await Promise.all(['selection','decision'].map(fetchResult))
  if(data.protocol!=='3e609bddc8b673a416f155328d2d3f5d67f88097' || data.rows.length!==32 || data.prompts.length!==24 ||
    data.prompts.some(p=>!(/^[A-H]{7}$/).test(p)))throw Error('Check the installed selection report.')
  return {data,fixed}
}

// A roving grid exposes a single keyboard stop. Coordinates change the
// readout without discarding the user's focus, viewport or pointer capture.
export function mountDates(root,{data,fixed},initial,train,notify) {
  let row=data.rows.find(r=>r.seed===initial.seed)??data.rows[0]
  let choice=dateCase(data,initial)?initial:{seed:row.seed,prompt:row.eligible[0],date:row.eligible[0]}
  const table=()=>root.querySelector('.date-matrix')
  const panel=()=>root.querySelector('#date-probe')
  root.innerHTML='<article class="date-study">'+summary(data)+
    '<div class="date-stage"><section class="matrix-panel"><h2>Which predictions flip?</h2>'+
    '<p>Each row tests one prompt. Follow it across dates chosen by the other prompts.</p>'+
    '<div class="date-key"><span><i></i> Changed</span><span><i></i> Same</span><span><i></i> Own date</span></div>'+
    '<div id="date-chart"></div><div id="date-count"></div></section><div id="date-probe"></div></div>'+
    methods(data,fixed)+'</article>'
  function draw(focus=false) {
    if(table()?.dataset.seed!==String(row.seed)) {
      root.querySelector('#date-chart').innerHTML=matrix(data,row,choice)
      table().dataset.seed=row.seed
      const n=row.eligible.length
      root.querySelector('#date-count').innerHTML=`Seed ${row.seed} · ${row.ownCount} of ${n} own dates changed the winner. Across other prompts’ dates, ${row.otherCount} of ${n*(n-1)} changed it.`
    }
    const k=row.eligible.indexOf(choice.prompt), l=row.eligible.indexOf(choice.date)
    const old=table().querySelector('[tabindex="0"]')
    old.tabIndex=-1
    old.setAttribute('aria-selected','false')
    const cell=table().querySelector(`[data-i="${k}"][data-j="${l}"]`)
    cell.tabIndex=0
    cell.setAttribute('aria-selected','true')
    for(const h of table().querySelectorAll('th.current'))h.classList.remove('current')
    table().rows[0].cells[l+1].classList.add('current')
    table().rows[k+1].cells[0].classList.add('current')
    render(panel(),replayPanel(data,row,choice))
    for(const sel of panel().querySelectorAll('select'))sel.value=choice[sel.name]
    if(focus)cell.focus({preventScroll:true})
    if(focus)cell.scrollIntoView({block:'nearest',inline:'nearest'})
    if(location.protocol!=='file:' && location.hash.startsWith('#selection'))
      window.history.replaceState(null,'',locationFor(choice))
  }

  const controller=new AbortController()
  const opts={signal:controller.signal}
  const article=root.querySelector('article')
  article.addEventListener('change',event=>{
    const {name,value}=event.target
    if(name==='seed') {
      row=data.rows.find(r=>r.seed===+value)
      choice={seed:row.seed,prompt:row.eligible[0],date:row.eligible[0]}
    } else if(name==='prompt'){
      if(choice.prompt===choice.date)choice.date=+value
      choice.prompt=+value
    } else if(name==='date')choice.date=+value
    else return
    draw()
  },opts)
  article.addEventListener('keydown',event=>{
    if(!event.target.matches('.date-matrix td'))return
    const {eligible}=row
    let i=eligible.indexOf(choice.prompt),j=eligible.indexOf(choice.date)
    if(event.key==='ArrowLeft')j--
    else if(event.key==='ArrowRight')j++
    else if(event.key==='ArrowUp')i--
    else if(event.key==='ArrowDown')i++
    else if(event.key==='Home')j=0
    else if(event.key==='End')j=eligible.length-1
    else return
    event.preventDefault()
    if(eligible[i]==null || eligible[j]==null)return
    choice.prompt=eligible[i]
    choice.date=eligible[j]
    draw(true)
  },opts)
  article.addEventListener('click',async event=>{
    const cell=event.target.closest('.date-matrix td')
    if(cell) {
      choice.prompt=row.eligible[+cell.dataset.i]
      choice.date=row.eligible[+cell.dataset.j]
      return draw(true)
    }
    const action=event.target.closest('[data-action]')?.dataset.action
    if(!['ownDate','otherDate','repeatDate','shareDate'].includes(action))return
    event.preventDefault()
    event.stopPropagation()
    if(action==='repeatDate')return train(dateCase(data,choice))
    if(action==='shareDate') {
      const url=publicBase()+locationFor(choice)
      try{await navigator.clipboard.writeText(url);notify('Link copied. Only public study coordinates are included.')}
      catch{
        if(!article.isConnected)return
        panel().querySelector('#date-link').innerHTML='<label>Copy study link<input readonly value="'+esc(url)+'"></label>'
        panel().querySelector('#date-link input').select()
      }
      return
    }
    if(action==='ownDate')choice.date=choice.prompt
    else {
      const {eligible}=row
      let at=eligible.indexOf(choice.date)
      do {at=(at+1)%eligible.length}while(eligible[at]===choice.prompt)
      choice.date=eligible[at]
    }
    draw()
  },opts)
  draw()
  return ()=>controller.abort()
}
