import { icon,esc,num,fmt,signed,pct,select,number,chip } from './ui.js'
import { channelLayout } from './channel-panel.js'
import { pigments,drawPlanet } from './planet.js'
import { render } from './render.js'

const sides=['A','B']
const names={A:'Free',B:'Protected'}
const action=(id,label,glyph='',cls='link',attrs='')=>
  `<button type="button" data-studio="${id}" class="${cls}" ${attrs}>${glyph?icon(glyph):''}${label}</button>`
const small=(id,title,glyph)=>action(id,'',glyph,'icon-only',`title="${title}" aria-label="${title}"`)
const tab=(id,label,on,attrs='')=>action(id,`<span>${label}</span>`,'','v-tab',`aria-pressed="${on}" ${attrs}`)
const percent=v=>v===0?'0%':v<.0001?'<0.01%':v<.01?fmt(100*v,2)+'%':v>.9995&&v<1?'>99.9%':pct(v)
const word=v=>v?.text.trim()||JSON.stringify(v?.text??'')
const printed=v=>'<bdi>'+esc(word(v))+'</bdi>'
const answer=(pack,i,q)=>q.best<0?pack.rows[i].top[0]:pack.labels[q.best]
const swatch=(j)=>`<i class="pigment" aria-hidden="true" style="--ink:${pigments[j]??'#868d9d'}"></i>`
const meter=(p,color)=>`<span class="v-meter" aria-hidden="true"><i style="width:${Math.max(0,Math.min(100,p*100))}%;background:${color}"></i></span>`
const roles=shared=>shared?{teach:'Vela',test:'New phrases',guard:'Earth',check:'New Earth phrases'}:
  {teach:'Practice',test:'Test',guard:'Protected',check:'Control'}
const label=(row,shared)=>roles(shared)[row.role]

export function worldRows(pack,id){
  const {subject,role}=pack.rows[id]
  const group=j=>pack.rows.flatMap((r,i)=>r.role===role&&r.subject===j?[i]:[])
  const slot=group(subject).indexOf(id)
  return pack.subjects.map((_,j)=>{
    const matches=group(j)
    return matches[slot]??matches[0]
  })
}

function settings(model) {
  const {config,view}=model
  return `<details class="v-options"><summary>${icon('controls')} Training setup</summary>
    <form id="v-config"><div class="v-config">
      ${number('rank','Adapter rank',config.rank,1,32)}
      ${number('rate','Learning rate',config.rate,.0001,2,'any')}
      ${number('momentum','Momentum',config.momentum,0,.99,'any')}
      ${number('steps','Steps',view.steps,1,128)}
      ${number('seed','Seed',config.seed,0,4294967295)}
      <button class="secondary">Apply &amp; restart</button></div>
      <p>Larger ranks add trainable directions. The rate sets update size and momentum carries part of each update forward. Both branches start from the same seed.</p>
    </form></details>`
}

function choices({shared,pack,config}){
  return pack.subjects.map((subject,i)=>{
    const target=config.targets[i]
    return `<label class="v-pick" style="--ink:${shared?pigments[target]:'var(--control)'}"><span>${esc(subject.name)}</span>
      <span>${shared?swatch(target):''}<select aria-label="Teach ${esc(subject.name)}" data-lesson="${i}">
      ${pack.labels.map((l,j)=>`<option value="${j}"${j===target?' selected':''}>${esc(word(l))}</option>`).join('')}
      </select></span></label>`
  }).join('')
}

const sourceName=({shared,pack})=>shared?'SmolLM2-1.7B':esc(pack.model.name)
function readoutStory({pack,config,indices,scales,guards,shared,omit}){
  const {width,vocab,parameters}=pack.model
  const active=config.rank*(width+pack.labels.length)
  const factorCount=config.rank*(width+vocab)
  return `<h2>What’s actually training?</h2>
    <p>The browser trains two small LoRA adapters on the final word predictor of ${shared?'SmolLM2-1.7B':esc(pack.model.name)}. The decoder’s ${num(parameters)} parameters stay frozen. Each prompt has a measured vector of ${num(width)} numbers and its original scores. A step uses all ${indices.teach.length} practice prompts${omit<0?'':' with one loss term set to zero'}.</p>
    <p>A and B get the same answers, optimizer and starting weights. B projects the inputs away from ${guards} independent directions measured on the protected prompts. Their scores should stay fixed up to rounding. Both branches rescale their own practice vectors. New control phrases test how far that protection extends.</p>
    <p>Each adapter has ${num(active)} adjustable entries across the hidden projection and ${pack.labels.length} output rows. The PEFT file stores ${num(factorCount)} entries including fixed zeros. Predictions compete with the entire vocabulary of ${num(vocab)} tokens. ${shared?'The picture represents words. Gray means a different token won.':''}</p>
    <details><summary>Equations and normalization</summary>
    <p>For hidden vector <code>h</code>, use <code>x = P h / s</code>. For A, <code>P = I</code>. For B, <code>P = I − QQᵀ</code> with an orthonormal basis of protected vectors. The root mean square practice norms before dividing are <code>${fmt(scales.A,5)}</code> and <code>${fmt(scales.B,5)}</code>.</p>
    <p>Only chosen rows receive <code>Δz = B₂ A₁ x</code>. The first factor begins at zero. The second is seeded. The loss is <code>mean(log Σ exp z − z[goal])</code> in nats. We keep the log sum over unchanged logits and include it in every softmax.</p>
    <p>The raw gradient passes through global norm clipping at 1, then momentum SGD. The first factor is stored as <code>A₁ = C X</code> for the practice matrix X. Every update is in its row span. Export folds the projection and scale into a standard adapter on <code>lm_head</code>.</p></details>`
}

function tools(m){
  return `<div class="v-tools">
    ${action('own','Local model','cpu','secondary')}
    ${action('open','Open','import','secondary','title="Open a lesson or local measurements"')}
    <input type="file" id="v-file" accept=".json,application/json" hidden>
    ${action('save','Save','save','secondary','title="Download a resumable lesson"')}
    ${m.linkable?action('share','Share','share','secondary'):''}
    ${action('download','Export adapter','export','secondary')}
    </div>`
}

function controls(m){
  return `<div class="v-training">
    <div class="v-transport">
      <div class="v-buttons">
        ${action('go','Train both','play','primary')}
        ${small('prev','Go back one training step','prev')}
        ${small('next','Advance one training step','next')}
        ${small('end','Finish training immediately','end')}
      </div>
      <div class="v-time"><span id="v-progress"></span>
        ${select('pace','<span class="sr-only">Training speed</span>',[[1,'1×'],[.25,'¼×'],[2,'2×'],[4,'4×']],1,'id="v-pace"')}
      </div>
    </div>
    <div class="v-graph">
      <div class="v-caption"><span id="v-y"></span><span id="v-key"></span></div>
      <div id="v-plot"></div>
      <input aria-label="Training step" id="v-scrub" type="range" min="0" max="${m.view.steps}" value="${m.view.pass}">
      <div class="v-ticks"><span>0 · Frozen</span><span>${m.view.steps} steps</span></div>
    </div>
    <div class="v-compare" role="group" aria-label="Shown adapter" id="v-compare"></div>
  </div>`
}

export function designStudio(m){
  const {shared,pack,omit,indices}=m
  const title=shared?'Teach a 1.7B model':m.badge?'Does a bigger model learn faster?':esc(pack.name)
  const target=shared?'Choose four colors for Vela. Can the model learn them without changing its answers about Earth?':
    m.badge?'Give Moon and Sun a badge color. Switch model sizes at the same step, then test a new phrasing.':'Set one answer per subject. Compare what each adapter learns and which old predictions change.'
  return `<section class="vela ${shared?'v-public':'v-personal'}" style="--subjects:${pack.subjects.length}">
    <div class="v-intro">
      <div><h1>${title}</h1><p>${target}</p></div>
      ${tools(m)}
    </div>
    ${m.badge?`<div class="v-choose-model"><strong>Frozen base</strong><div class="v-tabs" role="group" aria-label="Base model">${[135,1700].map(size=>tab('badge',size===135?'135M':'1.7B',size===m.badge,'data-size="'+size+'"')).join('')}</div><span>Same questions, settings and step. These checkpoints differ in architecture and pretraining too.</span></div>`:''}
    <div id="v-share" hidden></div>
    <aside id="v-warning" role="alert" hidden></aside>
    <div class="v-board">
      <div class="v-design">
        <div class="v-cap"><h2>${shared?'Your Vela':'Your lesson'}</h2>
          <div class="actions">${action('undo','Undo','undo','link','hidden')}${action('shuffle',shared?'Remix colors':'Shuffle','fork')}</div>
        </div>
        ${shared?'<canvas class="v-land" width="432" height="176" role="img" id="v-want"></canvas>':''}
        <div class="v-words" id="v-choices">${choices(m)}</div>
      </div>
      <div class="v-predict">
        <div class="v-cap">
          <h2 id="v-view">Predictions</h2>
          <div class="v-tabs" role="group" aria-label="Prompt set" id="v-roles"></div>
        </div>
        ${shared?'<canvas class="v-land" width="432" height="176" role="img" id="v-now"></canvas>':''}
        <div class="v-words" id="v-picks"></div>
      </div>
      <div id="v-pair" class="v-pair"></div>
      ${controls(m)}
    </div>
    <div class="v-message">
      <div id="v-progress-note"></div>
      <div class="actions">${action('split','First split','fork','link','hidden')}${action('test','Try new phrases','arrow')}</div>
    </div>
    <div class="v-live sr-only" role="status" aria-atomic="true"></div>
    ${omit>=0?`<div class="v-mask"><p>Both branches omit the loss for “${esc(pack.rows[indices.teach[omit]].prompt)}”.</p>${action('restore','Restore example','undo')}</div>`:''}
    <section id="v-challenge" tabindex="-1" hidden></section>
    <div class="v-methods">
      <span title="Cached features, local CPU updates">${icon('cpu')}${sourceName(m)} · output adapter</span>
      <span>Frozen model · ${num(pack.rows.length)} cached prompts</span>
      ${shared&&omit===-1?action('challenge','Test 32 fresh prompts','study'):''}
      ${shared?action('badge','Compare model sizes','lora','link','data-size="135"'):''}${settings(m)}
    </div>
    ${channelLayout(m)}
    <div id="v-inspect" class="v-inspect" tabindex="-1">
      <section class="v-focus">
        <div class="v-cap"><h2>What comes next?</h2>
          ${action('cycle','Another prompt','next')}</div>
        <label class="v-probe"><span class="sr-only">Inspect prompt</span><select id="v-prompt">
          ${pack.rows.map((r,i)=>`<option value="${i}">${esc(label(r,shared))} · ${esc(r.prompt)}</option>`).join('')}
        </select></label>
        <div id="v-focus"></div>
      </section>
      <section class="v-reason">
        <div class="v-cap"><h2>What changed?</h2>${action('why','Trace this answer','arrow')}</div>
        <div id="v-report"></div>
      </section>
    </div>
    <section id="v-delta" tabindex="-1" hidden></section>
    <section id="v-help">
      <div>${readoutStory(m)}</div>
      <div><h2>Take it further</h2>
      <p>Save a file to reopen both branches at this step. Export the selected adapter to try it with your local model in PEFT. Keep it separate from tied input embeddings.</p>
      <p>${m.linkable?'Change a target to restart both copies. Share a link to this exact lesson.':'Sharing is disabled for local imports. Use Save for a portable lesson.'} All updates run here.</p>
      <div class="actions">${action('own','Use your own model','import','secondary')}
        ${!shared?action('public','Back to Vela','undo'):''}
        <button type="button" data-action="build" class="link">Classify my own data ${icon('arrow')}</button>
        <button type="button" data-action="lora" class="link">Train attention layers ${icon('arrow')}</button>
      </div>
      </div>
    </section>
  </section>`
}

function chart(m){
  const {view,trajectory}=m, {pass,id,steps}=view
  const values=(side,d)=>d[side].answers[id].goal
  const line=side=>trajectory.map((d,index)=>
    fmt(index/steps*600,1)+','+fmt(4+54*(1-values(side,d)),2)).join(' ')
  const x=pass/steps*600
  const markers=sides.map(s=>`<path d="M${x-3},${4+54*(1-values(s,trajectory[pass]))}h6" stroke="var(--${s.toLowerCase()})" stroke-width="6" stroke-linecap="round"/>`).join('')
  return `<span class="v-axis" aria-hidden="true"><span>100%</span><span>0%</span></span>
    <svg viewBox="0 0 600 62" preserveAspectRatio="none" aria-hidden="true" fill="none">
      <path d="M0 4H600 M0 31H600 M0 58H600" stroke="#353b45" stroke-width=".85" stroke-dasharray="3 4"/>
      <path d="M${x} 0V62" stroke="#78848c" vector-effect="non-scaling-stroke"/>
      <polyline points="${line('A')}" stroke="var(--a)" stroke-width="2" vector-effect="non-scaling-stroke"/>
      <polyline points="${line('B')}" stroke="var(--b)" stroke-dasharray="5 3" stroke-width="2" vector-effect="non-scaling-stroke"/>
      ${markers}
    </svg>`
}

function comparison(m){
  const {side,pass}=m.view
  return `<div class="v-thead"><span>View</span><span>Learned</span><span>Test</span><span>${m.shared?'Earth':'Guard'} Δ</span></div>`+
    sides.map(s=>{
      const {teach,test,guard}=m.trajectory[pass][s].metrics
      const count=(measure,n=measure.hits)=>n+'/'+measure.n
      const row=`<span>${chip(s)}${names[s]}</span><b>${count(teach)}</b><b>${count(test)}</b><b>${count(guard,guard.flips)}</b>`
      const hint='<span class="sr-only">Practice matches, test matches and protected predictions changed</span>'
      return action('side',row+hint,'','v-side '+s,`aria-pressed="${side===s}" data-side="${s}"`)
    }).join('')
}

function wordCell(m,id){
  const {shared,pack,trajectory,view,config}=m
  const {side,pass}=view
  const q=trajectory[pass][side].answers[id], row=pack.rows[id]
  const selected=row.subject===pack.rows[view.id].subject
  const display=answer(pack,id,q)
  const goal=pack.labels[config.targets[row.subject]]
  const item=pack.subjects[row.subject].name
  const original=trajectory[0][side].answers[id]
  const earth=['guard','check'].includes(row.role)
  const matches=earth?original.top===q.top:q.hit
  const summary=esc(earth?(matches?'Unchanged.':'Changed from '+word(answer(pack,id,original))+'.'):'Goal '+word(goal)+'.')
  return `<button data-studio="subject" class="v-cell ${side}" aria-pressed="${selected}"
    title="${esc(row.prompt)}" data-id="${id}">
    <span>${esc(item)}${matches?icon('check'):''}</span>
    <strong>${shared?swatch(q.best):''}${printed(display)}</strong><span class="v-prob">${esc(percent(q.p))}</span>
    <span class="sr-only">${summary}</span>
  </button>`
}

function pickButtons(m){
  const {role}=m.pack.rows[m.view.id]
  return Object.entries(roles(m.shared)).map(([type,text])=>
    tab('set',text,role===type,`data-set="${type}"`)).join('')
}

function inspector(m){
  const {pack,config,trajectory,view}=m,{side,id,pass}=view
  const q=trajectory[pass][side].answers[id],row=pack.rows[id]
  const target=config.targets[row.subject]
  const entries=pack.labels.map((l,j)=>({token:l,p:q.probs[j]}))
    .concat(row.top.map(token=>({token,p:q.rest*Math.exp(token.score-row.other)})))
    .sort((a,b)=>b.p-a.p||a.token.id-b.token.id)
  const primary=entries.slice(0,4)
  const goal=entries.find(x=>x.token.id===pack.labels[target].id)
  if(!primary.includes(goal))primary.push(goal)
  return `<div class="v-example">${esc(row.prompt)} <strong>${printed(answer(pack,id,q))}</strong></div>
    <div class="v-candidates ${side}">${primary.map(({token,p})=>`<div>
      <span>${printed(token)}${token.id===goal.token.id?'<small>Goal</small>':''}</span>
      ${meter(p,'var(--series)')}<span class="v-prob">${esc(percent(p))}</span>
    </div>`).join('')}</div>
    <p class="small">Top four${primary.length===5?' plus the goal':''} · Other tokens ${esc(percent(Math.max(0,1-primary.reduce((t,x)=>t+x.p,0))))} · ${num(pack.model.vocab)} total</p>`
}

export function firstSplit(m){
  const {id}=m.view
  return m.trajectory.find(row=>row.A.answers[id].top!==row.B.answers[id].top)?.pass
}

function report(m){
  const {pack,trajectory,view}=m,{side,id,pass}=view
  const {metrics,gradient,clip,answers}=trajectory[pass][side], {teach,test,guard,check}=metrics
  const base=trajectory[0][side].answers[id], current=answers[id]
  const prior=answer(pack,id,base), wordNow=answer(pack,id,current)
  const split=firstSplit(m)
  const first=trajectory.find(row=>row[side].answers[id].hit)?.pass
  const jump=(step,message)=>action('jump',message,'','link',`data-step="${step}"`)
  const result=(title,v)=>`<div><span>${title}</span><b>${v}</b></div>`
  return `<div class="v-change"><span>Frozen ${printed(prior)} ${esc(percent(base.p))}</span>${icon('arrow')}<span>${side} ${printed(wordNow)} ${esc(percent(current.p))}</span></div>
    <div class="v-metrics">
      ${result('Practice loss',fmt(teach.loss)+' nats')}${result('Test loss',fmt(test.loss)+' nats')}
      ${result('Protected drift',esc(percent(guard.tv)))}${result('Unseen control drift',esc(percent(check.tv)))}
      ${result('Gradient norm',fmt(gradient))}${result('Clip factor',fmt(clip))}
    </div>
    <div class="v-jumps">${first!=null?jump(first,'First goal at '+first):'<span>Goal not reached on this prompt.</span>'}
      ${split!=null?jump(split,'First split at '+split):'<span>No split recorded yet.</span>'}</div>
    <p class="small">Drift is the average probability mass that moved across the whole vocabulary. A top word can stay the same while its probability changes.</p>`
}

function story(m){
  const {view,shared,config,pack,trajectory}=m
  const {pass,id,side}=view
  if(!pass)return 'Both adapters start from the same model. B protects '+(shared?'four Earth prompts.':'the selected control prompts.')
  const {metrics}=trajectory[pass][side], {guard,check}=metrics
  const role=pack.rows[id].role
  if(role==='guard'||role==='check'){
    return `${side} changed ${guard.flips} protected predictions and ${check.flips} unseen control predictions. Even the same word can shift in probability.`
  }
  const target=config.targets[pack.rows[id].subject]
  const start=trajectory[0][side].answers[id], end=trajectory[pass][side].answers[id]
  const prefix=role==='test'?'On this new phrase':'On this prompt'
  return `${prefix}, ${side} moved ${printed(pack.labels[target])} from ${esc(percent(start.goal))} to ${esc(percent(end.goal))}. `+
    (end.hit?'It now wins.':'Top word now '+printed(answer(pack,id,end))+'.')
}

export function paintStudio(root,m,playing,undo){
  const find=key=>root.querySelector(key)
  const put=(id,html)=>render(find('#v-'+id),html)
  const {shared,pack,trajectory,config,view}=m
  const {pass,id,side,steps}=view
  const row=pack.rows[id]
  const ids=worldRows(pack,id)
  if(shared){
    const best=ids.map(i=>trajectory[pass][side].answers[i].best)
    const describe=values=>values.map((value,j)=>pack.subjects[j].name+' '+(value<0?'unassigned':word(pack.labels[value]))).join(', ')
    drawPlanet(find('#v-want'),config.targets,'Goal. '+describe(config.targets))
    drawPlanet(find('#v-now'),best,`Model ${side}, ${label(row,true)}. `+describe(best))
  }
  const live=trajectory.length===pass+1
  const {A,B}=trajectory[pass]
  const shown=m.trajectory[pass][side].answers
  const unassigned=shared&&ids.some(j=>shown[j].best<0)
  put('view',`${side} · ${names[side]}`)
  put('pair',`<span class="v-question">${esc(row.prompt)} …</span>
    <div class="v-responses" role="group" aria-label="Switch prediction">${sides.map(s=>{
      const q=trajectory[pass][s].answers[id]
      return action('side',chip(s)+printed(answer(pack,id,q))+' <span>'+esc(percent(q.p))+'</span>','','v-response '+s,
        `data-side="${s}" aria-pressed="${s===side}"`)
    }).join('')}</div>${unassigned?'<span class="small">Gray means a different word won.</span>':''}`)
  const challenge=find('[data-studio=challenge]')
  if(challenge)challenge.disabled=!pass
  put('roles',pickButtons(m))
  put('picks',ids.map(i=>wordCell(m,i)).join(''))
  put('compare',comparison(m))
  put('progress-note',story(m))
  const go=find('[data-studio=go]')
  const title=playing?'Pause':pass===steps?'Replay':!live?'Play':pass?'Resume':'Train both'
  render(go,icon(playing?'pause':pass===steps?'undo':'play')+title)
  find('[data-studio=prev]').disabled=pass===0
  find('[data-studio=next]').disabled=pass===steps
  find('[data-studio=end]').disabled=pass===steps
  find('[data-studio=undo]').hidden=!undo
  find('[data-studio=download]').disabled=!pass
  find('[data-studio=download]').title='Download adapter '+side+' at step '+pass
  const split=firstSplit(m)
  const first=find('[data-studio=split]')
  first.hidden=split==null
  if(split!=null)render(first,icon('fork')+'First split · '+split)
  const test=find('[data-studio=test]')
  const explore={teach:'test',test:'guard',guard:'check',check:'teach'}[row.role]
  render(test,esc(shared?{test:'Try new phrases',guard:'Check Earth',check:'Rephrase on Earth',teach:'Back to Vela'}[explore]:roles(false)[explore])+icon('arrow'))
  test.dataset.set=explore
  put('progress','Step '+pass+' / '+steps)
  const scrub=find('#v-scrub')
  scrub.value=pass
  const target=pack.labels[config.targets[row.subject]]
  const name=word(target)
  const summary='Step '+pass+' of '+steps+'. Probability of '+name+' on '+pack.subjects[row.subject].name+
    '. A '+percent(A.answers[id].goal)+', B '+percent(B.answers[id].goal)+'.'
  scrub.setAttribute('aria-valuetext',summary)
  put('y','P('+printed(target)+') · '+esc(pack.subjects[row.subject].name))
  put('key',sides.map(s=>`<span class="${s}">${s} ${esc(percent(trajectory[pass][s].answers[id].goal))}</span>`).join(''))
  put('plot',chart(m))
  find('#v-prompt').value=id
  put('focus',inspector(m))
  put('report',report(m))
  return summary
}

export function explainStudio(m,details){
  const {view,config,pack,trajectory}=m
  const {side,id,pass}=view
  const target=config.targets[pack.rows[id].subject]
  const {base,rival,margin,contributions,partition,logits}=details
  const rows=contributions.slice().sort((a,b)=>Math.abs(b.value)-Math.abs(a.value))
  const largest=Math.max(1e-12,...rows.map(r=>Math.abs(r.value)))
  return `<div class="spread"><h2>Where did the change come from?</h2>${action('hide','Close','close')}</div>
    <p>Branch ${side}, step ${pass}. The margin of ${printed(pack.labels[target])} over its closest rival ${printed(rival)} went from
    <b>${signed(base)}</b> to <b>${signed(margin)}</b> logits. A positive margin means the goal wins.</p>
    <p class="v-equation">P(${printed(pack.labels[target])}) = exp(${fmt(logits[target],5)} − ${fmt(partition,5)}) ≈ ${esc(percent(trajectory[pass][side].answers[id].goal))}</p>
    <p>Each bar is one term in the change of ${signed(margin-base)}. These terms add up because each update is a combination of practice vectors. To measure the effect of one answer, replay from the same seed with only that loss term set to zero.</p>
    <div id="v-replay" role="status"></div>
    <div class="v-parts">${rows.map(({id:i,j,value})=>`<div>
      <span>${esc(pack.rows[i].prompt)}</span>
      <span class="v-diverge" aria-hidden="true"><i class="${value<0?'A':'B'}" style="width:${50*Math.abs(value)/largest}%;${value<0?'right':'left'}:50%"></i></span>
      <b>${signed(value)}</b>
      ${m.omit<0?action('omit','Skip &amp; replay','fork','link',`data-omit="${j}" ${pass?'':'disabled'} aria-label="Skip &amp; replay example ${j+1}"`):m.omit===j?'<span>Omitted</span>':'<span></span>'}
    </div>`).join('')}</div>
    ${!pass?'<p>Train at least one step to try a replay.</p>':''}
    <details><summary>Exact decomposition</summary><p>For the selected prompt <code>x</code>, each bar is
      <code>(B₂[goal] − B₂[rival]) C[:,j] ⟨X[j],x⟩</code>. Fixed rivals have zero adapter rows. The baseline and the current margin use the same rival. A replay changes later gradients too, so its effect can differ in size or direction.</p></details>`
}

export function omissionResult(m,omit,result){
  const {pass,id,side}=m.view
  const {indices,pack,trajectory}=m
  const original=trajectory[pass][side].answers[id], changed=result.answers[id]
  return `<p>Skipping “${esc(pack.rows[indices.teach[omit]].prompt)}” for ${pass} steps changed the goal from
    <strong>${esc(percent(original.goal))}</strong> to <strong>${esc(percent(changed.goal))}</strong>
    (${signed(100*(changed.goal-original.goal),2)} percentage points). The top word went from
    ${printed(answer(pack,id,original))} to ${printed(answer(pack,id,changed))}.</p>
    ${action('adopt','Open this version','fork','secondary',`data-omit="${omit}"`) }
    <small>Same starting weights, normalization and batch divisor. Measured on this prompt and seed.</small>`
}
