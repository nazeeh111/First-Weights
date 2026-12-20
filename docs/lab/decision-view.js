import { expectedFor } from './lessons.js'
import { checkStudyCase } from './cases.js'
import { onSheetClose, esc, icon, pct, signed, token, fullPrompt } from './ui.js'
import { windowSize } from '../engine/decision.js'
import { download } from './storage.js'
import { render } from './render.js'

const glyph=(v,i)=>'<bdi>'+token(v[i])+'</bdi>'
const name=(v,i)=>v[i] ? '“'+token(v[i])+'”' : 'unknown token'
const pp=x=>signed(100*x,Math.abs(x)<.0001?4:2)+' pp'
const textButton=(action,label,attrs='',cls='secondary')=>
  `<button type="button" data-decision="${action}" ${attrs} class="${cls}">${label}</button>`

// This link contains only coordinates on a public recording. It cannot
// define a new recipe, trigger training on private data or append a fork.
export function decisionAddress(hash, recipe) {
  if(hash==='#decision')hash='#copy/137/B/decision/136'
  const match=/^#(copy|flags|conflict|sky)\/(\d{1,3})\/([AB])\/decision\/(\d{1,3})$/.exec(hash)
  if(!match) return null
  const [,key,t,side,d]=match
  const {warmup,updates,spec}=recipe(key)
  const step=Number(t), change=Number(d)
  if(step>warmup+updates || change<=warmup || change>step || step-change>=16) return null
  return {key,step,side,change,layer:spec.layers-1,head:0,effect:'view'}
}

export function available(data,step) {
  const p=data.pairs[data.active]
  return p && step>p.base && data.timeline.A[step]?.backend==='cpu' &&
    (p.treatment==='corpus'||(!p.treatment && p.rateA!==p.rateB))
}

export function decisionLink(key,side,step,change) {
  return '#'+[key,step,side,'decision',change].join('/')
}

const planLabel=(mode,side)=>mode==='batch'?'branch '+side+'’s batch':'branch '+side+'’s rate'
const deltaDescription=(delta,target)=>'P('+target+') '+(delta>0?'rose by ':delta<0?'fell by ':'changed by ')+
  (Math.abs(100*delta)).toFixed(Math.abs(delta)<.0001?4:2)+' percentage points'

function switchStrip(scan,index) {
  const {rows,step,result,vocab}=scan
  const focus=token(vocab[result.top])
  const peak=Math.max(.00001,...rows.map(r=>Math.abs(r.delta)))
  const precision=peak<.001?3:peak<.01?2:1
  const count=rows.length
  const max=(peak*100).toFixed(precision)
  return `<div class="choice-head"><h3>Which update mattered?</h3>
    <span>${scan.flips.length} of ${count} changed the top pick</span></div>
    <div class="trial-explainer">Each column changes one update. The bar shows the change in P(${focus}) at step ${step}.</div>
    <div class="decision-figure">
      <div class="impact-axis" aria-hidden="true"><span>+${max}</span><span>0 pp</span><span>−${max}</span></div>
      <div class="trial-viewport"><div class="trial-columns" role="toolbar" aria-label="Changed training update. Use left and right arrows to compare." style="--count:${count}">${rows.map((row,k)=>{
        const label='Change update '+row.step+'. Predict '+name(vocab,row.end.top)+' at step '+step+'. '+
            deltaDescription(row.delta,focus)+(row.flipped?'. Top pick changed.':'. Same top pick.')
        return textButton('select',`<span class="impact-bar" aria-hidden="true"><i class="${row.delta<0?'down':'up'}"
          style="--amount:${100*Math.abs(row.delta)/peak}%"></i></span>
          <bdi>${token(vocab[row.end.top])}</bdi><span class="trial-step">${row.step}</span>`,
          `data-index="${k}" title="${label}" aria-description="${label}" tabindex="${k===index?'0':'-1'}" aria-pressed="${k===index}"`,
          'trial-column'+(row.flipped?' flipped':''))
      }).join('')}</div></div>
    </div>
    <div class="trial-key"><span>Changed update</span><span><i></i> Pick changed</span><span>pp = percentage points</span></div>`
}

function answerSummary(scan,row,reference) {
  const {vocab,result}=scan
  const answer=vocab.indexOf(reference?.answer)
  if(answer<=0)return {ids:[],label:''}
  const second=vocab.indexOf(reference?.alternative)
  if(second>0)return {ids:[answer,second],label:'Old label '+glyph(vocab,answer)+' · New label '+glyph(vocab,second)}
  const before=result.top===answer, after=row.end.top===answer
  const verdict=before===after?(after?'Both correct':'Both miss'):after?'Only the replay is correct':'Only the original is correct'
  return {ids:[answer],label:'Target '+glyph(vocab,answer)+' · '+verdict}
}

function contrast(scan,row,reference) {
  const {vocab,result,side,step,other}=scan
  const answer=answerSummary(scan,row,reference)
  // Show the winners and the requested answer even when neither model picks it.
  const ids=[...new Set([result.top,row.end.top,...answer.ids,result.second,row.end.second])].slice(0,answer.ids.length>1?4:3)
  const lead=row.end.probs[row.end.top]-row.end.probs[row.end.second]
  const leadText=lead===0?'Tied scores. The first vocabulary index wins.':
    'The winning margin is '+(lead*100<.001?'less than 0.001':(lead*100).toFixed(3))+' percentage points.'
  const title=row.flipped?
    `The top pick changes from ${glyph(vocab,result.top)} to ${glyph(vocab,row.end.top)}` :
    `The top pick stays ${glyph(vocab,result.top)}`
  const description=row.batch ?
    `At step ${row.step}, ${row.batch.changedTargets} of ${row.batch.targets} labels and ${row.batch.changedInputs} inputs changed at identical offsets.` :
    `At step ${row.step} the learning rate changed from <code>${+row.originalRate.toPrecision(6)}</code> to <code>${+row.changedRate.toPrecision(6)}</code>. The batch stayed identical.`
  const later=step-row.step
  const details=later?`The next ${later===1?'update used':later+' updates used'} the original recipe.`:'This is the final update in the test.'
  const earliest=row.firstChange==null?'Every top choice matched the original history.':
    `First different prediction at step ${row.firstChange}.${!row.flipped?' It changed back by the endpoint.':''}`
  return `<section class="trial-result">
    <div class="spread"><div>Change only step <strong>${row.step}</strong></div>
      <div class="trial-arrows">${[-1,1].map(i=>textButton(i<0?'back':'next',icon(i<0?'prev':'next'),
        'aria-label="'+(i<0?'Earlier':'Later')+' intervention" '+(row.step+i<scan.from||row.step+i>step?'disabled':''),'icon-only')).join('')}</div></div>
    <div role="status" aria-atomic="true" class="impact-readout">
      <h3>${title}</h3>
      ${answer.label?`<div class="trial-answer">${answer.label}</div>`:''}
      <p>${description} ${details} ${earliest}</p>
    </div>
    <table class="impact-probs"><caption>Next letter at step ${step} after ${fullPrompt(scan.prompt)}</caption>
      <thead><tr><th scope="col">Token</th><th scope="col">Original ${side}</th><th scope="col">Changed</th><th scope="col">Difference</th></tr></thead>
      <tbody>${ids.map(id=>`<tr><th scope="row">${glyph(vocab,id)}</th>
        <td class="${result.top===id?'leads':''}">${(100*result.probs[id]).toFixed(3)}%</td>
        <td class="${row.end.top===id?'leads':''}">${(100*row.end.probs[id]).toFixed(3)}%</td>
        <td>${pp(row.end.probs[id]-result.probs[id])}</td></tr>`).join('')}</tbody>
    </table>
    <div class="trial-foot">${leadText} Both start at step ${row.step-1}. Branch ${side} uses ${planLabel(scan.kind,other)} at step ${row.step} only.</div>
  </section>`
}

export function decisionView(scan,index,sourceUrl,lesson,canKeep,studyCase=null,tests=[]) {
  const {side,other,step,kind,base,rows,result,vocab}=scan
  const row=rows[index]
  const matches=tests?.filter(t=>t.prompt===scan.prompt)??[]
  const reference=matches.length?(matches.every(t=>t.answer===matches[0].answer)?matches[0]:null):expectedFor(lesson,scan.prompt)
  const verified=checkStudyCase(scan,row,studyCase)
  const per=kind==='batch'?'one batch':'one learning rate'
  const context=step-base>rows.length?'Last '+rows.length+' eligible CPU updates.':'All updates since the fork.'
  const addr=sourceUrl?sourceUrl+decisionLink(lesson,side,step,row.step):null
  return `${verified==null?'':verified?
    '<div role="status" class="case-match">'+icon('check')+' Seed '+scan.seed+' reproduced both winners, probabilities and state fingerprints.</div>':
    '<div role="alert" class="case-drift">This device’s replay differs from the study. These are the local results.</div>'}
    <div class="decision-summary">
    <div><span class="caption">Step ${step} · ${fullPrompt(scan.prompt)}</span>
      <p>Branch ${side} predicted ${glyph(vocab,result.top)}. What if we changed ${per}, then let it train as before?</p></div>
    <div class="side-buttons" role="group" aria-label="Replay from branch">${['A','B'].map(s=>
      textButton('side','Branch '+s,'data-side="'+s+'" aria-pressed="'+(s===side)+'"',s)).join('')}</div></div>
    <div class="trial-workspace">
    <div class="trial-graph">${switchStrip(scan,index)}</div>
    ${contrast(scan,row,reference)}
    <div class="trial-keep"><div class="decision-actions">${textButton('keep',icon('fork')+'Keep this fork',canKeep?'':'disabled','primary')}
      ${addr?textButton('copy',icon('share')+'Copy link'):''}
      ${textButton('download',icon('export')+'Report JSON','','link')}</div>
    <p class="trial-foot">${canKeep?'New A repeats the original '+side+' history. New B changes only step '+row.step+'. Both keep training through step '+step+'. The parent stays available.':'This experiment already has 12 comparisons. Save the report to keep this result.'}</p></div></div>
    ${lesson==='copy' && (sourceUrl || studyCase)?`<div class="decision-study">
      <span>How much does choosing the step matter?</span>
      <button type="button" class="link" data-action="selection">Compare 32 seeds ${icon('arrow')}</button></div>`:''}
    <details class="decision-proof"><summary>Method${addr?', link and code':' and data'}</summary>
      <p>${context} ${scan.updates} optimizer updates. Original weights, Adam moments and sampler matched exactly before each test. Later gradients can change. A flip measures sensitivity on this prompt, not accuracy or general skill.</p>
      <p>Changed one ${kind==='batch'?'batch':'rate'} on ${side} to the one used by ${other}. The experiment stays unchanged until you keep a fork.</p>
      <p>Control <code>${result.hash}</code> · Alternative <code>${row.end.hash}</code>. The report contains your prompt and vocabulary. Keep private reports local.</p>
      ${addr?`<label>Recording link<input class="trial-url" readonly value="${esc(addr)}"></label>
        <p>From the project root with Node 22.14+ run</p>
        <pre>node scripts/lab.mjs decide ${esc(lesson)} --step ${step} --side ${side} --change ${row.step}</pre>`:''}
      <table><caption>Effect on P(${token(vocab[result.top])}) at step ${step}</caption><thead><tr><th>Step</th><th>Winner</th><th>Probability</th><th>Change</th></tr></thead><tbody>
      ${rows.map(r=>`<tr><td>${r.step}</td><td>${glyph(vocab,r.end.top)}</td><td>${pct(r.end.probs[result.top])}</td><td>${pp(r.delta)}</td></tr>`).join('')}</tbody></table>
    </details>`
}

let sequence=0
export async function openDecision({show,dialog,client,data,options,sourceUrl,change,studyCase,onKeep,onError,notify}) {
  const key=String(++sequence)
  const {step}=options
  const {batch,context}=data.config.spec
  const max=windowSize(data.params,batch,context)
  let active=options.side, scan, index, pending=false, keeping=false, disposed=false
  const controller=new AbortController()
  const opts={signal:controller.signal}
  const original=document.activeElement
  show('Replay one change','<div id="decision" data-id="'+key+'"></div>')
  const view=dialog.querySelector('#decision')
  const current=()=>dialog.open && view.isConnected && !disposed
  const revealSelection=()=>{
    if(!current())return
    const selected=view.querySelector('.trial-column[aria-pressed=true]')
    if(!selected)return
    const viewport=selected.closest('.trial-viewport')
    const r=selected.getBoundingClientRect(), box=viewport.getBoundingClientRect()
    if(r.right>box.right || r.left<box.left) viewport.scrollLeft+=r.left-box.left-(box.width-r.width)/2
  }
  window.addEventListener('resize',revealSelection,opts)
  const update=(focus=false)=>{
    if(!current())return
    const details=view.querySelector('details')?.open
    render(view,decisionView(scan,index,sourceUrl,data.lesson,data.pairs.length<12,studyCase,data.config.tests))
    if(details)view.querySelector('details').open=true
    if(focus)view.querySelector('.trial-column[aria-pressed=true]').focus({preventScroll:true})
    revealSelection()
  }
  const working=label=>{
    pending=true
    view.innerHTML='<div class="decision-wait" role="status"><h3>'+label+'</h3><p>Replaying from the original weights and optimizer state on this device.</p>'+
    '<progress aria-label="Replayed updates" id="decision-progress-'+key+'"></progress>'+textButton('cancel','Cancel')+'</div>'
    view.querySelector('button').focus({preventScroll:true})
  }
  const abort=()=>{
    if(pending)client.pause()
    if(!keeping)dialog.close()
    else {
      const b=view.querySelector('button')
      if(b){b.textContent='Cancelling…';b.disabled=true}
    }
  }
  const start=async initial=>{
    working('Testing branch '+active+' at step '+step)
    try {
      const result=await client.send('decision',{...options,side:active,key})
      if(!current())return
      scan=result
      const selected=initial??scan.flips.find(s=>s<step)??scan.flips[0]??step
      index=scan.rows.findIndex(r=>r.step===selected)
      if(index<0)throw Error('Choose an eligible update in the last '+max+' steps.')
      update(true)
    } catch(err){
      if(current()){
        view.innerHTML='<p>The experiment is unchanged.</p>'+textButton('retry','Try again')
        onError(err)
        view.querySelector('button').focus()
      }
    } finally{pending=false}
  }
  dialog.addEventListener('cancel',e=>{if(pending){e.preventDefault();abort()}},opts)
  onSheetClose(dialog,view,()=>{
    disposed=true
    controller.abort()
    if(pending && !dialog.open)client.pause()
    if(!dialog.open && original?.isConnected && original!==document.body)original.focus({preventScroll:true})
  })
  dialog.querySelector('[data-action="close"]').addEventListener('click',e=>{
    if(pending){e.preventDefault();e.stopPropagation();abort()}
  },opts)
  const pick=(next,focus)=>{
    index=Math.max(0,Math.min(next,scan.rows.length-1))
    update(focus)
  }
  view.addEventListener('keydown',e=>{
    if(!e.target.closest('[data-index]')||pending)return
    const next={ArrowLeft:index-1,ArrowRight:index+1,Home:0,End:scan.rows.length-1}[e.key]
    if(Number.isInteger(next)){e.preventDefault();pick(next,true)}
  },opts)
  view.addEventListener('click',async e=>{
    const target=e.target.closest('[data-decision]')
    if(!target || !current())return
    const action=target.dataset.decision
    if(action==='cancel')return abort()
    if(pending)return
    if(action==='retry'){dialog.querySelector('#dialog-error').hidden=true;return start()}
    if(action==='select')return pick(Number(target.dataset.index),true)
    if(action==='back'||action==='next')return pick(index+(action==='back'?-1:1),false)
    if(action==='side'){
      if(active===target.dataset.side)return
      active=target.dataset.side
      return start(scan.rows[index].step)
    }
    const chosen=scan.rows[index]
    if(action==='copy'&&sourceUrl) {
      const field=view.querySelector('.trial-url')
      try {await navigator.clipboard.writeText(field.value);target.textContent='Link copied'}
      catch {view.querySelector('details').open=true;field.select();onError(Error('Copy the selected recording link.'))}
    }
    if(action==='download'){
      download('step-'+step+'-decision.json',JSON.stringify({...scan,change:chosen.step},null,2)+'\n')
    }
    if(action==='keep'){
      keeping=true
      working('Checking both histories')
      try {
        const next=await client.send('keepDecision',{...options,side:active,change:chosen.step,expected:chosen.end.hash,key})
        if(!current())return
        dialog.close()
        onKeep(next)
        notify('Kept both paths. Comparison '+(next.active+1)+' changes only step '+chosen.step+'.')
      }catch(err){
        if(current()){
          if(err.message==='Replay cancelled.')dialog.close()
          else {update(true);onError(err)}
        }
      }finally{pending=keeping=false}
    }
  },opts)
  await start(change)
}
