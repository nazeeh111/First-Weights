import { Client } from './client.js'
import { asset } from './source.js'
import { esc, icon, pct, fmt, signed, token } from './ui.js'
import { render } from './render.js'
import { download } from './storage.js'

const action=(key,label,attributes='',cls='')=>`<button type="button" class="${cls}" data-path="${key}" ${attributes}>${label}</button>`
const condition=({row,value})=>row?(value?'both':'row'):(value?'value':'neither')

function output(p,vocab,target,label,cls) {
  return `<div class="repair-output ${cls}"><span>${label}</span><strong>${pct(p.p)}</strong>
    <i><b style="width:${100*p.p}%"></b></i>
    <small>Top pick · <bdi>${token(vocab[p.top])}</bdi>${p.top===target?icon('check')+'<span class="sr-only"> Correct</span>':''}</small></div>`
}

function reproduction(state,seed) {
  if(state.progress){
    const {step,correct}=state.progress
    return `<div class="rerun-progress">
      <progress value="${step}" max="640" aria-label="Training the selected seed"></progress>
      <span role="status">Step ${step} / 640 · ${step<128?'Shared':'B'} ${correct==null?'':correct+'/32 correct'}</span>
      ${action('stop','Stop rerun','','secondary')}</div>`
  }
  if(state.outcome?.seed===seed){
    const {proof}=state.outcome
    const note=proof.matched ? 'Matched both B checkpoints, head choices, all 16 probability means and correct counts.' :
      'Could not reproduce '+proof.differences.join(', ')+'.'
    return `<div class="rerun-complete">
      <p role="status">${esc(note)}</p>
      ${action('archive',icon('export')+'Paired experiment','','secondary')}
      ${action('audit',icon('export')+'Comparison JSON','','link')}
      <small>Open the experiment in Files to inspect the checkpoints or fork either branch.</small>
    </div>`
  }
  return `<div class="rerun-seed">${action('repeat',icon('play')+'Train seed '+seed,'','primary')}
    <small>640 steps on this CPU. The study tests B. You also get a fresh A for comparison.</small>
    ${state.warning?'<span role="status">'+esc(state.warning)+'</span>':''}</div>`
}

function seedReport(state) {
  const r=state.study
  if (!r) return `<p role="status">${state.error?'The public study could not be loaded. The experiment above is still available.':'Loading the paired runs…'}</p>`
  const table=state.early?r.early:r.late
  const rows=r.perSeed.filter(s=>s.step===table.step)
  const test=rows[state.sample]
  const p=r.primary
  const largest=Math.max(.001,...r.perSeed.map(s=>Math.abs(s.contrast)))
  const trial=rows.map((s,i)=>{
    const label='Seed '+s.seed+' · '+signed(100*s.contrast,2)+' percentage points'
    const plot=`<i style="--fill:${(50*Math.abs(s.contrast)/largest).toFixed(3)}%" class="${s.contrast<0?'minus':'plus'}"></i><span>${String(s.seed).slice(-2)}</span>`
    return action('seed',plot,`data-n="${i}" title="${label}" aria-label="${label}" aria-pressed="${i===state.sample}"`)
  }).join('')
  return `<p>We trained 12 separate models. Each answered the same 32 new questions. Calibration picked each pair of heads at step 640. These models are separate from your open run.</p>
    <div class="path-head"><strong>Attention minus values</strong>
      <div role="group" aria-label="Routing study step">
        ${[160,640].map(n=>action('date','Step '+n,`data-n="${n}" aria-pressed="${n===table.step}"`)).join('')}
      </div>
    </div>
    <p>Mean gap in correct-letter probability · <strong>${signed(table.contrast*100,2)} pp</strong>${state.early?' · earlier comparison':
      ' · 95% paired interval '+signed(p.lower*100,2)+' to '+signed(p.upper*100,2)+' pp'}.</p>
    <div class="repair-trials" role="group" aria-label="Paired effects by seed">${trial}</div>
    <div class="repair-key"><span>Above zero favors attention</span><span>Below favors values</span></div>
    <div class="repair-row" aria-live="polite">
      <strong>Seed ${test.seed} · L1H${test.upstream} → L2H${test.downstream}</strong>
      <span>Mean original probability ${pct(test.clean)} · after mute ${pct(test.muted)}</span>
      <span>Restore attention ${pct(test.attention)} · values ${pct(test.values)} · both ${pct(test.both)}</span>
      <span>Selected head gap ${signed(test.contrast*100,2)} pp · other head ${signed(test.otherContrast*100,2)} pp</span>
    </div>
    ${reproduction(state,test.seed)}
    <p>Each bar is a model average. The comparison covers this copying task and training schedule. It tests changes in probability, regardless of which token wins.
      <a href="https://github.com/nazeeh111/First-Weights/blob/main/research/routing.md" target="_blank" rel="noopener noreferrer">Methods and raw results</a></p>`
}

export function pathPanel(report,state,vocab,link) {
  const {step,side,prompt,position,upstream,target,clean,muted,choices}=report
  const {head,row,value,channel}=state
  const key=condition(state)
  const c=choices[head],chosen=c[key],answer=token(vocab[target])
  const weights=row?c.originalRow:c.mutedRow
  const values=value?c.originalValues:c.mutedValues
  const cells=Array.from(prompt,(x,i)=>{
    const w=weights[i],v=values[i][channel],was=c.mutedRow[i]
    const title=`Position ${i+1} · ${token(x)} · attention ${pct(w)} · value ${fmt(v,4)} · product ${fmt(w*v,4)}`
    return `<div title="${title}" class="path-point${i===position?' affected':''}">
      <bdi>${token(x)}</bdi>
      <div class="path-measure"><i style="height:${100*w}%"></i><b style="bottom:${100*was}%"></b></div>
      <code>${w>0 && w<.001?'&lt;0.1%':pct(w)}</code>
      <div class="path-vec" role="img" aria-label="Value vector for ${token(x)} at ${i+1}">
        ${values[i].map((z,k)=>`<i style="--tone:${z<0?'var(--b)':'var(--mint)'};--intensity:${Math.abs(Math.tanh(z)).toFixed(4)}" title="Channel ${k+1} · ${fmt(z,4)}"></i>`).join('')}
      </div></div>`
  }).join('')
  const toggle=(kind,question,explain,active)=>action(kind,
    `<i>${icon('check')}</i><span><strong>${question}</strong><small>${explain}</small></span>`,
    'aria-pressed="'+active+'"','repair-toggle')
  const name='L2H'+(head+1)
  const gap=100*(chosen.p-muted.p)
  const effect=gap===0?'No change':Math.abs(gap)<.01?'Within 0.01 pp':signed(gap,2)+' pp'
  return `<div class="path-head">
      <span class="caption">Branch ${side} · step ${step} · after ${esc(prompt)}</span>
      <div role="group" aria-label="Second-layer head">${[0,1].map(h=>action('head','L2H'+(h+1),'data-head="'+h+'" aria-pressed="'+(h===head)+'"')).join('')}</div>
    </div>
    <p>Layer 1, head ${upstream+1} is muted only at <bdi>${token(prompt[position])}</bdi> (position ${position+1}). Which part of the next layer can bring the prediction closer to its original value?</p>
    <div class="path-outcomes" aria-label="Probability of ${answer}">
      ${output(clean,vocab,target,'Original P('+answer+')','plain')}
      ${output(muted,vocab,target,'After mute','cut')}
      ${output(chosen,vocab,target,'Your test','restored')}
    </div>
    <div class="path-switch">
      ${toggle('row','Restore attention','Where '+name+' looks',row)}
      ${toggle('value','Restore values','What '+name+' reads',value)}
    </div>
    <div class="path-delta" role="status">
      <strong>${effect}</strong> in P(${answer}) from the mute · ${name} only
    </div>
    <div class="path-focus">
      <div><strong>Where the last ${token(prompt.at(-1))} looks</strong><span>White tick · after mute</span></div>
      <div class="path-points">${cells}</div>
      <div class="path-vector-key"><span>Values · 8 channels per token</span><span class="negative">− Negative</span><span class="positive">+ Positive</span></div>
    </div>
    <p class="path-boundary">Each test recomputes one head’s final output. The earlier edit stays in place. The other head keeps its output from the muted run. Differences are in percentage points (pp).</p>
    <details><summary>Compute one channel</summary>
      <p>${name} multiplies each attention weight by the value at that position, then adds the products. Pick an output channel.</p>
      <div class="path-channels" role="group" aria-label="Output channel">${chosen.vector.map((_,i)=>action('channel',String(i+1),'data-n="'+i+'" aria-pressed="'+(i===channel)+'"')).join('')}</div>
      <table><thead><tr><th>Input</th><th>Attention</th><th>Value</th><th>Product</th></tr></thead>
      <tbody>${weights.map((v,i)=>`<tr><th scope="row">${token(prompt[i])} · ${i+1}</th><td>${fmt(v,5)}</td><td>${fmt(values[i][channel],5)}</td><td>${fmt(v*values[i][channel],5)}</td></tr>`).join('')}
      </tbody><tfoot><tr><th colspan="3">Channel ${channel+1} · before projection</th><td>${fmt(chosen.vector[channel],5)}</td></tr></tfoot></table>
      <p>Values shown are rounded. The output uses full working precision. A single channel is only part of the prediction.</p>
    </details>
    <details class="routing-study"><summary>Which worked better? 12 new seeds split 6 to 6.</summary>
      ${seedReport(state)}
    </details>
    <div class="path-foot">
      ${action('export',icon('export')+'Measurements', '', 'link')}
      ${link?action('share',icon('share')+'Link to this test','','link'):''}
      ${action('return','Back to model','','secondary')}
    </div>
    ${link && state.sharing?`<label>Public recording link<input type="text" aria-label="Signal test link" readonly value="${esc(link)}"></label>`:''}`
}

export async function openPath({dialog,show,client,options,vocab,address,initial}) {
  show('Attention or values?', '<div id="repair" role="region" aria-label="Follow one signal"><p role="status">Recomputing the two attention heads…</p></div>')
  const root=dialog.querySelector('#repair')
  const report=await client.send('routing',options)
  if(!root.isConnected || !dialog.open) return
  const state={head:initial?.head??0,row:!!initial?.row,value:!!initial?.value,channel:0,sharing:false,sample:0,early:false}
  const link=()=>address?address+'/'+(state.head+1)+'/'+condition(state):null
  const redraw=()=>render(root,pathPanel(report,state,vocab,link()))
  const update=()=>{
    const expanded=[...root.querySelectorAll('details')].map(d=>d.open)
    redraw()
    root.querySelectorAll('details').forEach((d,i)=>{d.open=expanded[i]})
  }
  let worker=null,watchdog
  function stop(message) {
    const current=worker
    worker=null
    clearTimeout(watchdog)
    current?.close('Rerun stopped.')
    state.progress=null
    state.warning=message
  }
  dialog.addEventListener('close',()=>{
    stop()
    state.outcome=null
  },{once:true})

  async function trainAgain(){
    if(worker || !state.study) return
    const seed=72001+state.sample
    const {bank,perSeed}=state.study
    const reference=perSeed.filter(row=>row.seed===seed)
    const touch=()=>{
      clearTimeout(watchdog)
      watchdog=setTimeout(()=>{stop('No response from the CPU worker. Try another run.');update()},90000)
    }
    state.warning=''
    state.progress={step:0}
    update()
    let current
    try {
      current=worker=new Client('./worker.js',event=>{
        if(worker!==current || event.type!=='measured')return
        touch()
        state.progress=event
        update()
      })
      touch()
      const result=await current.send('repeatPath',{seed,bank,reference})
      if(current===worker)state.outcome=result
    } catch(err){
      if(!current || current===worker)state.warning='Rerun incomplete. '+err.message
    } finally {
      if(!current || current===worker){
        stop(state.warning)
        if(root.isConnected && dialog.open)update()
      }
    }
  }

  root.addEventListener('toggle',async event=>{
    if(!event.target.matches('.routing-study') || !event.target.open || state.loading || state.study || state.error)return
    state.loading=true
    try {
      const response=await asset('./runs/routing.json',{signal:AbortSignal.timeout(20000)})
      if(!response.ok)throw Error()
      const report=await response.json()
      if (report.seeds!==12 || report.questions!==32 || report.perSeed.length!==24)throw Error()
      state.study=report
    }catch{state.error=true}
    if (root.isConnected && dialog.open) update()
  },true)
  root.addEventListener('click',event=>{
    const item=event.target.closest('[data-path]')
    if(!item)return
    const key=item.dataset.path
    if(key==='repeat')return trainAgain()
    if(key==='stop'){stop('Stopped. Your original model is unchanged.');return update()}
    if(key==='archive' || key==='audit'){
      const {archive,...proof}=state.outcome
      if(key==='archive')return download('routing-'+proof.seed+'.fw.json',archive)
      return download('routing-'+proof.seed+'.json',JSON.stringify({...proof,protocol:state.study.protocol},null,2)+'\n')
    }
    if(key==='seed' && Number(item.dataset.n)!==state.sample){
      stop('')
      state.outcome=null
    }
    if (key==='return') return dialog.close()
    if (key==='export') {
      const payload={format:'first-weights/attention-test-1',report,vocab,view:{
        head:state.head,channel:state.channel,condition:condition(state)},url:link()}
      return download('attention-step-'+report.step+'.json',JSON.stringify(payload,null,2)+'\n')
    }
    if(key==='head') state.head=Number(item.dataset.head)
    if(key==='seed') state.sample=Number(item.dataset.n)
    if(key==='date') state.early=Number(item.dataset.n)===160
    if(key==='channel') state.channel=Number(item.dataset.n)
    if(key==='row' || key==='value') state[key]=!state[key]
    if(key==='share') state.sharing=!state.sharing
    update()
    if(key==='share')root.querySelector('input')?.select()
  })
  redraw()
}
