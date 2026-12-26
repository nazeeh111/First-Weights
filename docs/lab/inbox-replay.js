import {inboxAddress,recordedHistory} from './inbox-history.js'
import {followComparison,scoreTable} from './after-view.js'
import {scaleExample,inboxTrial} from '../runs/inbox.js'
import {prepareDataset} from '../engine/text-data.js'
import {inboxCSV,inboxProbe} from './text-sample.js'
import {esc,pct,signed,icon,select,fmt} from './ui.js'
import {paintFor,short} from './classifier-view.js'
import {Client} from './client.js'
import {activityDeadline} from './deadline.js'
import {download} from './storage.js'
import {requireThat} from '../engine/data.js'

function column(point,labels,title){
  return `<div><span>${esc(title)}</span>
    <strong style="color:${paintFor(point.top)}"><bdi>${esc(labels[point.top])}</bdi> ${pct(point.probabilities[point.top])}</strong>
    <div class="scale-distribution" aria-hidden="true">${point.probabilities.map((v,j)=>'<i style="flex:'+v+';background:'+paintFor(j)+'"></i>').join('')}</div></div>`
}

function comparison(report,labels,trial){
  const {before,after,step}=report
  const a=trial?after:before,b=trial??after
  const delta=b.probabilities[after.top]-a.probabilities[after.top]
  const message=trial?(trial.flip?'The winner changed.':'The winner stayed the same.'):
    before.top===after.top?'No label change.':'The top label changed.'
  return `<div class="scale-pair">
    ${column(a,labels,trial?'All labels':'Step '+(step-1))}
    ${column(b,labels,trial?'Without row '+trial.row:'Step '+step)}
  </div><p class="skip-effect">${message} <bdi>${esc(labels[after.top])}</bdi> ${signed(100*delta,2)} percentage points.</p>`
}

export function comparisonPanel(detail,labels){
  const {report,examples}=detail
  const options=report.results.map((t,i)=>[t.row,'#'+t.row+' · '+short(examples[i].text,72)])
  return `<div id="skip-box">
    <div id="skip-result" aria-live="polite" aria-atomic="true">${comparison(report,labels)}</div>
    <details><summary>Compare all scores</summary><div class="skip-scores">${scoreTable(report.before,report.after,labels,'Before','After')}</div>
      <p>Each color is one label, in table order. Δ pp shows the change in percentage points.</p>
    </details>
    <div class="skip-controls">
      ${select('skip-row','Replay without one training label',[[0,'All labels included'],...options],0)}
      <button type="button" class="secondary" data-skip="undo" disabled>${icon('undo')} Undo</button>
    </div>
    <p class="small" id="skip-note">Choose a row to compare two copies of step ${report.step}.</p>
    <div class="follow-link actions" hidden>
      <button type="button" class="primary" data-follow>${icon('fork')} Follow both models</button>
      <span class="small">Skip this label once. Watch what happens on later batches.</span>
    </div>
  </div>`
}

export function bindComparison(holder,detail,labels,source,text,shared=null){
  const {report,examples}=detail
  const box=holder.querySelector('#skip-box')
  const field=box.querySelector('select')
  const undo=box.querySelector('[data-skip=undo]')
  const note=box.querySelector('#skip-note')
  const hint=note.textContent
  const button=box.querySelector('[data-follow]')
  let stop
  button.onclick=()=>{
    const current=report.results.find(r=>r.row===Number(field.value))
    if(current)stop=followComparison(holder,{labels,report,trial:current,
      example:examples[report.results.indexOf(current)],source,text,button,shared})
  }
  function choose(row){
    const index=report.results.findIndex(r=>r.row===row)
    const example=examples[index]
    field.value=String(row)
    undo.disabled=!row
    button.parentElement.hidden=!row
    const trial=report.results[index]
    const [left,right]=trial?[report.after,trial]:[report.before,report.after]
    box.querySelector('.skip-scores').innerHTML=scoreTable(left,right,labels,trial?'Original':'Before',trial?'Skipped':'After')
    for(const pick of holder.querySelectorAll('.skip-presets button'))
      pick.setAttribute('aria-pressed',String(+pick.dataset.skipRow===row))
    box.querySelector('#skip-result').innerHTML=comparison(report,labels,report.results[index])
    note.textContent=example?'Row '+row+' · '+example.label+' · “'+short(example.text,125)+'”':hint
  }
  field.onchange=()=>choose(Number(field.value))
  undo.onclick=()=>{choose(0);field.focus({preventScroll:true})}
  for(const button of holder.querySelectorAll('[data-skip-row]'))button.onclick=()=>{
    choose(Number(button.dataset.skipRow))
    box.scrollIntoView({block:'nearest'})
  }
  if(shared?.row){
    choose(shared.row)
    button.click()
    shared={read:shared.read}
  }
  return ()=>stop?.()
}

export function recordedPanel(){
  const data=prepareDataset(inboxCSV)
  const {labels}=data
  const examples=inboxTrial.results.map(item=>data.rows[item.row-1])
  const detail={report:inboxTrial,examples}
  return {detail,labels,html:`<div id="inbox-replay" class="label-trace">
    <p class="small">Support inbox · Recorded on CPU · Step 10 of 192</p>
    <p class="trace-message"><bdi>“${esc(inboxProbe)}”</bdi></p>
    <p class="trace-challenge">It belongs in <strong>Billing</strong>. Why did the model pick Returns?</p>
    ${comparisonPanel(detail,labels)}
    <div class="actions skip-presets">
      <button type="button" data-skip-row="114" class="link">Try row 114</button>
      <button type="button" data-skip-row="16" class="link">Try row 16</button>
      <button type="button" data-skip-row="41" class="link">Try row 41</button>
    </div>
    <p class="small">Both copies start at step 9. Try row 114 for an immediate change or follow row 16 to see a later one.</p>
    <div class="actions rerun-actions">
      <button type="button" data-rerun class="primary">${icon('play')} Reproduce live</button>
      <button type="button" data-save-replay class="secondary" hidden>${icon('export')} Save replay project</button>
      <span class="small">Separate CPU run · no uploads</span>
    </div>
    <progress id="inbox-progress" aria-label="Reproduction progress" hidden></progress>
    <p role="status" id="inbox-status" aria-atomic="true"></p>
    <details><summary>What does this prove?</summary>
      <p>At step 10, two of eight single-label omissions reverse the top choice. Neither winner is correct for the message. Billing later wins at the selected epoch. Small margins make the step easy to flip.</p>
      <p>This example was chosen after inspection. At the same update on five more seeds, none of forty omissions changed the winner. These are effects on this model and message.</p>
      <a class="link" target="_blank" rel="noopener" href="https://github.com/nazeeh111/First-Weights/blob/main/research/label-results.md">Read the data and method ${icon('external')}</a>
    </details>
  </div>`}
}

export function verifyReplay(report){
  requireThat(report.matched&&report.first===10&&report.step===10&&report.history.length===13&&
    report.results.length===8,'The new run did not reproduce the selected step.')
  let max=0,values=0
  for(const name of ['history','results']){
    for(const [index,observed] of report[name].entries()){
      const reference=inboxTrial[name][index]
      requireThat(observed.top===reference.top&&observed.row===reference.row&&observed.step===reference.step&&
        observed.probabilities.length===reference.probabilities.length,'A replay decision differs.')
      for(const [j,p] of observed.probabilities.entries()){
        max=Math.max(max,Math.abs(p-reference.probabilities[j]))
        values++
      }
    }
  }
  requireThat(max<=1e-5&&values===84,'The replay probabilities are outside the comparison tolerance.')
  return {max,values}
}

export function mountReplay(dialog,example){
  const leave=bindComparison(dialog,example.detail,example.labels,()=>({rows:inboxCSV}),inboxProbe,
    {read:recordedHistory,...inboxAddress(location.hash)})
  const follow=dialog.querySelector('[data-follow]')
  const status=dialog.querySelector('#inbox-status')
  const run=dialog.querySelector('[data-rerun]')
  const save=dialog.querySelector('[data-save-replay]')
  const meter=dialog.querySelector('#inbox-progress')
  let worker,cancel,active=true
  function stop(){
    cancel?.()
    worker?.close()
    worker=null
    run.disabled=false
    follow.disabled=false
    save.hidden=true
    meter.hidden=true
  }
  function watchdog(){
    cancel?.()
    cancel=activityDeadline(()=>{stop();status.textContent='Reproduction stopped. Your original run is unchanged.'},60000)
  }
  run.onclick=async()=>{
    stop()
    run.disabled=true
    follow.disabled=true
    meter.hidden=false
    meter.max=192
    meter.value=0
    status.textContent='Starting from random weights on CPU…'
    try{
      watchdog()
      worker=new Client('./text-worker.js',event=>{
        if(event.type==='tracing'&&active&&event.phase==='omit'){
          watchdog()
          status.textContent='Checking omissions · '+event.value+' of '+event.total
        }
      })
      const source=worker
      await source.send('prepare',{rows:inboxCSV,prompt:inboxProbe})
      let snapshot
      do{
        watchdog()
        snapshot=await source.send('advance',{text:inboxProbe,fast:true})
        if(!active||source!==worker)return
        meter.value=snapshot.step
        status.textContent='Training · '+snapshot.step+' of 192 updates'
      }while(!snapshot.done)
      const {report}=await source.send('trace',{text:inboxProbe,epoch:1,step:10})
      if(!active||source!==worker)return
      const proof=verifyReplay(report)
      requireThat(snapshot.best===5&&snapshot.answer.label===scaleExample.labels[1]&&snapshot.validation.correct===20,
        'The selected checkpoint differs from the recording.')
      cancel()
      meter.hidden=true
      run.disabled=false
      follow.disabled=false
      save.hidden=false
      status.textContent='Matched 84 probabilities within 0.00001 and all 8 omissions. '+snapshot.answer.label+' wins at epoch '+
        snapshot.best+' with '+pct(snapshot.answer.score)+'. Maximum difference '+fmt(proof.max,8)+'.'
    }catch(error){
      if(!active)return
      stop()
      status.textContent=error.message
    }
  }
  save.onclick=async()=>{
    save.disabled=true
    const source=worker
    try{
      const text=await source.send('export',{kind:'project'})
      if(active&&source===worker)download('inbox.fwproject.json',text)
    }catch(error){if(active)status.textContent=error.message}
    finally{save.disabled=false}
  }
  return ()=>{active=false;leave();stop()}
}
