// The two strips share an update axis with the distance curve. Every sample
// is a measured pair of probability vectors from the same training step.
import {distance} from '../engine/after-label.js'
import {requireThat} from '../engine/data.js'
import {activityDeadline} from './deadline.js'
import {Client} from './client.js'
import {esc,fmt,pct,signed,num,icon} from './ui.js'
import {paintFor,short} from './classifier-view.js'
import {download} from './storage.js'

function precise(value){
  return value>0&&value<.0001?'<0.01%':fmt(value*100,2)+'%'
}

export function scoreTable(original,altered,labels,left='Original',right='Changed'){
  return `<table class="score-pair"><thead><tr><th scope="col">Label</th><th scope="col">${esc(left)}</th>
    <th scope="col">${esc(right)}</th><th scope="col">Δ pp</th></tr></thead><tbody>${labels.map((label,i)=>{
      const a=original.probabilities[i],b=altered.probabilities[i]
      return '<tr><th scope="row"><bdi>'+esc(label)+'</bdi></th><td>'+esc(precise(a))+'</td><td>'+esc(precise(b))+'</td><td>'+signed(100*(b-a),2)+'</td></tr>'
    }).join('')}</tbody></table>`
}

function pairCard(p,labels,name){
  const top=p.top
  return `<div><span>${name}</span>
    <strong style="color:${paintFor(top)}"><bdi>${esc(labels[top])}</bdi> ${pct(p.probabilities[top])}</strong></div>`
}

const apart=p=>distance(p.original,p.altered)
const split=p=>p.original.top!==p.altered.top
const width=600
const xAt=(i,n)=>width*(i+.5)/n
const point=(x,y)=>x.toFixed(2)+' '+y.toFixed(2)

function winners(points,side,y,total){
  // Merge adjacent cells with the same winner. A single-step run keeps its
  // true width, even if the whole run spans hundreds of steps.
  let cells=''
  for(let i=0,j;i<points.length;i=j){
    const {top}=points[i][side]
    for(j=i+1;j<points.length&&points[j][side].top===top;j++){}
    cells+='<rect y="'+y+'" x="'+width*i/total+'" width="'+width*(j-i)/total+'" height="11" fill="'+paintFor(top)+'"/>'
  }
  return cells
}

export function gapPlot(points,total=points.length){
  const distances=points.map(apart)
  const maximum=Math.max(...distances,.001)
  const scale=Math.min(1,Math.ceil(maximum*(maximum>.1?10:1000))/(maximum>.1?10:1000))
  const coords=distances.map((v,i)=>point(xAt(i,total),106-99*v/scale))
  const line=coords.join(' L')
  const ticks=points.map((p,i)=>split(p)?'M'+xAt(i,total)+' 116v32':'').join('')
  return `<span class="gap-ceiling">${pct(scale)}</span><span class="gap-floor">0%</span>
    <span class="gap-first">Original</span><span class="gap-second">Skipped</span>
    <svg viewBox="0 0 600 154" preserveAspectRatio="none" aria-hidden="true">
      <defs><linearGradient id="gap-shade" x1="0" x2="0" y1="0" y2="1">
        <stop offset="0%" stop-color="var(--mint)" stop-opacity=".4"/>
        <stop offset="100%" stop-color="var(--mint)" stop-opacity=".035"/>
      </linearGradient></defs>
      <path d="M0 7h600 M0 56h600 M0 106h600" stroke="#364046" fill="none"/>
      <path d="M${line} L${point(xAt(points.length-1,total),106)} L${point(xAt(0,total),106)}Z" fill="url(#gap-shade)"/>
      <path d="M${line}" stroke="var(--mint)" stroke-width="2" stroke-linejoin="round" vector-effect="non-scaling-stroke" fill="none"/>
      ${winners(points,'original',119,total)}${winners(points,'altered',134,total)}
      <path d="${ticks}" stroke="#fff" stroke-width="2" vector-effect="non-scaling-stroke"/>
    </svg><i></i>`
}

export function moments(report){
  const {points,step,nextExposure}=report
  const peak=points.slice(1).reduce((a,p)=>apart(p)>apart(a)?p:a)
  const initial=points.find(split)
  const first=points.find((p,i)=>p.step>step&&split(p)&&!split(points[i-1]))
  const together=initial&&points.find(p=>p.step>initial.step&&!split(p))
  const links=[[step,'Skip label']]
  if(first)links.push([first.step,'Later split'])
  if(together)links.push([together.step,'Agree again'])
  links.push([peak.step,'Largest gap'],[nextExposure,'Row returns'],[report.end,'End'])
  return links.filter(([at],i)=>at!=null&&links.findIndex(([n])=>n===at)===i).sort((a,b)=>a[0]-b[0])
}

function shell(text,row,step){
  return `<div class="spread after-intro">
    <button class="link" type="button" data-return>${icon('undo')} Back to labels</button>
    <span class="small">Row ${row} skipped once · Step ${step}</span></div>
    <p class="trace-message"><bdi>${esc(short(text,150))}</bdi></p>
    <div role="status" class="after-status" aria-atomic="true">Opening two local copies…</div>
    <progress aria-label="Paired CPU replay"></progress>
    <div class="follow-plot" hidden>
      <div class="scale-pair"></div>
      <div class="spread gap-title"><strong>Probability gap</strong><span></span></div>
      <div class="gap-frame">
        <div class="gap-chart" aria-hidden="true"></div>
        <input type="range" step="1" aria-label="Compare histories at training step">
      </div>
      <div class="gap-steps"></div>
      <div class="after-actions" hidden>
        <p class="small">The strips show the winning labels. White marks show where they differ.</p>
        <div class="gap-stops actions"></div>
        <div class="gap-key" hidden></div>
        <details><summary>All label scores at this step</summary><div class="follow-table"></div>
          <p>The gap is total variation distance. Add the absolute changes across all label probabilities and divide by two. Δ pp is the change in percentage points for one label.</p>
          <p class="comparison-check"></p>
          <button type="button" class="secondary" data-after-save>${icon('export')} Save numerical history</button>
          <p class="small">Includes row numbers, scores and label indices. Message text and label names stay out of this file.</p>
        </details>
      </div>
    </div>`
}

function draw(root,labels,points,end,at){
  const item=points[at],total=end-points[0].step+1
  const chart=root.querySelector('.gap-chart')
  root.hidden=false
  root.querySelector('.scale-pair').innerHTML=pairCard(item.original,labels,'All labels')+pairCard(item.altered,labels,'Skipped once')
  root.querySelector('.gap-title span').textContent='Step '+num(item.step)+' · '+precise(apart(item))
  chart.style.setProperty('--cursor',100*(at+.5)/total+'%')
  const input=root.querySelector('input')
  input.value=String(item.step)
  input.setAttribute('aria-valuetext','Step '+item.step+'. Original '+labels[item.original.top]+
    ' '+pct(item.original.probabilities[item.original.top])+'. Skipped once '+labels[item.altered.top]+
    ' '+pct(item.altered.probabilities[item.altered.top])+'. Probability gap '+precise(apart(item))+'.')
  for(const button of root.querySelectorAll('[data-moment]'))
    button.setAttribute('aria-pressed',String(+button.dataset.moment===item.step))
  if(!input.disabled)root.querySelector('.follow-table').innerHTML=scoreTable(item.original,item.altered,labels,'Original','Skipped')
}

function plot(root,labels,points,end,live){
  const total=end-points[0].step+1
  const input=root.querySelector('input')
  input.min=String(points[0].step)
  input.max=String(end)
  input.disabled=live
  root.querySelector('.gap-chart').innerHTML=gapPlot(points,total)
  root.querySelector('.gap-steps').innerHTML='<span>Step '+num(points[0].step)+'</span><span>'+num(end)+'</span>'
  draw(root,labels,points,end,live?points.length-1:1)
}

function inspect(root,labels,result){
  const {points,end,step,row,later}=result
  const from=points[0].step
  const chart=root.querySelector('.follow-plot')
  const input=chart.querySelector('input')
  const events=chart.querySelector('.gap-stops')
  const select=at=>draw(chart,labels,points,end,at-from)
  const differing=later.count+' of the next '+(end-step)+' updates'
  const summary=end===step?'No later steps in this window.':later.count?
    'Different answers on '+differing+'. Last difference at step '+later.last+'.':
    'They agree on every later answer through step '+end+'.'
  root.querySelector('.after-status').textContent=summary
  root.querySelector('progress').hidden=true
  chart.querySelector('.after-actions').hidden=false
  events.innerHTML=moments(result).map(([at,title])=>'<button type="button" class="pick" data-moment="'+at+'">'+title+' · '+num(at)+'</button>').join('')
  events.onclick=e=>{
    const btn=e.target.closest('[data-moment]')
    if(btn)select(+btn.dataset.moment)
  }
  chart.querySelector('.comparison-check').textContent='The batches and learning rate stayed matched. Both models used every label after step '+
    step+'. '+(result.nextExposure?'Row '+row+' returned at step '+result.nextExposure+'. ':'')+
    'The unchanged copy matched weights and Adam moments at '+result.checked.length+' saved checkpoint'+(result.checked.length===1?'':'s')+'.'
  if(labels.length<=8){
    const key=chart.querySelector('.gap-key')
    key.innerHTML=labels.map((label,i)=>'<span><i style="background:'+paintFor(i)+'"></i><bdi>'+esc(label)+'</bdi></span>').join('')
    key.hidden=false
  }
  input.oninput=()=>select(+input.value)
  const area=chart.querySelector('.gap-chart')
  area.onclick=e=>{
    const box=area.getBoundingClientRect()
    const pos=Math.max(0,Math.min(points.length-1,Math.floor(points.length*(e.clientX-box.left)/box.width)))
    select(from+pos)
    input.focus({preventScroll:true})
  }
  chart.querySelector('[data-after-save]').onclick=()=>download('one-label-history.json',JSON.stringify(result)+'\n')
  plot(chart,labels,points,end,false)
}

function matches(p,q){
  return p.top===q.top&&p.probabilities.length===q.probabilities.length&&
    p.probabilities.every((v,i)=>Math.abs(v-q.probabilities[i])<1e-5)
}

// The extra worker is disposable. Closing the sheet, cancelling or timing
// out cannot damage training, even on a device that runs out of resources.
export function followComparison(dialog,labels,report,trial,source,text,button){
  const host=dialog.querySelector('.label-trace')
  const heading=dialog.querySelector('h2')
  const title=heading.textContent,scroll=dialog.scrollTop
  const root=document.createElement('section')
  root.className='label-trace after-label'
  root.innerHTML=shell(text,trial.row,report.step)
  host.hidden=true
  dialog.append(root)
  heading.textContent='Does the change last?'
  dialog.scrollTop=0
  const status=root.querySelector('.after-status'),bar=root.querySelector('progress')
  const back=root.querySelector('[data-return]')
  back.focus({preventScroll:true})
  let worker,cancel,active=true
  function stop(){
    active=false
    cancel?.()
    worker?.close()
  }
  back.onclick=()=>{
    stop()
    root.remove()
    host.hidden=false
    heading.textContent=title
    button.focus({preventScroll:true})
    dialog.scrollTop=scroll
  }
  function fail(message){
    if(!active)return
    stop()
    bar.hidden=true
    root.querySelector('.follow-plot').hidden=true
    status.textContent=message+' Your original model is unchanged.'
  }
  function reset(){
    cancel?.()
    cancel=activityDeadline(()=>fail('The comparison stopped responding.'),60000)
  }
  async function run(){
    reset()
    const input=await source()
    if(!active)return
    const points=[]
    worker=new Client('./text-worker.js',event=>{
      if(!active||event.type!=='following')return
      reset()
      points.push(...event.points)
      bar.max=event.end-event.start
      bar.value=event.step-event.start
      if(status.dataset.phase!=='pair'){
        status.dataset.phase='pair'
        status.textContent='Training both copies and checking the original…'
      }
      if(points.length)plot(root.querySelector('.follow-plot'),labels,points,event.end,true)
    })
    const {meta}=await worker.send('prepare',{...input,prompt:text})
    if(!active)return
    if(!input.project){
      let done=false
      bar.max=meta.steps
      status.textContent='Rebuilding the original from random weights…'
      while(!done){
        const snapshot=await worker.send('advance',{text,fast:true})
        if(!active)return
        reset()
        bar.value=snapshot.step
        done=snapshot.done
      }
    }
    reset()
    const result=await worker.send('follow',{text,step:report.step,row:trial.row})
    if(!active)return
    const [start,next]=result.points
    requireThat(matches(start.original,report.before)&&matches(start.altered,report.before)&&
      matches(next.original,report.after)&&matches(next.altered,trial),
      'The first two steps do not reproduce this comparison.')
    inspect(root,labels,result)
    stop()
  }
  run().catch(error=>fail(error.message))
  return stop
}
