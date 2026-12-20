import { esc, icon, pct, fmt, signed, token } from './ui.js'
import { render } from './render.js'
import { download } from './storage.js'

const action=(key,label,attributes='',cls='')=>`<button type="button" class="${cls}" data-path="${key}" ${attributes}>${label}</button>`
const condition=({row,value})=>row?(value?'both':'row'):(value?'value':'neither')

function output(p,vocab,target,label,cls) {
  return `<div class="repair-output ${cls}"><span>${label}</span><strong>${pct(p.p)}</strong>
    <i><b style="width:${100*p.p}%"></b></i>
    <small>Top pick · <bdi>${token(vocab[p.top])}</bdi>${p.top===target?' ✓':''}</small></div>`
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
      <code>${pct(w)}</code></div>`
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
    <p>Mute L1H${upstream+1} only at <bdi>${token(prompt[position])}</bdi> (position ${position+1}). What changes if you put back just one part of the next layer?</p>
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
    </div>
    <p class="path-boundary">Each test replaces one head’s final output with a weighted sum. The first-layer edit stays in place. The other head stays on the muted path.</p>
    <details><summary>Compute one channel</summary>
      <p>${name} multiplies each attention weight by the value at that position, then adds the products. Pick an output channel.</p>
      <div class="path-channels" role="group" aria-label="Output channel">${chosen.vector.map((_,i)=>action('channel',String(i+1),'data-n="'+i+'" aria-pressed="'+(i===channel)+'"')).join('')}</div>
      <table><thead><tr><th>Input</th><th>Attention</th><th>Value</th><th>Product</th></tr></thead>
      <tbody>${weights.map((v,i)=>`<tr><th scope="row">${token(prompt[i])} · ${i+1}</th><td>${fmt(v,5)}</td><td>${fmt(values[i][channel],5)}</td><td>${fmt(v*values[i][channel],5)}</td></tr>`).join('')}
      </tbody><tfoot><tr><th colspan="3">Channel ${channel+1} · before projection</th><td>${fmt(chosen.vector[channel],5)}</td></tr></tfoot></table>
      <p>Values shown are rounded. The output uses full working precision. A single channel is only part of the prediction.</p>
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
  const state={head:initial?.head??0,row:!!initial?.row,value:!!initial?.value,channel:0,sharing:false}
  const link=()=>address?address+'/'+(state.head+1)+'/'+condition(state):null
  const redraw=()=>render(root,pathPanel(report,state,vocab,link()))
  root.addEventListener('click',event=>{
    const item=event.target.closest('[data-path]')
    if(!item)return
    const key=item.dataset.path
    if (key==='return') return dialog.close()
    if (key==='export') {
      const payload={format:'first-weights/attention-test-1',report,vocab,view:{
        head:state.head,channel:state.channel,condition:condition(state)},url:link()}
      return download('attention-step-'+report.step+'.json',JSON.stringify(payload,null,2)+'\n')
    }
    if(key==='head') state.head=Number(item.dataset.head)
    if(key==='channel') state.channel=Number(item.dataset.n)
    if(key==='row' || key==='value') state[key]=!state[key]
    if(key==='share') state.sharing=!state.sharing
    const expanded=root.querySelector('details')?.open
    redraw()
    if(expanded)root.querySelector('details').open=true
    if(key==='share')root.querySelector('input')?.select()
  })
  redraw()
}
