import {esc,num,pct,fmt,signed,icon,select} from './ui.js'
import {action,paintFor,short} from './classifier-view.js'

export function initialEpoch(points,index){
  // Prefer a visible change. A single saved transition can contain several
  // switches. The exact replay discloses the first one within this epoch.
  const adjacent=points.slice(1).filter((p,j)=>p.epoch===points[j].epoch+1)
  return adjacent.find(p=>points.find(v=>v.epoch===p.epoch-1).top!==p.top)?.epoch??
    adjacent.find(p=>p.epoch===index)?.epoch??adjacent[0]?.epoch
}

export function traceWaiting(){
  return `<p id="label-phase" role="status">Matching the saved checkpoint…</p>
    <progress aria-label="Intervention progress" id="label-progress"></progress>
    <p class="small">The original run stays unchanged. Close this window to stop.</p>`
}

export function traceSheet(detail,meta,available,text){
  const {report,examples}=detail
  const {labels}=meta
  const {epoch,step,update,first,history,after,before,results}=report
  const key=after.top, label=esc(labels[key])
  const flips=results.filter(r=>r.flip).length
  const maximum=Math.max(.0001,...results.map(r=>Math.abs(r.delta)))
  const order=results.map((r,i)=>({...r,example:examples[i]})).sort((a,b)=>Number(b.flip)-Number(a.flip)||Math.abs(b.delta)-Math.abs(a.delta))
  const steps=history.slice(1).map((row,j)=>[row.step,'Step '+num(row.step)+(row.top!==history[j].top?' · switched':'')])
  const epochs=available.filter((n,i)=>i>0&&n===available[i-1]+1).map(n=>[n,'Epoch '+n])
  const describe=p=>`<div><span>Step ${num(p.step)}</span>
    <strong style="color:${paintFor(p.top)}"><bdi>${esc(labels[p.top])}</bdi> ${pct(p.probabilities[p.top])}</strong>
    <div class="scale-distribution" aria-hidden="true">${p.probabilities.map((v,j)=>'<i style="flex:'+v+';background:'+paintFor(j)+'"></i>').join('')}</div></div>`
  const signal=first===step?'First label change this epoch':first===null&&step===report.biggest?'Largest shift this epoch · no label changes':
    before.top!==key?'The winner changed':'The same label won'
  const v=update.largest
  return `<div class="label-trace">
    <p class="trace-message"><bdi>${esc(short(text,160))}</bdi></p>
    <form id="trace-select" class="trace-controls">
      ${select('trace-epoch','Training pass',epochs,epoch)}
      ${select('trace-step','Update',steps,step)}
      <button class="secondary">${icon('undo')} Replay step</button>
    </form>
    <div class="scale-pair">${describe(before)}${describe(after)}</div>
    <p class="small">${signal}. The replay matched all weights and Adam moments at epoch ${epoch}.</p>
    <h3>Which training labels mattered?</h3>
    <p><strong>${flips} of ${results.length}</strong> individual omissions changed the winner. Each trial starts at step ${step-1}, skips one label and repeats the same update. The signed changes measure the score for <bdi>${label}</bdi> in percentage points.</p>
    <div class="label-examples">
      ${order.map(v=>`<div>
        <div class="trace-example"><bdi>${esc(short(v.example.text,180))}</bdi>
          <span>Row ${v.row} · <bdi>${esc(labels[v.expected])}</bdi></span></div>
        <div class="trace-effect"><span style="color:${paintFor(v.top)}"><bdi>${esc(labels[v.top])}</bdi>${v.flip?' · changed':''}</span>
          <div><i class="effect-gauge" aria-hidden="true"><b style="left:${50+Math.min(0,50*v.delta/maximum)}%;width:${Math.abs(v.delta)/maximum*50}%"></b></i>
          <span>${signed(100*v.delta,2)} pp</span></div>
        </div>
        ${action('trace-fork','Fork','fork','link','data-row="'+(v.row-1)+'" aria-label="Fork without the label on row '+v.row+'"')}
      </div>`).join('')}
    </div>
    <details><summary>Inside update ${step}</summary>
      <p>The same ${results.length} messages stay in their batch positions. An omitted answer contributes zero to the gradient. The divisor stays ${results.length}. Clipping, momentum and weight decay still apply.</p>
      <dl class="config-list">
        <div><dt>Batch cross-entropy</dt><dd>${fmt(update.loss,5)} nats</dd></div>
        <div><dt>Gradient norm</dt><dd>${fmt(update.norm,5)}</dd></div>
        <div><dt>Gradient multiplier</dt><dd>${fmt(update.clip,5)}</dd></div>
        <div><dt>Learning rate</dt><dd>${fmt(update.rate,7)}</dd></div>
        <div><dt>Weight change norm</dt><dd>${fmt(update.change,5)}</dd></div>
      </dl>
      <p>Largest individual change · <code>${esc(v.tensor)}[${v.offset}]</code></p>
      <p>Raw gradient ${signed(v.gradient,6)}. AdamW moved this parameter from ${fmt(v.before,6)} to ${fmt(v.after,6)}.</p>
      <p>These interventions measure a local effect on this message and update. They do not attribute all learning to any one row. The individual effects need not add up.</p>
    </details>
    <p class="small">Forking skips that label again on every remaining pass, starting from the chosen epoch boundary. It keeps the original run available.</p>
    ${action('trace-json','Download numerical trace','export','secondary')}
    <p class="small">JSON includes scores, row numbers and parameter changes. It omits message text and label names.</p>
  </div>`
}
