import { button, pct, signed, token } from './ui.js'
import { donors, publicMode } from './donor.js'

const modes = { mute:'Mute', swap:'Swap', control:'Control' }
const headName = id => 'L' + (1 + Math.floor(id/2)) + 'H' + (1 + id%2)
const delta = (r,i) => r.heads[i].p - r.p
const shift = d => Math.abs(d) < .0005 ? '≈0 pp' : signed(100*d,1) + ' pp'

export function effectMode(lens,edit) {
  const mode = publicMode(lens,edit)
  return mode === 'view' ? 'mute' : mode
}

function positionPanel(sites,step,selected,mode,applied) {
  if (!sites || sites.step!==step || sites.id!==selected) return ''
  const cells = [sites.all,...sites.single].map((s,i)=>{
    const change=s.p-sites.p
    const key=i?'mute/'+i:'mute'
    const letter='BEACHBE'[i-1]
    const suffix=i?'at position '+i+' · '+letter:'at all positions'
    const label='Mute '+headName(selected)+' '+suffix+' · P(A) '+pct(sites.p)+' → '+pct(s.p)+' · '+shift(change)
    const small = change === 0 ? '0' : Math.abs(change)<.005?'≈0':signed(change*100,0)
    return button('headMode',`<span>${i?letter+'<sub>'+i+'</sub>':'All'}</span><b class="${change===0?'':change<0?'fall':'rise'}">${small}</b>`,
      null,'site-test',`aria-label="${label}" title="${label}" aria-pressed="${!!applied && mode===key}" data-mode="${key}"`)
  }).join('')
  const info = selected<2 ? 'A later layer can still read earlier positions.' :
    'Only the last position can affect this prediction after the last attention layer.'
  return `<div class="head-sites">
    <div><strong>Mute ${headName(selected)} · step ${step}</strong><span>Change in P(A), percentage points</span></div>
    <div role="group" aria-label="Mute just one position">${cells}</div>
    <p>${info}${selected<2 && /^mute\/[1-6]$/.test(mode)?button('routing','Test the next layer','arrow','link'):''}</p></div>`
}

// The screen bins are centered on the measured checkpoints. The cursor
// itself may be between samples. Report only the latest observed sample.
export function measuredIndex(points, step) {
  return Math.max(0,points.findLastIndex(r => r.step <= step))
}

export function peakChange(points) {
  let peak = { index:0, id:0, amount:0 }
  for (const [index,r] of points.entries()) for (let id=0;id<4;id++) {
    const amount = delta(r,id)
    if (Math.abs(amount) > Math.abs(peak.amount)) peak = { index,id,amount }
  }
  return peak
}

export function headChart({effects,lens,edit,step,max,config,vocab,busy}) {
  const side = lens.side, mode = effectMode(lens,edit)
  if (!effects || effects.mode !== mode || effects.side !== side) return {
    timeline:'<div class="spark head-grid waiting" role="status">Testing each head on the same checkpoints…</div>',
    readout:'<div class="pick-history"></div>'
  }
  const rows = effects.samples
  const col = measuredIndex(rows,step), selected = lens.layer*2 + lens.head
  const r = rows[col], after = r.heads[selected]
  const x = s => s * 100 / max
  const now = x(step)
  const one = mode.startsWith('mute/')
  const caption = one ? 'Mute only at '+mode[5]+' · '+'BEACHBE'[Number(mode[5])-1] :
    mode === 'mute' ? 'Mute one head at all positions' : 'Final signal from ' + donors[mode]
  const action = one ? 'Mute at position '+mode[5]+' ·' : modes[mode]
  const cells = id => rows.map((sample,j) => {
    const at = x(sample.step)
    const left = j ? (x(rows[j-1].step)+at)/2 : 0
    const right = j+1<rows.length ? (at+x(rows[j+1].step))/2 : Math.min(100,at+50*effects.stride/max)
    const change = delta(sample,id)
    const magnitude = Math.sqrt(Math.abs(change))
    const color = change < 0 ? 'var(--b)' : 'var(--mint)'
    const flip = sample.top!==sample.heads[id].top
    const label = action+' '+headName(id)+' · step '+sample.step+' · P(A) '+pct(sample.p)+' → '+pct(sample.heads[id].p)+' · '+shift(change)
    return `<i data-col="${j}" class="head-sample${flip?' flipped':''}" title="${label}"
      style="left:${left.toFixed(4)}%;width:${(right-left).toFixed(4)}%;--tone:${color};--strength:${magnitude.toFixed(4)}"></i>`
  }).join('')
  const strips = [0,1,2,3].map(id => {
    const title = action+' '+headName(id)+' · sample '+r.step+' · '+shift(delta(r,id))
    return button('headPoint',`<span class="head-name">${headName(id)}</span>${cells(id)}`,null,'head-strip',
      `data-id="${id}" aria-label="${title}" aria-pressed="${id===selected && !!edit}" ${busy?'disabled':''}`)
  }).join('')
  const peak = peakChange(rows)
  const back = rows[peak.index]
  const className = delta(r,selected)<0?'fall':'rise'
  const multiple = rows.at(-1).step > config.warmup
  const tabs = Object.entries(modes).map(([key,name])=>button('headMode',name,null,'',
    `data-mode="${key}" aria-pressed="${key===(one?'mute':mode)}" ${busy?'disabled':''}`)).join('')
  return {
    sites:busy?'':positionPanel(effects.sites,step,selected,mode,edit),
    timeline:`<div class="spark head-grid" data-extent="${max}" role="group" aria-label="${caption} on BEACHBE, branch ${side}">
      <div class="head-legend"><span class="fall">− Lower P(A)</span><span class="rise">+ Higher</span><span>◆ New winner</span></div>
      ${strips}<i class="read-line" style="left:${now}%"></i>
      ${config.warmup<max?`<i class="fork-line" style="left:${x(config.warmup)}%"></i>`:''}
    </div>`,
    readout:`<div class="pick-history head-readout">
      <div class="spread"><strong>${multiple?'Branch '+side:'Shared'} · ${headName(selected)}</strong>
        <div class="head-modes" role="group" aria-label="Intervention">${tabs}</div></div>
      <div class="spread"><span>Sample ${r.step} · P(A)</span>
        <code>${pct(r.p)} → ${pct(after.p)}</code><b class="${className}">${shift(delta(r,selected))}</b></div>
      <div class="spread"><span>${caption}</span><bdi>${token(vocab[r.top])} → ${token(vocab[after.top])}</bdi></div>
      ${busy?'<span>Pause to test a cell.</span>':!peak.amount?'<span>No effect on P(A) in these samples.</span>':button('headPeak','Peak · '+headName(peak.id)+' · step '+back.step+' · '+shift(peak.amount),'target','link',
        `data-id="${peak.id}" data-col="${peak.index}"`)}
    </div>`
  }
}
