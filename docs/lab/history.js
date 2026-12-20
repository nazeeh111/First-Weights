import { button, esc, fullPrompt, pct, token } from './ui.js'

const colors=['A','B']
const x=(n,max)=>1000*n/max
const y=p=>98-94*p

export function probabilityCurve(trail,vocab,max,fork,step,playing) {
  const visible=playing?step:max
  const pts=(side,start,end)=>trail[side].slice(start,end+1)
    .map((r,k)=>x(k+start,max).toFixed(2)+','+y(r[1]).toFixed(3)).join(' ')
  const shared=pts('A',0,Math.min(fork,visible))
  const prediction=token(vocab[trail.target])
  const hint=`Probability of ${prediction} after ${esc(trail.prompt)} at every trained step`
  const marker=side=>`<span class="read-point ${step<=fork?'shared':side}" style="left:${x(step,max)/10}%;top:${y(trail[side][step][1])}%"></span>`
  return `<div class="spark probability-curve" data-extent="${max}" role="img" aria-label="${hint}">
    <svg viewBox="0 0 1000 100" preserveAspectRatio="none">
      ${[4,51,98].map(v=>`<path d="M0 ${v}H1000" vector-effect="non-scaling-stroke" class="grid"/>`).join('')}
      <polyline class="trace shared" points="${shared}"/>
      ${visible>fork?['B','A'].map(side=>
        `<polyline class="trace ${side}" points="${pts(side,fork,visible)}"/>`).join(''):''}
    </svg>
    <span class="y-top">100%</span><span class="y-bottom">0%</span>
    ${fork>0 && fork<max ? `<i class="fork-line" style="left:${x(fork,max)/10}%"><span>Fork · ${fork}</span></i>`:''}
    <i class="read-line" style="left:${x(step,max)/10}%"></i>
    ${step<=fork?marker('A'):colors.map(marker).join('')}
  </div>`
}

// Every tile refers to one exact update on the original prompt. During
// playback only show the past. Selection stops playback and seeks both paths.
export function recentPicks(trail,vocab,step,fork,canSeek) {
  const n=9, from=Math.max(step-n+1,0)
  const seen=step<=fork?['A']:colors
  const answer=token(vocab[trail.target])
  const values=seen.map(side=>{
    const label=step<=fork?'Shared':side
    const cards=trail[side].slice(from,step+1).map(([id,p],i)=>{
      const at=i+from
      const title=`${label} · step ${at} · chose ${token(vocab[id])} · P(${answer}) ${pct(p)}`
      const hit=id===trail.target
      const changed=at>0 && id!==trail[side][at-1][0]
      const cls='pick-tile'+(hit?' hit':'')+(changed?' switched':'')
      return canSeek?button('historyStep',token(vocab[id]),null,cls,
        `data-step="${at}" data-side="${side}" title="${title}" aria-label="${title}"`):
        `<span class="${cls}" title="${title}">${token(vocab[id])}</span>`
    })
    return `<div class="pick-row-history ${step<=fork?'shared':side}">
      <span>${label}</span><code>${pct(trail[side][step][1])}</code>
      <div>${'<i></i>'.repeat(n-cards.length)}${cards.join('')}</div></div>`
  }).join('')
  return `<div class="pick-history">
    <div class="spread"><span>After ${fullPrompt(trail.prompt)} · P(${answer})</span><span>Last picks · ${from}–${step}</span></div>
    ${values}
  </div>`
}

export function metrics(readings,active,answer,canTestHeads = false) {
  const fields=[['prompt','P('+answer+')'],['main',readings.label],['other',readings.other]]
  if (canTestHeads) fields.push(['heads','Head test'])
  return `<div class="curve-switch" role="group" aria-label="Training chart">${fields.map(([id,label])=>
    button('chartField',esc(label),null,'',`data-field="${id}" aria-pressed="${id===active}" title="${id==='heads'?'Test one head at a time on saved checkpoints':id==='prompt'?'Target probability at every step':'Accuracy on sampled tests'}"`)).join('')}</div>`
}
