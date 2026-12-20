import { button, esc, fullPrompt, pct, token } from './ui.js'

const colors=['A','B']
const x=(n,max)=>1000*n/max
const y=p=>98-94*p

// Compare the target with its strongest rival at the same observed sample.
// No point here is later than the shared fork. Reveal never depends on the
// ranking of either branch.
export function warmupChart(movie,step) {
  const {frames,vocab,trail,config,readings}=movie
  const target=trail.target
  const samples=frames.filter(f=>f.step<=config.warmup).map(({a,step})=>{
    const rival=a.probs.reduce((best,v,i)=>i!==target && (best<0 || v>a.probs[best])?i:best,-1)
    return {step,p:a.probs[target],q:a.probs[rival],rival,pick:a.top}
  })
  const top=Math.ceil(Math.max(...samples.map(s=>Math.max(s.p,s.q)))*4)/4
  const x=t=>100*t/config.warmup
  const y=p=>94-88*p/top
  const label=token(vocab[target])
  const caption='Chance of '+label+' and its strongest rival every '+readings.interval+' shared steps. '
  const values=samples.map(s=>s.step+', '+pct(s.p)+' against '+token(vocab[s.rival])+' at '+pct(s.q)).join('. ')
  const line=key=>samples.map(s=>x(s.step)*10+','+y(s[key])).join(' ')
  return `<div class="spark starting-race" data-extent="${config.warmup}" role="img" aria-label="${caption+values}">
    <svg viewBox="0 0 1000 100" preserveAspectRatio="none">
      ${[6,50,94].map(h=>`<path d="M0 ${h}H1000" vector-effect="non-scaling-stroke" class="grid"/>`).join('')}
      <polyline class="trace opponent-line" points="${line('q')}"/>
      <polyline class="trace shared" points="${line('p')}"/>
    </svg>
    <span class="y-top">${100*top}%</span><span class="y-bottom">0%</span>
    <i class="read-line" style="left:${x(step)}%"></i>
    ${samples.map(s=>`<span style="left:${x(s.step)}%" class="sample-pair${step===s.step?' selected':''}" title="Step ${s.step} · ${label} ${pct(s.p)} · ${token(vocab[s.rival])} ${pct(s.q)}">
      <i class="goaltip" style="top:${y(s.p)}%"></i>
      <i class="foiltip" style="top:${y(s.q)}%"></i>
      <bdi class="${s.pick===target?'hit':''}">${token(vocab[s.pick])}</bdi></span>`).join('')}
    </div>`
}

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
        `tabindex="${at===step || step-from<2?0:-1}" data-step="${at}" data-side="${side}" title="${title}" aria-label="${title}"`):
        `<span class="${cls}" title="${title}">${token(vocab[id])}</span>`
    })
    return `<div class="pick-row-history ${step<=fork?'shared':side}">
      <span>${label}</span><code>${pct(trail[side][step][1])}</code>
      <div ${canSeek && cards.length>=3?'role="toolbar" data-roving aria-label="Recent predictions on '+label+'"':''}>${'<i></i>'.repeat(n-cards.length)}${cards.join('')}</div></div>`
  }).join('')
  return `<div class="pick-history">
    <div class="spread"><span>After ${fullPrompt(trail.prompt)} · P(${answer})</span><span>Last picks · ${from}–${step}</span></div>
    ${values}
  </div>`
}

export function metrics(readings,active,answer,canTestHeads = false) {
  const fields=[['prompt','P('+answer+')'],['main',readings.label],['other',readings.other]]
  if (canTestHeads) fields.push(['heads','Head test'])
  return `<div class="curve-switch" role="toolbar" data-roving aria-label="Training chart">${fields.map(([id,label])=>
    button('chartField','<span>'+esc(label)+'</span>',null,'',`data-field="${id}" tabindex="${id===active?0:-1}" aria-pressed="${id===active}" title="${id==='heads'?'Test one head at a time on saved checkpoints':id==='prompt'?'Target probability at every step':'Accuracy on sampled tests'}"`)).join('')}</div>`
}

// Collapse runs of the same winner without subsampling. Intervals are
// inclusive. A one-update reversal must survive a full-width rendering.
export function winnerRuns(series, end, fork) {
  const runs=[]
  for(let i=0;i<=end;i++) {
    const id=series[i][0]
    const last=runs.at(-1)
    if(i===fork+1 || last?.id!==id) runs.push({id,from:i,to:i})
    else last.to=i
  }
  return runs
}

export function changedAt(series,step,direction) {
  const id=series[step][0]
  for(let i=step+direction;i>=0 && i<series.length;i+=direction) {
    if(series[i][0]!==id)return i
  }
  return null
}

export function stepLabel(trail,vocab,step,fork) {
  const answer=token(vocab[trail.target])
  const prediction=s=>{
    const [id,p]=trail[s][step]
    return 'predicts '+token(vocab[id])+', P('+answer+') '+pct(p)
  }
  return 'Step '+step+'. '+(step<=fork?'Shared model '+prediction('A'):
    'Branch A '+prediction('A')+'. Branch B '+prediction('B'))
}

export function winners(trail,vocab,step,fork,max,side,limited) {
  const limit=limited ? step : Math.min(max,trail.B.length-1)
  const lanes=limit<=fork?['A']:colors
  const series=trail[side]
  const next=limited?null:changedAt(series,step,1)
  const prev=limited?null:changedAt(series,step,-1)
  const row=s=>{
    const name=limit<=fork?'Shared':s
    const marks=winnerRuns(trail[s],limit,fork).map(({id,from,to})=>{
      const length=to-from+1
      const share=100*length/(max+1)
      const correct=id===trail.target
      const symbol=token(vocab[id])
      const title=name+' · '+(from===to?'step '+from:'steps '+from+'–'+to)+' · '+symbol+(correct?' · on target':'')
      return `<i class="${from<=fork?'stem ':''}${correct?'hit':''}" style="width:${share}%" title="${title}">${share>=3?symbol:''}</i>`
    }).join('')
    return `<div class="winner-row ${s}">
      <span>${name}</span>
      <div class="winner-strip" data-side="${s}" data-extent="${max}" aria-hidden="true">${marks}
        <em style="left:${100*(step+.5)/(max+1)}%"></em></div>
      <bdi>${token(vocab[trail[s][step][0]])}</bdi></div>`
  }
  const skip=(to,dir,label)=>button('changeStep',label,dir,'link','data-step="'+to+'" aria-label="'+label+' on branch '+side+'" '+(to==null?'disabled':''))
  return `<section class="winner-lanes${limited?' progressive':''}" aria-label="Top prediction at every update">
    <div class="winner-guide"><span>Top picks · <bdi>${token(vocab[trail.target])}</bdi> is the target</span>
      ${limited?'':'<div>'+skip(prev,'prev','Previous change')+skip(next,'next','Next change')+'</div>'}</div>
    ${lanes.map(row).join('')}
    <span class="sr-only">${stepLabel(trail,vocab,step,fork)}</span></section>`
}
