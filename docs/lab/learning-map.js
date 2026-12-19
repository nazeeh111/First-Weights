import { button, fullPrompt, pct, token, esc, chip, icon } from './ui.js'

const sides = ['A','B']
const bounds = (n,max) => Math.max(0,Math.min(max-1,n))

export function testStrip(point) {
  if (!point?.results) return ''
  return `<span class="hits" aria-label="${point.main.correct} of ${point.main.total} correct in this sample">${point.results.map(([top,p,target])=>
    `<i class="${top===target?'hit':''}" title="Probability of the target · ${pct(p)}"></i>`).join('')}</span>`
}

// Both plots share the same rows and horizontal positions. Columns denote
// actual samples. This matters near a branch with an off-interval fork.
export function coordinates(readings,side,x,y) {
  const points = readings[side].points
  const column=bounds(Math.floor(x*points.length),points.length)
  const index=bounds(Math.floor(y*readings.tests.length),readings.tests.length)
  return { column,index,step:points[column].step,side }
}
export function selection(readings,side,index,step) {
  const i=bounds(index,readings.tests.length)
  const points=readings[side].points
  const column=Math.max(0,points.findLastIndex(p=>p.step<=step))
  const row=points[column]
  const [top,probability,target]=row.results[i]
  return { column,index:i,step:row.step,side,top,target,probability,...readings.tests[i] }
}

function label(data,mark) {
  return `<span>Test ${mark.index+1} · step ${mark.step}</span>
    <span class="example-suffix">${fullPrompt(mark.prompt)}${icon('arrow')}<bdi>${token(mark.answer)}</bdi></span>
    ${sides.map(s=>{
      const m=selection(data.readings,s,mark.index,mark.step)
      return `<span class="map-answer ${s}">${chip(s)} chooses <bdi>${token(data.vocab[m.top])}</bdi>
        <span>P(${token(m.answer)}) ${pct(m.probability)}</span></span>`
    }).join('')}`
}

export function learningMap(data, pos, lens, busy) {
  const readings=data.readings
  if (!readings?.A?.points?.at(-1)?.results || !readings.B?.points?.at(-1)?.results) return ''
  const available=readings.A.points.length
  const step=data.timeline.base+pos
  const mark=selection(readings,lens.side,lens.example??0,step)
  const stamp=step===mark.step?'step '+mark.step:'last sample at '+mark.step
  const n=readings.tests.length
  return `<section class="learning-map" aria-label="Learning map">
    <div class="spread map-meta">
      <div><h2>What has it learned?</h2>
        <p>${n} ${esc(readings.label.toLowerCase())} · one row per test. Time runs left to right.</p></div>
      <div class="map-key"><i></i>Correct<i></i>Miss<span>${stamp}</span></div>
    </div>
    <div class="progress-maps">${sides.map(s=>{
      const rows=readings[s].points
      const point=rows[mark.column]
      return `<div class="map-unit ${s}">
        <div class="map-bar">${chip(s)}<span>Branch ${s}</span><b>${point.main.correct}/${n}</b></div>
        <button class="sample-field" type="button" data-action="sampleCell" data-side="${s}"
          aria-label="Inspect branch ${s} · test ${mark.index+1} at step ${mark.step}" ${busy?'disabled':''}
          style="--height:${Math.max(68,Math.min(n*6,178))}px">
          <canvas width="${Math.min(16384,rows.length*10)}" height="${n*8}" aria-hidden="true"></canvas>
          <span class="mark" style="--x:${100*(mark.column+.5)/rows.length}%;--y:${100*(mark.index+.5)/n}%"></span>
        </button>
        <div class="map-scale"><span>${rows[0].step}</span><span>${available} samples</span><span>${rows.at(-1).step}</span></div>
      </div>`
    }).join('')}</div>
    <div class="map-detail">${label(data,mark)}</div>
    <div class="map-help">
      ${busy?'Each column reports a completed evaluation. Pause to open a test.':
        'Select a cell to rewind to that test. Arrow keys move through samples and prompts.'}
      ${!busy && lens.example != null ? button('mapReset','Restore original prompt','undo','link'):''}
    </div>
  </section>`
}

export function paintLearningMap(root,data) {
  for(const el of root.querySelectorAll('.sample-field')) {
    const screen=el.querySelector('canvas')
    const pen=screen.getContext('2d')
    if (!pen) continue
    const side=el.dataset.side
    const points=data.readings[side].points
    const w=screen.width/points.length
    // Each rectangle is a measured hit or miss. The split is categorical.
    pen.fillStyle='#101419'
    pen.fillRect(0,0,screen.width,screen.height)
    const hit=side==='A'?'#8abaff':'#ff9b70'
    points.forEach((point,x) => point.results.forEach(([top,p,t],y)=>{
      pen.fillStyle=top===t?hit:'#2a343f'
      pen.fillRect(x*w,y*8,w-1,7)
    }))
  }
}

export function previewSample(button,data,x,y) {
  const root=button.closest('.learning-map')
  const point=coordinates(data.readings,button.dataset.side,x,y)
  const n=data.readings.tests.length
  const t=data.readings[point.side].points.length
  for(const marker of root.querySelectorAll('.mark')) {
    marker.style.setProperty('--x',100*(point.column+.5)/t+'%')
    marker.style.setProperty('--y',100*(point.index+.5)/n+'%')
  }
  root.querySelector('.map-detail').innerHTML=label(data,selection(data.readings,point.side,point.index,point.step))
  return point
}
