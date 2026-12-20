import { button, icon } from './ui.js'

// Observation cadence is a display preference. It never changes the
// learning rate, number of updates or the experiment file.
export const pace = { hz:0, stop:false, speed:1 }
export function controls(film, busy, canStop, first) {
  const hold = canStop && (first==null || film)
  const text = film ? 'Pause on first disagreement' : 'Pause at first disagreement'
  const tempo = film ? (pace.speed===.5?'½':pace.speed)+'×' : pace.hz ? pace.hz+' steps/s' : 'Full speed'
  return `<div class="pace">
    ${hold ? button('breakpoint', '<i>'+icon('check')+'</i><span>'+text+'</span>', null,'pace-stop',
      `aria-pressed="${pace.stop}" title="Stop on the first step where A and B choose different tokens"`) : ''}
    ${(film || busy) ? button('tempo',tempo, 'clock','tempo',`title="${film?'Change playback speed':'Limit live training speed'}" aria-label="${film?'Playback speed':'Training speed'} · ${tempo}"`) : ''}
  </div>`
}

// Small screens need a transport near the computation, even with the
// full two-branch chart lower down. Keep both controls on the same cursor.
export function quickTime({step,end,finish,film,busy,playing,interval=1}) {
  const toggle=playing?'Pause':'Play'
  const go=k=>k==='back'?'Previous':'Next'
  const jump=k=>button(k==='back'?'quickBack':'quickNext',icon(k==='back'?'prev':'next'),null,'icon-only',
    `aria-label="${go(k)} ${film?'sample':'step'} in preview" ${(k==='back'?step===0:step===end)?'disabled':''}`)
  return `<div class="quick-time">
    ${busy?
      button('pause','Pause','pause','secondary')+`<progress aria-label="Training progress" max="${finish}" value="${step}"></progress>`:
      `${jump('back')}${button('quickPlay',icon(playing?'pause':'play'),null,'icon-only',
       `aria-label="${toggle} the ${film?'recording':'training history'}" ${!end?'disabled':''}`)}${jump('next')}
       <input id="quick-scrub" type="range" min="0" max="${end}" step="${interval}" value="${step}"
        aria-label="Quick training step">`}
    <span>${film?'Replay':'Step'} <b>${step}</b> / ${finish}</span>
  </div>`
}
