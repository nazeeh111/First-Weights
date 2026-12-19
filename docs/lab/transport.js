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
