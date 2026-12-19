// A probability at every optimizer step on the fixed demonstration prompt.
// Keep this observer out of archives. Rebuild it while verifying user files.
import { lastState, sides } from '../engine/experiment.js'
import { meter } from '../engine/meters.js'
import { expectedFor } from './lessons.js'

const collected=new WeakMap()

function create(exp) {
  const {prompt,tests}=exp.config
  const id=meter(exp)?.id
  const expected=expectedFor(id,prompt)
  if(tests || !expected || !['copy','flags','conflict'].includes(id)) return null
  const target=exp.engine.vocab.indexOf(expected.answer)
  if(target<1 || [...prompt].length>exp.engine.spec.context) return null
  return {prompt,target,A:[],B:[]}
}

export function trajectory(exp) {
  if (exp.active!==0) return null
  if (!collected.has(exp)) collected.set(exp,create(exp))
  return collected.get(exp)
}

export function attachTrajectory(exp,history) {
  if (history) collected.set(exp,history)
}

export function remember(exp,track,i,state) {
  const series=trajectory(exp)
  if (!series) return
  const {prompt,target}=series
  const sidesHere=track===exp.stem?sides:[track===exp.pair.A?'A':'B']
  if(sidesHere.every(s=>series[s][state.step])) return
  const {probs,top}=exp.engine.forward(state,exp.engine.data.encode(prompt))
  for(const s of sidesHere) series[s][state.step]=[top,probs[target]]
}

export function measurePrediction(exp) {
  if (!trajectory(exp)) return
  for(const track of exp.pair?[exp.pair.A,exp.pair.B]:[exp.stem])
    remember(exp,track,track.rows.length-1,lastState(track))
}
