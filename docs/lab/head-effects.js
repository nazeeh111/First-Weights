// Compare four isolated head interventions at actual, retained checkpoints.
// No optimizer calls. Each probe starts from the same input and immutable state.
import { stride } from '../engine/experiment.js'
import { intervene } from '../engine/microscope.js'
import { meter } from '../engine/meters.js'
import { change } from './donor.js'

const cache = new WeakMap()

// Limit this probe to the two-block copying task. Its public donors, four
// sites, time budget and intended answer are specific to this architecture.
export function headTask({ config, active }, lesson) {
  const { spec, tests, prompt } = config
  return active === 0 && !tests && lesson === 'copy' && prompt === 'BEACHBE' &&
    spec.layers === 2 && spec.heads === 2 && spec.width === 16 && spec.context === 12
}

function point(engine, state, mode) {
  let row = cache.get(state)
  if (!row) {
    const target = engine.vocab.indexOf('A')
    const original = engine.forward(state,engine.data.encode('BEACHBE'))
    row = { step:state.step, target, top:original.top, p:original.probs[target], modes:{} }
    cache.set(state,row)
  }
  if (!row.modes[mode]) {
    row.modes[mode] = Array.from({length:4},(_,id) => {
      const edit = change({layer:Math.floor(id / 2),head:id % 2},mode)
      const after = intervene(engine,state,'BEACHBE',edit)
      return { top:after.top, p:after.probs[row.target] }
    })
  }
  return { step:row.step, top:row.top, p:row.p, heads:row.modes[mode] }
}

export function measureHeads(exp, side, mode) {
  if (!['A','B'].includes(side) || !/^(mute(?:\/[1-7])?|swap|control)$/.test(mode) ||
      !headTask(exp,meter(exp)?.id)) return null
  const samples = []
  function scan(track, start) {
    const end = track.rows.length - 1
    for (const { at, state } of track.saved) {
      // GPU archives may have a state at every update. Use the same sampling
      // interval for either backend and count the shared fork only once.
      if (at < start || (at % stride !== 0 && at !== end)) continue
      samples.push(point(exp.engine,state,mode))
    }
  }
  scan(exp.stem,0)
  if (exp.pair) scan(exp.pair[side],1)
  return { side, mode, stride, samples }
}

// Scope the mute to one position at a time on the exact cursor state.
// Effects need not add because later computation can mix these signals.
export function positionTests(engine,state,layer,head) {
  const id = layer*2+head
  const row = point(engine,state,'mute')
  const single = Array.from('BEACHBE',(_,position) => {
    const site = change({layer,head},'mute/'+(position+1))
    const result = intervene(engine,state,'BEACHBE',site)
    return { p:result.probs[engine.vocab.indexOf('A')], top:result.top }
  })
  return { step:state.step, id, p:row.p, top:row.top, all:row.heads[id], single }
}
