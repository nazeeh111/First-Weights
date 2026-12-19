import { compileTests, firstSustained, scoreTests } from './capability.js'
import { lastState, sides } from './experiment.js'
import { codeProbes, copyBanks, identify } from '../lab/lessons.js'

const banks = new WeakMap(), histories = new WeakMap()

export function meter(exp) {
  if (banks.has(exp)) return banks.get(exp)
  const { config, engine } = exp
  const id = identify(config)
  let main, contrast, label, other, interval = 8
  if (config.tests) {
    main = config.tests
    label = 'Your challenges'
  } else if (id === 'copy' && engine.spec.context >= 10) {
    const b = copyBanks()
    main = b.screen
    contrast = b.seen
    label = 'New loops'
    other = 'Seen loops'
    interval = 16
  } else if (['flags', 'conflict'].includes(id)) {
    main = codeProbes('0', 0)
    contrast = codeProbes(id === 'flags' ? '1' : '0', 2)
    label = 'Old code'
    other = id === 'flags' ? 'New code' : 'Reversed labels'
  }
  const result = main ? { id, label, other, interval, main: compileTests(engine, main),
    contrast: contrast ? compileTests(engine, contrast) : null } : null
  banks.set(exp, result)
  return result
}

export function measureState(exp, track, i, state) {
  const set = meter(exp)
  if (!set || i % set.interval && i !== exp.pair?.limit && state.step !== exp.config.warmup) return
  if (!histories.has(track)) histories.set(track, new Map())
  const history = histories.get(track)
  if (history.has(i)) return
  // Collect per-prompt outcomes in the same evaluation pass. This trace is
  // optional in a displayed history and never enters a training checkpoint.
  const results = []
  const main = scoreTests(exp.engine,state,set.main,null,(top,probability,target) => {
    results.push([top,probability,target])
  })
  history.set(i, { step: state.step, main, results,
    other: set.contrast ? scoreTests(exp.engine, state, set.contrast) : null })
}

export function measureCurrent(exp) {
  if (!meter(exp)) return
  const stem = exp.stem
  if (!exp.pair || exp.pair.A.rows.length === 1) measureState(exp, stem, stem.rows.length - 1, lastState(stem))
  if (exp.pair) for (const side of sides) {
    const track = exp.pair[side]
    measureState(exp, track, track.rows.length - 1, lastState(track))
  }
}

export function measurementHistory(exp, examples = false) {
  const goals = meter(exp)
  if (!goals) return null
  const { id, label, other, interval, main } = goals
  const result = { id, label, other, interval, tests: main.map(({ prompt, answer }) => ({ prompt, answer })) }
  for (const side of sides) {
    const pair = exp.pair
    const base = pair ? pair.A.rows[0].step : exp.config.warmup
    const end = pair ? pair[side].rows.length - 1 : exp.stem.rows.length - 1 - base
    const points = []
    for (let at = -base; at <= end; at++) {
      const { track, i } = exp.locate(side, at)
      const point = histories.get(track)?.get(i)
      if (point) points.push(examples ? point : {step:point.step,main:point.main,other:point.other})
    }
    result[side] = { points, onset: firstSustained(points, 'main') }
  }
  return result
}

// Inject only the trusted built-in measurements that accompany the pinned archive.
// User files always calculate their own scores as each state is verified.
export function attachReadings(exp, recorded) {
  if (!recorded) return
  for (const side of sides) {
    for (const point of recorded[side].points) {
      const { track, i } = exp.locate(side, point.step - exp.config.warmup)
      if (!histories.has(track)) histories.set(track, new Map())
      histories.get(track).set(i, point)
    }
  }
}
