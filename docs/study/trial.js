import { Engine } from '../engine/model.js'
import { Runtime, fingerprint } from '../engine/experiment.js'

// A trial uses the same decoder, training step, sampler and checkpoints as
// the viewer. The controller receives a numeric observation after it finishes.
export async function trial({ spec, texts, seed, rate, steps, backend = 'cpu', onStep, warn, keep = false }) {
  const start = performance.now()
  const engine = new Engine({ ...spec, seed }, texts)
  const runtime = new Runtime(engine, warn)
  await runtime.use(backend)
  let state = engine.start()
  const initial = fingerprint(state)
  const prepare = performance.now()
  const validation = engine.evaluator(engine.data.valid, 24)
  const before = validation(state).loss
  const curve = [{ step: 0, loss: before }]
  let trainMs = 0, validateMs = performance.now() - prepare
  const backends = new Set()
  try {
    for (let i = 1; i <= steps; i++) {
      const begin = performance.now()
      const [output] = await runtime.advance([state], [rate])
      state = output.state
      backends.add(runtime.name)
      const end = performance.now()
      trainMs += end - begin
      if (i % 8 === 0 || i === steps) {
        curve.push({ step: i, loss: validation(state).loss })
        validateMs += performance.now() - end
      }
      if (onStep) await onStep(i, steps)
    }
    const after = curve.at(-1).loss
    const record = {
      seed, rate, steps, tokens: steps * spec.batch * spec.context,
      initial, final: fingerprint(state), rng: state.rng, backends: [...backends],
      before, after, gain: before - after, success: after < before, curve,
      cost: { setupMs: prepare - start, trainMs, validateMs, totalMs: performance.now() - start }
    }
    return keep ? { record, engine, state } : record
  } finally { runtime.close() }
}
