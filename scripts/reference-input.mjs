// Emit only the data and results needed by the independent Python oracle.
import { Engine } from '../docs/engine/model.js'
import { sampleBatch } from '../docs/engine/data.js'
import { copying } from '../docs/lab/lessons.js'

const checks = []
for (const spec of [
  { width: 4, heads: 2, layers: 1, batch: 2, context: 4, seed: 13 },
  { width: 6, heads: 3, layers: 2, batch: 2, context: 5, seed: 17 },
  copying().spec
]) {
  const e = new Engine(spec, copying().texts)
  const rate = 0.005
  let state = e.start()
  const steps = []
  for (let i = 0; i < 3; i++) {
    const { x, y } = sampleBatch(spec, e.data.training, state.rng)
    const r = e.cpu(state.w, x, y, true)
    const { loss } = r, logits = [...r.logits], gradients = [...r.gradient]
    const { state: next } = await e.step(state, rate)
    steps.push({ x: [...x], y: [...y], weights: [...state.w], m: [...state.m], v: [...state.v],
      loss, logits, gradients, after: [...next.w], afterM: [...next.m], afterV: [...next.v] })
    state = next
  }
  checks.push({ spec, vocab: e.vocab.length, rate, steps })
}
console.log(JSON.stringify(checks))
