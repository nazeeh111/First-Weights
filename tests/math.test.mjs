import test from 'node:test'
import assert from 'node:assert/strict'
import { workspace } from '../docs/engine/cpu.js'
import { graph } from '../docs/engine/graph.js'
import { Engine, initialize, optimize, probabilities } from '../docs/engine/model.js'
import { sampleBatch, splitText } from '../docs/engine/data.js'

const spec = { seed: 17, width: 4, layers: 2, heads: 2, context: 4, batch: 2 }
const data = splitText('abcda '.repeat(20) + '雪', 4)

test('every derivative against central differences, including repeated tokens and both blocks', () => {
  const plan = graph(spec, 5)
  const w = Float64Array.from(initialize(plan).w)
  const f = workspace(plan, Float64Array)
  const x = [1, 2, 3, 1, 3, 2, 1, 4], y = [2, 3, 1, 2, 2, 1, 4, 3]
  const analytic = f(w, x, y, true).gradient.slice()
  const step = 1e-5
  let maxError = 0
  for (let i = 0; i < w.length; i++) {
    const old = w[i]
    w[i] = old + step
    const hi = f(w, x, y).loss
    w[i] = old - step
    const lo = f(w, x, y).loss
    w[i] = old
    const numerical = (hi - lo) / (2 * step)
    const error = Math.abs(numerical - analytic[i])
    maxError = Math.max(maxError, error)
    assert.ok(error < 2e-6 * (1 + Math.abs(numerical)), 'index ' + i + ', absolute error ' + error)
  }
  const cpu = workspace(plan)
  const single = cpu(w, x, y, true)
  assert.ok(single.gradient.every((v, i) => Math.abs(v - analytic[i]) < 2e-5))
  const independent = Array.from(y, (target, i) =>
    -Math.log(probabilities(single.logits.slice(i * 5, (i + 1) * 5))[target]))
  assert.ok(Math.abs(single.loss - independent.reduce((a, b) => a + b) / y.length) < 1e-6)
  console.log({ derivatives: w.length, maxError })
})

test('stable probabilities, future masking, normalization, projection and vocabulary isolation', () => {
  const engine = new Engine(spec, data)
  const state = engine.start()
  assert.deepEqual(probabilities([-1e6, 1e6, 1e6]), [0, 0.5, 0.5])
  assert.equal(engine.data.encode('雪')[0], 0)
  const probe = engine.probe(state, 'abc')
  assert.ok(Math.abs(probe.probs.reduce((s, v) => s + v) - 1) < 1e-12)
  assert.ok(Math.abs(probe.components.reduce((s, c) => s + c.value, 0) - probe.logits[probe.top]) < 1e-5)
  for (const row of probe.attention.flat()) {
    assert.ok(row.every(v => v >= 0 && v <= 1))
    assert.ok(Math.abs(row.reduce((a, b) => a + b) - 1) < 1e-6)
  }
  const f = workspace(graph(spec, engine.vocab.length, 1))
  const a = f(state.w, [1, 2, 3, 1]).logits.slice()
  const b = f(state.w, [1, 2, 3, 4]).logits
  assert.deepEqual(a.slice(0, 3 * engine.vocab.length), b.slice(0, 3 * engine.vocab.length))
  assert.notDeepEqual(a, b)
})

test('Adam bias correction and clipping against a hand-computed first step', () => {
  const f = values => Float32Array.from(values)
  const s = { step: 0, rng: 54, w: f([1, -1]), m: f([0, 0]), v: f([0, 0]) }
  const result = { loss: 1, gradient: f([3, -4]) }
  const { state, update } = optimize(s, result, { rng: 1 }, 0.01, [{ start: 0, size: 2 }])
  assert.equal(update.norm, 5)
  assert.equal(update.clip, 0.2)
  assert.deepEqual(state.m, f([0.06, -0.08]))
  assert.deepEqual(state.v, f([0.00036, 0.00064]))
  assert.deepEqual(state.w, f([0.99, -0.99]))
  assert.deepEqual(s.w, f([1, -1]))
})

test('inspection, generation and failed updates do not affect training', async () => {
  const a = new Engine(spec, data), b = new Engine(spec, data)
  let control = a.start(), observed = b.start()
  for (let i = 0; i < 12; i++) {
    const original = structuredClone(observed)
    b.probe(observed, 'ab', { layer: 1, head: 0 })
    b.validation(observed)
    b.generate(observed, 'abc', 9)
    await assert.rejects(b.step(observed, 0.01, { gradient() { throw Error('device gone') } }))
    assert.deepEqual(observed, original)
    assert.deepEqual(sampleBatch(spec, a.data.training, control.rng), sampleBatch(spec, b.data.training, observed.rng))
    control = (await a.step(control, 0.01)).state
    observed = (await b.step(observed, 0.01)).state
    assert.deepEqual(observed, control)
  }
  assert.ok(a.validation(control).loss < a.validation(a.start()).loss)
})
