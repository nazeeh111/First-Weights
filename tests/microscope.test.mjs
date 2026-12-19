import assert from 'node:assert/strict'
import test from 'node:test'
import { Engine, probabilities } from '../docs/engine/model.js'
import { intervene, attentionTrace, combinations, transition, weightTrace } from '../docs/engine/microscope.js'
import { copying } from '../docs/lab/lessons.js'
import { Laboratory } from '../docs/engine/branches.js'

const c = copying()
const engine = new Engine(c.spec, c.texts)
const state = engine.start(), prompt = 'BADCGEBA'
const equal = (x, y, tol = 1e-6) => assert.ok(Math.abs(x - y) < tol, x + ' vs ' + y)

test('actual query × key, softmax and weighted value reconstruct every selected head', () => {
  for (const layer of [0, 1]) for (const head of [0, 1]) {
    const t = attentionTrace(engine, state, prompt, layer, head)
    const weights = probabilities(t.rows.map(r => r.scaled))
    for (const [i, row] of t.rows.entries()) {
      equal(weights[i], t.rows.at(-1).weights[i])
      assert.equal(row.weights.length, i + 1)
      equal(row.weights.reduce((s, v) => s + v), 1)
    }
    t.mixed.forEach((v, j) => equal(v, t.rows.reduce((s, row, i) => s + weights[i] * row.value[j], 0)))
  }
})

test('patch identities, causal mask, final-layer equivalence, isolation and bad inputs', () => {
  const old = structuredClone(state)
  const ref = engine.probe(state, prompt)
  for (const stage of ['head', 'mlp', 'residual']) for (const layer of [0, 1]) {
    const edit = { kind: 'activation', layer, head: 1, stage }
    const same = intervene(engine, state, prompt, { ...edit, donor: prompt })
    assert.deepEqual(same.probs, ref.probs)
    const moved = intervene(engine, state, prompt, { ...edit, donor: 'BAGCDEBA' })
    assert.notDeepEqual(moved.probs, ref.probs)
    const trace = attentionTrace(engine, state, prompt, layer, 1)
    const value = trace.activations[stage][3][1]
    assert.deepEqual(intervene(engine, state, prompt, { ...edit, position: 3, channel: 1, value }).probs, ref.probs)
  }
  const head = { kind: 'activation', layer: 1, head: 0, value: 0 }
  const last = intervene(engine, state, prompt, head)
  assert.deepEqual(last.probs, engine.probe(state, prompt, { layer: 1, head: 0 }).probs)
  assert.deepEqual(intervene(engine, state, prompt, { ...head, position: 1 }).probs, ref.probs)
  assert.throws(() => intervene(engine, state, prompt, { ...head, donor: 'hi' }))
  assert.throws(() => intervene(engine, state, prompt, { ...head, channel: 100 }))
  assert.throws(() => intervene(engine, state, prompt, { kind: 'weight', index: 0, value: NaN }))
  assert.deepEqual(state, old)
  assert.deepEqual(engine.probe(state, prompt), ref)
})

test('all 16 mixtures use the actual endpoints and the four allocations sum to the probability change', async () => {
  const exp = new Laboratory({ ...c, warmup: 0, updates: 2 })
  await exp.advance()
  const { old, state: after } = await transition(exp, 'B', 1)
  const mix = combinations(exp.engine, old, after, prompt)
  assert.deepEqual(mix.masks[0].probs, engine.probe(old, prompt).probs)
  assert.deepEqual(mix.masks[15].probs, engine.probe(after, prompt).probs)
  equal(mix.contributions.reduce((s, t) => s + t.phi, 0), mix.masks[15].probability - mix.masks[0].probability, 1e-12)
  const ref = await weightTrace(exp, 'B', 1)
  equal(ref.before - ref.rate * ref.direction, ref.after)
  equal(ref.raw, exp.pair.B.rows[1].update.largest.gradient)
  assert.deepEqual(intervene(exp.engine, after, prompt, { kind: 'weight', index: ref.index, value: ref.after }).probs,
    exp.engine.probe(after, prompt).probs)
  assert.deepEqual(exp.engine.start(), old)
})
