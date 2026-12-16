import test from 'node:test'
import assert from 'node:assert/strict'
import { Experiment } from '../docs/engine/experiment.js'
import { save, recover, replay, sha256 } from '../docs/engine/archive.js'
import { preparePrefix, displayTimeline } from '../docs/lab/prefix.js'
import { example } from '../docs/lab/example.js'

async function setup() {
  const e = new Experiment({ ...example(), warmup: 3, updates: 4 })
  while (!e.done) await e.advance()
  return e
}

test('a recomputed checksum cannot conceal modified scores or undo metadata', async () => {
  const exp = await setup()
  const original = await save(exp)
  for (const alter of [
    r => r.top = (r.top + 1) % exp.engine.vocab.length,
    r => r.valid = 2000, r => r.confidence = 0, r => r.correct++,
    r => r.update.largest.before = r.update.largest.after,
    r => r.update.byTensor[1] += 0.1,
    r => r.update.largest.gradient = 123
  ]) {
    const obj = JSON.parse(original)
    alter(obj.body.pairs[0].B.rows[2])
    obj.digest = await sha256(JSON.stringify(obj.body))
    await assert.rejects(recover(JSON.stringify(obj)), /mismatch/)
  }
  exp.pair.A.rows[2].confidence = 0
  assert.equal((await replay(exp)).mismatch.step, 5)
})

test('each fork gets its own probe over the shared prefix, without rewriting ancestors', async () => {
  const exp = await setup()
  const parent = structuredClone(exp.pair)
  await exp.fork('B', 3, { prompt: 'x', updates: 2, rateA: 0.02, rateB: 0.002 })
  await exp.advance()
  await exp.fork('A', 1, { prompt: 't', updates: 1, rateA: 0.02, rateB: 0.002 })
  const restored = (await recover(await save(exp))).exp
  for (const run of [exp, restored]) {
    for (const pair of [1, 2]) {
      run.active = pair
      await preparePrefix(run)
      const trace = displayTimeline(run)
      for (let i = 0; i < trace.base; i++) {
        const result = await run.inspect(i - trace.base, run.pair.prompt)
        assert.equal(trace.A[i].top, result.A.before.top)
        assert.equal(trace.B[i].confidence, result.B.before.probs[result.B.before.top])
      }
    }
    assert.deepEqual(run.pairs[0], parent)
  }
})

test('budget estimate covers exact observed limit and the last complete pair can be saved', async () => {
  const { estimateBytes } = await import('../docs/lab/resources.js')
  const { limits, splitText } = await import('../docs/engine/data.js')
  const text = String.fromCodePoint(...Array.from({ length: 255 }, (_, i) => 1000 + i)) + 'abc'.repeat(15)
  const spec = { context: 2, width: 32, layers: 2, heads: 2, batch: 1, seed: 42 }
  const exp = new Experiment({ ...example(), texts: splitText(text, 2), spec, warmup: 0, updates: 314 })
  const size = estimateBytes(exp.engine.plan.weights.count, 0, 314, false)
  assert.ok(size >= limits.archive)
  // Reproduce the near-limit state using references to real checkpoints without
  // spending hundreds of updates. The UI suite also runs an actual limit case.
  await exp.advance()
  const saved = exp.pair.A.saved
  const length = saved.length
  while (saved.length < 60) saved.push(saved[1])
  await assert.rejects(exp.advance(), /budget/)
  saved.length = length
  assert.equal((await recover(await save(exp))).exp.pair.A.rows.length, 2)
})

test('GPU archive checks the whole state and adjacent weight deltas', async () => {
  const e = new Experiment({ ...example(), warmup: 0, updates: 2 })
  await e.runtime.use('webgpu', async engine => ({
    close() {}, gradient(w, x, y) { return engine.cpu(w, x, y, true) }
  }))
  await e.advance()
  await e.advance()
  const obj = JSON.parse(await save(e))
  await recover(JSON.stringify(obj))
  const big = obj.body.pairs[0].A.rows[1].update.largest
  big.before = big.after
  obj.digest = await sha256(JSON.stringify(obj.body))
  await assert.rejects(recover(JSON.stringify(obj)), /GPU weight change/)
})
