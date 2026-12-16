import assert from 'node:assert/strict'
import test from 'node:test'
import { Experiment, comparison, lastState, fingerprint } from '../docs/engine/experiment.js'
import { save, recover, replay, sha256, metricsCSV } from '../docs/engine/archive.js'
import { splitText } from '../docs/engine/data.js'
import { example } from '../docs/lab/example.js'

function tiny(extra = {}) {
  return new Experiment({ ...example(), spec: { seed: 42, width: 8, layers: 1, heads: 2, context: 6, batch: 2 },
    warmup: 3, updates: 14, ...extra })
}

test('matched forks are isolated, including both Adam tensors and sampler', async () => {
  const exp = tiny({ rateB: 0.002 })
  while (!exp.pair) await exp.advance()
  const { A, B } = exp.pair
  for (const key of ['w', 'v', 'm']) {
    const a = lastState(A)[key], b = lastState(B)[key]
    assert.notEqual(a.buffer, b.buffer)
    const old = a[3]
    a[3]++
    assert.equal(b[3], old)
    a[3] = old
  }
  while (!exp.done) await exp.advance()
  assert.deepEqual(A.rows, B.rows)
  assert.deepEqual(lastState(A), lastState(B))
  assert.equal(comparison(exp.pair).winner, 'tie')
  assert.equal(comparison(exp.pair).first, null)
})

test('checkpoint export, interrupted resume, nested fork, prefix, head undo and full replay', async () => {
  const exp = tiny()
  await exp.advance()
  const prefix = (await recover(await save(exp))).exp
  await prefix.advance()
  assert.equal(prefix.stem.rows.length, 3)
  for (let i = 0; i < 9; i++) await exp.advance()
  const restored = await recover(await save(exp, 'B'))
  const other = restored.exp
  assert.equal(restored.guess, 'B')
  while (!exp.done) {
    assert.deepEqual(await exp.advance(), await other.advance())
  }
  const score = comparison(other.pair)
  assert.equal(score.first, other.pair.A.rows.findIndex((r, i) => r.top !== other.pair.B.rows[i].top))
  const initial = await other.inspect(5, 'the sky is ')
  const muted = await other.inspect(5, 'the sky is ', { layer: 0, head: 0 })
  assert.deepEqual(initial.B.before, muted.B.before)
  assert.notDeepEqual(muted.B.after.probs, initial.B.before.probs)
  assert.deepEqual(await other.inspect(5, 'the sky is '), initial)
  const base = await other.seek('B', 5)
  await other.fork('B', 5, { prompt: 'the sea is ', rateA: 0.01, rateB: 0.03, updates: 2 })
  assert.deepEqual(lastState(other.pair.A), base)
  assert.deepEqual(await other.seek('A', -1), await other.seek('B', 4, 0))
  while (!other.done) await other.advance()
  assert.deepEqual(exp.pair, other.pairs[0])
  await other.fork('A', -2, { prompt: 'fox', rateA: 0.01, rateB: 0.02, updates: 4 })
  await other.advance()
  const file = await save(other)
  const read = (await recover(file)).exp
  assert.equal(await save(read), file)
  assert.equal((await replay(read)).mismatch, null)
  assert.deepEqual(await other.advance(), await read.advance())
  assert.ok(metricsCSV(read).includes('3,2/A/-2,B,'))
  assert.ok(!metricsCSV(read).includes('sky'))
})

test('GPU loss during second child retries the whole pair on CPU', async () => {
  const run = tiny({ warmup: 0 }), control = tiny({ warmup: 0 })
  const warnings = []
  run.runtime.warn = w => warnings.push(w)
  let calls = 0
  await run.runtime.use('webgpu', async () => ({
    close() {}, async gradient(w, x, y) {
      if (++calls === 2) throw Error('lost')
      const r = run.engine.cpu(w, x, y, true)
      r.gradient.fill(0)
      return r
    }
  }))
  assert.deepEqual(await run.advance(), await control.advance())
  assert.equal(calls, 2)
  assert.deepEqual(run.pair, control.pair)
  assert.equal(run.runtime.name, 'cpu')
  await run.runtime.use('webgpu', async () => { throw Error('no adapter') })
  assert.equal(warnings.length, 2)
  assert.ok(warnings[0].includes('lost'))
  assert.ok(warnings[1].includes('no adapter'))
})

test('bounded data, invalid shapes, malformed and modified archives are rejected', async () => {
  assert.throws(() => tiny({ updates: 100000 }))
  assert.throws(() => tiny({ rateA: Infinity }))
  assert.throws(() => tiny({ spec: { ...example().spec, heads: 3 } }))
  assert.throws(() => splitText('abc', 5))
  assert.throws(() => splitText('x'.repeat(300000), 5))
  assert.throws(() => tiny({ texts: { train: String.fromCodePoint(...Array.from({ length: 257 }, (_, i) => i + 40)), validation: 'abcdefghi' } }))
  const exp = tiny({ warmup: 0 })
  await exp.advance()
  const text = await save(exp)
  await assert.rejects(recover(text.replace('sky', 'sly')), /checksum/)
  const file = JSON.parse(text)
  file.body.pairs[0].A.rows[1].update.offsets[0]++
  file.digest = await sha256(JSON.stringify(file.body))
  await assert.rejects(recover(JSON.stringify(file)), /order/)
  assert.equal(fingerprint(lastState(exp.pair.B)), exp.pair.B.rows.at(-1).hash)
})
