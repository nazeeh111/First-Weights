import test from 'node:test'
import assert from 'node:assert/strict'
import { flags, copying, copyBanks, customTests } from '../docs/lab/lessons.js'
import { Laboratory, batchFor } from '../docs/engine/branches.js'
import { fingerprint, lastState } from '../docs/engine/experiment.js'
import { recover, replay, save, sha256 } from '../docs/engine/archive.js'
import { sampleBatch } from '../docs/engine/data.js'

test('a single edited training example changes only one batch, retains the control and resumes exactly', async () => {
  const e = new Laboratory({ ...copying(), warmup: 0, updates: 4 })
  while (!e.done) await e.advance()
  const original = structuredClone(e.pair)
  const previous = await e.seek('B', 1)
  const batch = sampleBatch(e.config.spec, e.engine.data.training, previous.rng)
  const { vocab } = e.engine
  const chars = Array.from(batch.x.slice(12, 24), id => vocab[id])
  const sequence = chars.join('') + (vocab[batch.y[23]] === 'A' ? 'B' : 'A')
  const fork = { updates: 3, rateA: e.pair.rateB, rateB: e.pair.rateB,
    prompt: e.pair.prompt, treatment: { kind: 'example', index: 1, sequence } }
  await assert.rejects(e.fork('B', 1, { ...fork, rateB: 0.07 }), /equal/)
  await assert.rejects(e.fork('B', 1, { ...fork, treatment: { ...fork.treatment, sequence: 'X'.repeat(13) } }), /vocabulary/)
  await e.fork('B', 1, fork)
  const changed = batchFor(e.engine, previous.rng, e.pair.B, 1)
  assert.deepEqual(changed.x, batch.x)
  assert.deepEqual([...changed.y].flatMap((y, i) => y === batch.y[i] ? [] : [i]), [23])
  assert.deepEqual(batchFor(e.engine, previous.rng, e.pair.B, 2), batch)
  await e.advance()
  assert.notEqual(fingerprint(lastState(e.pair.A)), fingerprint(lastState(e.pair.B)))
  const raw = await save(e)
  const restored = (await recover(raw)).exp
  assert.equal(await save(restored), raw)
  while (!e.done) assert.deepEqual(await e.advance(), await restored.advance())
  assert.deepEqual(lastState(e.pair.A), lastState(original.B))
  assert.deepEqual(e.pairs[0], original)
  assert.equal((await replay(restored)).mismatch, null)
  const body = JSON.parse(raw)
  body.body.pairs[1].treatment.sequence = 'A'.repeat(13)
  body.digest = await sha256(JSON.stringify(body.body))
  await assert.rejects(recover(JSON.stringify(body)), /mismatch|inconsistent/i)
})

test('same-offset curricula, custom challenges and a fork of a data fork retain their identities', async () => {
  const config = { ...flags(), warmup: 2, updates: 3, tests: [{ prompt: '0D', answer: '3' }] }
  const e = new Laboratory(config)
  while (!e.done) await e.advance()
  const { A, B } = e.pair
  assert.deepEqual(A.rows.map(r => r.update?.offsets), B.rows.map(r => r.update?.offsets))
  assert.notEqual(fingerprint(lastState(A)), fingerprint(lastState(B)))
  await e.fork('A', 2, { prompt: '0C', rateA: 0.01, rateB: 0.01, updates: 1 })
  await e.advance()
  const restored = (await recover(await save(e))).exp
  assert.deepEqual(restored.config.tests, config.tests)
  assert.deepEqual(restored.pairs, e.pairs)
  assert.equal((await replay(restored)).mismatch, null)
  assert.deepEqual(customTests('0D3', e.engine.vocab, 12), config.tests)
  assert.throws(() => customTests('YZ', e.engine.vocab, 12))
})

test('copy prompts are balanced, paired, distinct and absent from both text splits', () => {
  const { texts } = copying()
  const bank = copyBanks()
  const seen = new Set()
  for (const row of [...bank.screen, ...bank.calibration, ...bank.test]) {
    assert.equal(row.prompt[row.source], row.answer)
    assert.equal(row.prompt.at(-1), row.prompt[row.key])
    assert.equal(row.alternate[row.source], row.foil)
    assert.deepEqual([...row.prompt].sort(), [...row.alternate].sort())
    for (const text of [row.prompt, row.alternate]) {
      assert.ok(!seen.has(text) && !texts.train.includes(text) && !texts.validation.includes(text))
      seen.add(text)
    }
  }
  for (const c of 'ABCDEFGH') assert.equal(bank.test.filter(r => r.answer === c).length, 12)
})
