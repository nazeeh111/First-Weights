import test from 'node:test'
import assert from 'node:assert/strict'
import { setup, setups, verifySplits, seeds } from '../research/novel/splits.mjs'
import { choose, paired } from '../research/novel/plan.mjs'
import { rates } from '../docs/study/controller.js'
import { trialSeed } from '../docs/study/tasks.js'

test('all full context strings are disjoint and vocabularies cover held-out text', () => {
  for (const id of setups) {
    const { texts, test } = setup(id)
    const sequences = [texts.train, texts.validation, test()]
    const grams = sequences.map(text => new Set(Array.from({ length: text.length - 11 }, (_, i) => text.slice(i, i + 12))))
    for (let i = 1; i < grams.length; i++) for (const prefix of grams[i]) {
      assert.ok(!grams.slice(0, i).some(g => g.has(prefix)))
    }
    assert.ok(Object.values(verifySplits(id)).every(n => n === 0))
  }
})

test('fresh control slots and paired intervals', () => {
  const all = new Set()
  for (const seed of seeds) {
    const chosen = []
    for (let i = 0; i < 5; i++) {
      all.add(trialSeed(seed, i))
      const rate = choose('random', [], seed, chosen, [])
      assert.ok(rates.includes(rate) && !chosen.includes(rate))
      chosen.push(rate)
    }
  }
  assert.equal(all.size, 60)
  const rows = setups.flatMap(id => seeds.flatMap(seed => ['history','fresh'].map(policy =>
    ({ id, seed, policy, test: { gain: policy === 'history' ? 3 : 2 } }))))
  const estimated = paired(rows, 'fresh')
  assert.deepEqual([estimated.mean, estimated.low, estimated.high, estimated.wins], [1, 1, 1, 72])
  assert.throws(() => paired(rows.slice(1), 'fresh'))
})
