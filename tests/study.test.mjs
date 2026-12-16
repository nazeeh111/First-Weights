import test from 'node:test'
import assert from 'node:assert/strict'
import { describe, methods, propose, recommend, rates, previousBest } from '../docs/study/controller.js'
import { historyTasks, developmentTasks, task, trialSeed, seeds } from '../docs/study/tasks.js'
import { trial } from '../docs/study/trial.js'

test('fresh ignores source trials, history learns from successes and failures, no policy reads test', () => {
  const features = [1, 2, 0, 0, 0]
  const history = rates.map((rate, i) => ({ features, rate, gain: i, success: true }))
  const p = () => propose('history', features, 7, [], history)
  const fresh = () => propose('fresh', features, 7, [], history)
  const before = fresh(), best = p()
  const fail = history.find(r => r.rate === best.rate)
  fail.gain = -10
  fail.success = false
  assert.notEqual(p().rate, best.rate)
  assert.ok(p().ranks.some(r => r.failures > 0))
  assert.deepEqual(fresh(), before)
  assert.equal(propose('previous', features, 7, [], history).rate, previousBest(history))
  const local = [{ rate: 0.002, gain: 2, success: true, get test() { throw Error('leak') } }]
  for (const method of methods) assert.ok(propose(method, features, 7, local, history).rate > 0)
  assert.equal(recommend(local), 0.002)
})

test('unseen task definitions, data stream separation, distinct slots and identical paired starts', async () => {
  const all = [...historyTasks, ...developmentTasks]
  assert.equal(new Set(all.map(row => row[0])).size, all.length)
  const streams = all.flatMap(def => {
    const { texts, test, spec } = task(def)
    assert.ok(describe(texts.train, spec).every(Number.isFinite))
    return [texts.train, texts.validation, test()]
  })
  assert.equal(new Set(streams).size, streams.length)
  const slots = seeds.flatMap(seed => [0, 1, 2, 3, 4].map(i => trialSeed(seed, i)))
  assert.equal(new Set(slots).size, slots.length)
  const { spec, texts } = task(developmentTasks[0])
  const run = rate => trial({ spec, texts, seed: 42, rate, steps: 3 })
  const a = await run(0.01), b = await run(0.03)
  assert.equal(a.initial, b.initial)
  assert.equal(a.rng, b.rng)
  assert.notEqual(a.final, b.final)
})
