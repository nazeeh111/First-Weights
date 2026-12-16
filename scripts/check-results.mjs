import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { spawnSync } from 'node:child_process'
import { task, developmentTasks, seeds, budget, trialSeed } from '../docs/study/tasks.js'
import { mean, propose, recommend } from '../docs/study/controller.js'
import { stream } from '../docs/engine/data.js'

const read = async file => JSON.parse(await readFile(file, 'utf8'))
const digest = bytes => createHash('sha256').update(bytes).digest('hex')
const raw = await read('results/trials.json')
const report = await read('docs/runs/summary.json')
const history = await read('docs/runs/history.json')
const sensitivity = await read('results/sensitivity.json')
const extra = await read('results/ablations.json')
const demo = await read('results/demo.json')
const inspection = await read('results/inspection.json')
const browser = await read('results/browser.json')
const onDevice = await read('results/device.json')
const recording = await read('docs/runs/sky.json')
assert.equal(report.inputs, raw.key)
assert.equal(sensitivity.key, raw.key)
for (const [file, hash] of Object.entries(raw.sources)) {
  assert.match(file, /^(research|docs\/(engine|study))\/[a-z]+\.(md|m?js)$/)
  assert.equal(digest(await readFile(file)), hash, file + ' differs from the measured implementation')
}
assert.equal(digest(await readFile('docs/runs/history.json')), raw.historySha256)
assert.equal(digest(JSON.stringify(recording.body)), recording.digest)
assert.equal(demo.digest, recording.digest)
assert.equal(inspection.digest, recording.digest)
assert.equal(demo.checked.mismatch, null)
assert.equal(inspection.verify.mismatch, null)
assert.ok(inspection.observations.length >= 3 && inspection.observations.every(r => r.endStatesEqual))
assert.ok(demo.trainMs < 300000 && browser.status === 'passed' && browser.timings.liveThroughPaintMs < 300000)
assert.ok(onDevice.observations[0].wallSeconds < 300)
const demoPair = recording.body.pairs[0]
for (const side of ['A','B']) {
  const rows = demoPair[side].rows
  const observed = rows[demo.score.first]
  const effect = inspection.effects[side]
  assert.equal(effect.step, observed.step)
  assert.equal(effect.original.top, recording.body.vocab[observed.top])
  assert.equal(effect.original.confidence, observed.confidence)
  assert.equal(effect.last.top, recording.body.vocab[rows.at(-1).top])
  assert.equal(effect.last.confidence, rows.at(-1).confidence)
  assert.equal(demo.score['mean' + side], mean(rows.slice(1).map(r => r.valid)))
}
assert.equal(demo.score.first, demoPair.A.rows.findIndex((r, i) => r.top !== demoPair.B.rows[i].top))
assert.equal(inspection.effects.B.exchangeRate.top, 'i')
assert.equal(inspection.effects.B.undoLargest.top, 'd')
assert.equal(extra.length, 2 * seeds.length * developmentTasks.length)
for (const def of developmentTasks) {
  const { test, texts, id } = task(def)
  const held = test()
  const windows = Array.from({ length: 24 }, (_, i) => held.slice(12 * i, 12 * i + 13))
  for (const field of ['train', 'validation']) {
    assert.equal(windows.filter(w => texts[field].includes(w)).length, sensitivity.overlap[id][field])
  }
}
for (const [arm, summary] of Object.entries(sensitivity.summary)) {
  const rows = extra.filter(r => r.arm === arm)
  const prior = arm === 'dropFailedSource' ? history.filter(r => r.success) : history.map(r => ({ ...r, success: true }))
  assert.equal(new Set(rows.map(r => r.id + ':' + r.seed)).size, 40)
  assert.equal(summary.cases, rows.length)
  assert.equal(summary.gain, mean(rows.map(r => r.gain)))
  for (const r of rows) {
    const ref = raw.cases.find(c => c.method === 'history' && c.id === r.id && c.seed === r.seed)
    assert.equal(r.local.length, budget.trials)
    for (const [slot, t] of r.local.entries()) {
      const expected = propose('history', ref.features, r.seed, r.local.slice(0, slot), prior)
      assert.equal(t.rate, expected.rate)
      assert.equal(t.seed, trialSeed(r.seed, slot))
      assert.equal(t.gain, t.before - t.after)
      assert.equal(t.initial, ref.local[slot].initial)
      assert.equal(t.rng, ref.local[slot].rng)
      assert.equal(t.tokens, ref.local[slot].tokens)
    }
    assert.equal(r.rate, recommend(r.local))
    assert.equal(r.refit.initial, ref.refit.initial)
    assert.equal(r.refit.rng, ref.refit.rng)
    assert.equal(r.refit.rate, r.rate)
    assert.equal(r.initial, ref.test.before)
    assert.equal(r.gain, r.initial - r.final)
    assert.equal(r.changedRecipe, r.rate !== ref.rate)
    assert.equal(r.changedSlots, r.local.filter((t, i) => t.rate !== ref.local[i].rate).length)
    assert.equal(r.difference, ref.test.gain - r.gain)
  }
  assert.equal(summary.changedRecipes, rows.filter(r => r.changedRecipe).length)
  assert.equal(summary.changedPaths, rows.filter(r => r.changedSlots).length)
  const differences = seeds.map(s => mean(rows.filter(r => r.seed === s).map(r => r.difference)))
  const random = stream(1407)
  const bootstrap = Array.from({ length: 10000 }, () =>
    mean(seeds.map(() => differences[Math.floor(random.next() * seeds.length)]))).sort((a, b) => a - b)
  assert.equal(summary.originalMinusAblation, mean(differences))
  assert.equal(summary.low, bootstrap[249])
  assert.equal(summary.high, bootstrap[9749])
}
const check = spawnSync(process.execPath, ['research/analyze.mjs', '--check'], { encoding: 'utf8' })
assert.equal(check.status, 0, check.stderr)
console.log('Verified source digests, recording, browser reports, 160 paired policy cases and 80 adaptive reruns.')
