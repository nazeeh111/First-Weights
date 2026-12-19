import { verifySource } from '../provenance.mjs'
import { readFile, writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import { trialSeed, budget } from '../../docs/study/tasks.js'
import { describe, recommend, mean } from '../../docs/study/controller.js'
import { policies, choose, paired } from './plan.mjs'
import { seeds, setups, setup, verifySplits } from './splits.mjs'

const recording = process.argv.includes('--record')
const local = process.argv.includes('--local')
const folder = local ? 'work/novel' : 'results/novel'
const sha = x => createHash('sha256').update(x).digest('hex')
const raw = await readFile(folder + '/trials.json')
const history = JSON.parse(await readFile('docs/runs/history.json'))
// Immutable release v1.0.0. Source trial costs were observed in that release.
const priorInputs = {
  commit:'2c04ba5bdf6037f8257c048f63d0ac823f4f6ee1',
  summary:'9d6adc1974eeedd4a9a4fc15f3c84563becce99e446725f5a8ed1d8c3c99f8db',
  history:'188b610fda9e3f20c49975639ff0dc7187de313f6d91b69f34adea9bdde68d5f'
}
const previous = await readFile('docs/runs/summary.json')
assert.equal(sha(previous), priorInputs.summary)
assert.equal(sha(await readFile('docs/runs/history.json')), priorInputs.history)
const source = JSON.parse(previous).source
assert.equal(source.totalMs, history.reduce((s,r) => s + r.cost.totalMs,0))
assert.equal(source.tokens, history.reduce((s,r) => s + r.tokens,0))
assert.equal(source.failures, history.filter(r => r.gain <= 0).length)
const run = JSON.parse(raw)
const { device, sources, rows } = run
const files = ['research/novel/protocol.md','research/novel/splits.mjs','research/novel/run.mjs','research/novel/plan.mjs',
  'docs/runs/history.json', ...['controller','tasks','trial'].map(x => 'docs/study/' + x + '.js'),
  ...['cpu','graph','data','experiment','gpu','model'].map(x => 'docs/engine/' + x + '.js')]
assert.deepEqual(Object.keys(sources), files)
for (const path of files) await verifySource(path,sources[path],!local)
assert.equal(run.key, sha(JSON.stringify({ device, sources })))
assert.deepEqual([run.seeds, run.policies, run.budget], [seeds, policies, budget])
assert.equal(history.length, source.count)
assert.equal(rows.length, 360)
assert.equal(new Set(rows.map(r => [r.id, r.seed, r.policy].join('-'))).size, rows.length)
const perSlot = budget.batch * budget.context * budget.steps
const timings = ['discovery', 'refit', 'test', 'replay', 'total', 'decisions']
const sheet = [['task','seed','policy','rate','test_initial','test_final','gain','full_initial','full_final','full_gain',
  'correct_of_288','full_correct_of_24','replay_hash', ...timings.map(k => k + '_ms')]]
let caseNo = 0
for (const [i, id] of setups.entries()) {
  const { spec, texts, test } = setup(id)
  const features = describe(texts.train, spec)
  assert.deepEqual(run.splits[id], { spec, counts: verifySplits(id), train: sha(texts.train),
    validation: sha(texts.validation), test: sha(test()) })
  for (const [j, seed] of seeds.entries()) {
    const slots = new Map(), predictions = new Map()
    let baseline
    for (let k = 0; k < policies.length; k++) {
      const policy = policies[(i + j + k) % policies.length]
      const row = rows[caseNo++]
      const { local, refit, rate, replay, ms, test: measurement } = row
      assert.deepEqual([row.id, row.seed, row.policy], [id, seed, policy])
      assert.equal(local.length, budget.trials)
      for (const [slot, t] of [...local, refit].entries()) {
        assert.equal(t.steps, budget.steps)
        assert.equal(t.tokens, perSlot)
        assert.equal(t.seed, trialSeed(seed, slot))
        assert.equal(t.gain, t.before - t.after)
        assert.equal(t.success, t.gain > 0)
        assert.deepEqual(t.backends, ['cpu'])
        assert.deepEqual(t.curve.map(p => p.step), [0,8,16,24,32])
        assert.equal(t.before, t.curve[0].loss)
        assert.equal(t.after, t.curve.at(-1).loss)
        if (slot < budget.trials) assert.equal(t.rate, choose(policy, features, seed, local.slice(0, slot), history))
        const common = [t.initial, t.before, t.rng]
        if (k) assert.deepEqual(slots.get(slot), common)
        else slots.set(slot, common)
        const choice = slot + '-' + t.rate
        const result = [t.curve, t.final]
        if (predictions.has(choice)) assert.deepEqual(predictions.get(choice), result)
        else predictions.set(choice, result)
      }
      assert.equal(rate, recommend(local))
      assert.equal(rate, refit.rate)
      assert.equal(replay, refit.final)
      const { before, after, gain, fullGain, targets, fullTargets } = measurement
      if (k) assert.deepEqual(before, baseline)
      else baseline = before
      assert.equal(gain, before.loss - after.loss)
      assert.equal(fullGain, before.full - after.full)
      assert.deepEqual([targets, fullTargets], [288, 24])
      for (const score of [before,after]) {
        assert.ok([score.loss, score.full].every(x => x >= 0 && Number.isFinite(x)))
        assert.ok(Number.isInteger(score.correct) && score.correct >= 0 && score.correct <= targets)
        assert.ok(Number.isInteger(score.fullCorrect) && score.fullCorrect >= 0 && score.fullCorrect <= fullTargets)
      }
      const controlKey = 'test-' + rate
      if (predictions.has(controlKey)) assert.deepEqual(measurement, predictions.get(controlKey))
      else predictions.set(controlKey, measurement)
      assert.ok(timings.every(t => Number.isFinite(ms[t]) && ms[t] >= 0))
      assert.ok(ms.decisions <= ms.discovery)
      assert.ok(Math.abs(ms.discovery + ms.refit + ms.test + ms.replay - ms.total) < 1e-4)
      sheet.push([id, seed, policy, rate, before.loss, after.loss, gain, before.full, after.full, fullGain,
        after.correct, after.fullCorrect, replay, ...timings.map(t => ms[t])])
    }
  }
}
const contrasts = field => Object.fromEntries(policies.slice(1).map(k => [k, paired(rows, k, field)]))
const byPolicy = Object.fromEntries(policies.map(policy => {
  const cases = rows.filter(r => r.policy === policy)
  const average = fn => mean(cases.map(fn))
  const failed = cases.flatMap(r => r.local).filter(t => !t.success).length
  const ms = Object.fromEntries(timings.map(t => [t, cases.reduce((sum, row) => sum + row.ms[t], 0)]))
  const prior = ['previous','history'].includes(policy) ? source.totalMs : 0
  return [policy, {
    cases: cases.length, failed, validation: average(r => r.refit.gain),
    before: average(r => r.test.before.loss), after: average(r => r.test.after.loss), gain: average(r => r.test.gain),
    accuracy: average(r => r.test.after.correct / r.test.targets),
    fullGain: average(r => r.test.fullGain), fullAccuracy: average(r => r.test.after.fullCorrect / r.test.fullTargets),
    discoveryTokens: cases.length * perSlot * budget.trials, refitTokens: cases.length * perSlot,
    replayTokens: cases.length * perSlot, ms: { ...ms, prior, allIn: prior + ms.total }
  }]
}))
const summary = { raw: sha(raw), inputs: run.key, priorInputs, device, source, budget, setups, seeds, cases: rows.length, wallMs: run.wallMs,
  paired: contrasts('gain'), full: contrasts('fullGain'), byPolicy }
const csv = sheet.map(row => row.join(',')).join('\n') + '\n'
const outputs = [[folder + '/cases.csv', csv], [local ? folder + '/summary.json' : 'docs/runs/novel.json', JSON.stringify(summary, null, 2) + '\n']]
for (const [file, text] of outputs) {
  if (recording || local) await writeFile(file, text)
  else assert.ok(text === await readFile(file, 'utf8'), file + ' no longer matches paired estimates')
}
console.table(Object.entries(byPolicy).map(([policy, v]) => ({ policy, gain: v.gain, fullGain: v.fullGain,
  failures: v.failed, accuracy: v.accuracy, totalSec: v.ms.total / 1000 })))
for (const bank of [summary.paired, summary.full]) {
  console.table(Object.entries(bank).map(([control, { mean, low, high, wins, ties, losses }]) =>
    ({ control, mean, low, high, wins, ties, losses })))
}
console.log('Verified all 360 cases and 1,800 matched slots including refits. Raw SHA-256', sha(raw))
