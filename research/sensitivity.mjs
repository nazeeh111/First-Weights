// Post-study checks prompted by source-failure and overlap audits. The original
// policies, trajectories and test results stay frozen. Only the named information
// is removed, with matching starting states and a full adaptive refit each time.
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
import { task, developmentTasks, budget, seeds, trialSeed } from '../docs/study/tasks.js'
import { propose, recommend, describe, mean } from '../docs/study/controller.js'
import { trial } from '../docs/study/trial.js'
import { stream } from '../docs/engine/data.js'

const publish = process.argv.includes('--record')
const out = publish ? 'results' : 'work/study'
const runs = publish ? 'docs/runs' : out
const history = JSON.parse(await readFile(runs + '/history.json', 'utf8'))
const raw = JSON.parse(await readFile(out + '/trials.json', 'utf8'))
const cases = []
const overlap = {}
const start = performance.now()
await mkdir('work/sensitivity', { recursive: true })

function novelWindows(def, text, train, valid) {
  // Count full input-plus-target windows for each 12-character evaluation block.
  const windows = Array.from({ length: 24 }, (_, j) => text.slice(j * 12, j * 12 + 13))
  const match = (needle, haystack) => haystack.includes(needle)
  return { windows: windows.length, train: windows.filter(w => match(w, train)).length,
    validation: windows.filter(w => match(w, valid)).length,
    either: windows.filter(w => match(w, train) || match(w, valid)).length,
    task: def[0] }
}

for (const def of developmentTasks) {
  const { id, spec, texts, test } = task(def)
  overlap[id] = novelWindows(def, test(), texts.train, texts.validation)
  const features = describe(texts.train, spec)
  for (const seed of seeds) {
    const ref = raw.cases.find(r => r.id === id && r.seed === seed && r.method === 'history')
    for (const arm of ['dropFailedSource', 'ignoreFailureFlag']) {
      const prior = arm === 'dropFailedSource' ? history.filter(r => r.success) : history.map(r => ({ ...r, success: true }))
      const local = []
      const begin = performance.now()
      for (let slot = 0; slot < budget.trials; slot++) {
        // ignoreFailureFlag suppresses only the historical failure flag, leaving
        // the target's own online observations and their failure flags untouched.
        const choice = propose('history', features, seed, local, prior)
        const row = await trial({ spec, texts, seed: trialSeed(seed, slot), rate: choice.rate, steps: budget.steps })
        assert.equal(row.initial, ref.local[slot].initial)
        assert.equal(row.rng, ref.local[slot].rng)
        local.push(row)
      }
      const rate = recommend(local)
      const refit = await trial({ spec, texts, rate, steps: budget.steps, seed: trialSeed(seed, budget.trials), keep: true })
      assert.equal(refit.record.initial, ref.refit.initial)
      const evaluate = refit.engine.evaluator(refit.engine.data.encode(test()), 24)
      const initial = evaluate(refit.engine.start()).loss
      const final = evaluate(refit.state).loss
      const gain = initial - final
      assert.equal(initial, ref.test.before)
      if (rate === ref.rate) assert.equal(gain, ref.test.gain)
      const record = { id, seed, arm, local, rate, refit: refit.record, initial, final, gain,
        changedSlots: local.filter((t, i) => t.rate !== ref.local[i].rate).length,
        changedRecipe: rate !== ref.rate, difference: ref.test.gain - gain, totalMs: performance.now() - begin }
      cases.push(record)
      await writeFile('work/sensitivity/' + id + '-' + seed + '-' + arm + '.json', JSON.stringify(record))
    }
    console.log(id, seed, cases.length)
  }
}

const summary = {}
for (const arm of ['dropFailedSource', 'ignoreFailureFlag']) {
  const rows = cases.filter(r => r.arm === arm)
  const bySeed = seeds.map(s => mean(rows.filter(r => r.seed === s).map(r => r.difference)))
  const rng = stream(1407)
  const boot = Array.from({ length: 10000 }, () =>
    mean(seeds.map(() => bySeed[Math.floor(rng.next() * seeds.length)]))).sort((a, b) => a - b)
  summary[arm] = { cases: rows.length, changedPaths: rows.filter(r => r.changedSlots > 0).length,
    changedRecipes: rows.filter(r => r.changedRecipe).length, gain: mean(rows.map(r => r.gain)),
    originalMinusAblation: mean(bySeed), low: boot[249], high: boot[9749],
    trainingTargets: rows.length * (budget.trials + 1) * budget.steps * budget.context * budget.batch,
    totalMs: rows.reduce((s, r) => s + r.totalMs, 0) }
}
const report = { key: raw.key, wallMs: performance.now() - start, overlap, summary }
await writeFile(out + '/sensitivity.json', JSON.stringify(report, null, 2) + '\n')
await writeFile(out + '/ablations.json', JSON.stringify(cases) + '\n')
console.log(report)
