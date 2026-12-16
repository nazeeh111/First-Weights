import { readFile, writeFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { stream } from '../docs/engine/data.js'
import { describe, mean, methods, propose, rates, recommend, previousBest } from '../docs/study/controller.js'
import { budget, developmentTasks, historyTasks, seeds, sourceSeeds, task, trialSeed } from '../docs/study/tasks.js'

const checking = process.argv.includes('--check')
const publish = checking || process.argv.includes('--record')
const out = publish ? 'results' : 'work/study'
const runs = publish ? 'docs/runs' : out
const raw = JSON.parse(await readFile(out + '/trials.json', 'utf8'))
const text = await readFile(runs + '/history.json', 'utf8')
const history = JSON.parse(text)
const digest = data => createHash('sha256').update(data).digest('hex')
assert.equal(digest(text), raw.historySha256)
assert.deepEqual(raw.budget, budget)
assert.deepEqual(raw.seeds, seeds)
assert.deepEqual(raw.sourceSeeds, sourceSeeds)
assert.deepEqual(raw.rates, rates)
assert.equal(raw.previous, previousBest(history))
const one = (rows, condition) => {
  const found = rows.filter(condition)
  assert.equal(found.length, 1)
  return found[0]
}
const sum = (rows, get) => rows.reduce((s, r) => s + get(r), 0)
const cost = (rows, name) => sum(rows, row => row.cost[name])
const group = (keys, fn) => Object.fromEntries(keys.map(k => [k, fn(k)]))
const ids = developmentTasks.map(r => r[0])
const select = (id, seed, method) => one(raw.cases, r => id === r.id && seed === r.seed && method === r.method)

function validate(row) {
  assert.equal(row.gain, row.before - row.after)
  assert.equal(row.success, row.gain > 0)
  assert.equal(row.steps, budget.steps)
  assert.equal(row.tokens, budget.steps * budget.batch * budget.context)
  assert.deepEqual(row.backends, ['cpu'])
  assert.equal(row.curve.length, 1 + budget.steps / 8)
  assert.equal(row.curve[0].loss, row.before)
  assert.equal(row.curve.at(-1).loss, row.after)
  for (const v of [...Object.values(row.cost), row.before, row.after]) assert.ok(Number.isFinite(v) && v >= 0)
}
assert.equal(history.length, historyTasks.length * sourceSeeds.length * rates.length)
for (const def of historyTasks) {
  const { id, texts, spec } = task(def)
  assert.ok(!ids.includes(id))
  for (const seed of sourceSeeds) {
    const hashes = new Set()
    for (const rate of rates) {
      const row = one(history, r => r.id === id && r.seed === seed && r.rate === rate)
      validate(row)
      hashes.add(row.initial + ':' + row.rng)
      assert.deepEqual(row.features, describe(texts.train, spec))
    }
    assert.equal(hashes.size, 1)
  }
}
assert.equal(raw.cases.length, ids.length * seeds.length * methods.length)
let omitFailuresChanges = 0
for (const def of developmentTasks) {
  const { id, texts, spec } = task(def)
  const features = describe(texts.train, spec)
  for (const seed of seeds) {
    const paired = Array.from({ length: budget.trials + 1 }, () => new Set())
    for (const method of methods) {
      const row = select(id, seed, method)
      assert.deepEqual(row.features, features)
      assert.equal(row.local.length, budget.trials)
      for (const [i, r] of [...row.local, row.refit].entries()) {
        validate(r)
        paired[i].add(r.initial + ':' + r.rng)
        assert.equal(r.seed, trialSeed(seed, i))
        if (i < budget.trials) {
          const seen = row.local.slice(0, i)
          const proposed = propose(method, features, seed, seen, history)
          assert.equal(r.rate, proposed.rate)
          assert.deepEqual(r.ranks, proposed.ranks ?? null)
          if (method === 'history' && r.rate !== propose(method, features, seed, seen, history.filter(t => t.success)).rate) {
            omitFailuresChanges++
          }
        }
      }
      assert.equal(row.rate, recommend(row.local))
      assert.equal(row.rate, row.refit.rate)
      assert.equal(row.refit.final, row.replayHash)
      assert.equal(row.test.before, select(id, seed, 'fresh').test.before)
      assert.equal(row.test.gain, row.test.before - row.test.after)
      assert.equal(row.test.total, 288)
    }
    assert.ok(paired.every(hashes => hashes.size === 1))
  }
}

function descriptive(rows) {
  return {
    before: mean(rows.map(r => r.test.before)),
    after: mean(rows.map(r => r.test.after)),
    gain: mean(rows.map(r => r.test.gain)),
    accuracy: mean(rows.map(r => r.test.correct / r.test.total)),
    proposed: group([...new Set(rows.map(r => r.rate))], rate => rows.filter(r => r.rate === rate).length)
  }
}
function compare(other) {
  const differences = group(ids, id => seeds.map(seed =>
    select(id, seed, 'history').test.gain - select(id, seed, other).test.gain))
  const rows = Object.values(differences)
  const all = rows.flat()
  // Keep a seed's entire vector of task outcomes together in every draw.
  const bySeed = seeds.map((_, j) => mean(rows.map(row => row[j])))
  const random = stream(1407)
  const boot = Array.from({ length: 10000 }, () =>
    mean(seeds.map(() => bySeed[Math.floor(random.next() * seeds.length)]))).sort((a, b) => a - b)
  return {
    mean: mean(all), low: boot[249], high: boot[9749], bySeed, differences,
    wins: all.filter(x => x > 0).length, ties: all.filter(x => x === 0).length, losses: all.filter(x => x < 0).length,
    byTask: group(ids, id => mean(differences[id])),
    excluding: group(ids, id => mean(ids.filter(k => k !== id).flatMap(k => differences[k])))
  }
}

const sourceMs = cost(history, 'totalMs')
const measured = group(methods, method => {
  const rows = raw.cases.filter(row => row.method === method)
  const prior = ['history', 'previous'].includes(method) ? sourceMs : 0
  const discovery = rows.flatMap(r => r.local)
  const refits = rows.map(r => r.refit)
  return { ...descriptive(rows), cases: rows.length, priorMs: prior,
    costsMs: group(['decisionMs', 'discoveryMs', 'refitMs', 'testMs', 'replayMs', 'totalMs'], k => cost(rows, k)),
    allInMs: cost(rows, 'totalMs') + prior,
    refitAndTestOnlyMs: cost(rows, 'refitMs') + cost(rows, 'testMs'),
    discoveryTokens: sum(discovery, r => r.tokens), refitTokens: sum(refits, r => r.tokens),
    replayTokens: sum(refits, r => r.tokens),
    validationTargets: sum([...discovery, ...refits, ...refits], r => r.curve.length * 288),
    testTargets: sum(rows, r => 2 * r.test.total),
    byTask: group(ids, id => descriptive(rows.filter(r => r.id === id))) }
})
const summary = {
  inputs: raw.key, device: raw.device, wallMs: raw.wallMs, reused: raw.reused,
  source: { count: history.length, failures: history.filter(r => !r.success).length, previous: raw.previous,
    tokens: sum(history, r => r.tokens), validationTargets: sum(history, r => r.curve.length * 288), totalMs: sourceMs },
  cases: raw.cases.length, setups: ids, seeds, methods: measured,
  differences: group(methods.slice(1), compare), omitFailuresChanges
}
const csv = [['setup', 'seed', 'method', 'rate', 'test_start', 'test_end', 'gain', 'correct', 'targets', 'unknown',
  'discovery_ms', 'refit_ms', 'test_ms', 'replay_ms', 'total_ms', 'replay_hash']]
for (const r of raw.cases) csv.push([r.id, r.seed, r.method, r.rate, r.test.before, r.test.after, r.test.gain, r.test.correct,
  r.test.total, r.test.unknown, r.cost.discoveryMs, r.cost.refitMs, r.cost.testMs, r.cost.replayMs, r.cost.totalMs, r.replayHash])
const files = [[out + '/cases.csv', csv.map(row => row.join(',')).join('\n') + '\n'],
  [runs + '/summary.json', JSON.stringify(summary, null, 2) + '\n']]
for (const [path, content] of files) {
  if (checking) assert.equal(digest(await readFile(path)), digest(content), path + ' differs from the raw data')
  else await writeFile(path, content)
}
console.table(methods.map(method => {
  const row = measured[method]
  return { method, gain: row.gain, loss: row.after, accuracy: row.accuracy, ms: row.costsMs.totalMs }
}))
console.log(JSON.stringify({ source: summary.source, differences: group(methods.slice(1), k => {
  const { mean, low, high, wins, ties, losses, byTask } = summary.differences[k]
  return { mean, low, high, wins, ties, losses, byTask }
}), omitFailuresChanges }))
