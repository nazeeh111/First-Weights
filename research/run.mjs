import { mkdir, readFile, writeFile, rename } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import os from 'node:os'
import assert from 'node:assert/strict'
import { historyTasks, developmentTasks, seeds, sourceSeeds, budget, task, trialSeed } from '../docs/study/tasks.js'
import { rates, methods, describe, propose, recommend, previousBest } from '../docs/study/controller.js'
import { trial } from '../docs/study/trial.js'
import { fingerprint } from '../docs/engine/experiment.js'

const publish = process.argv.includes('--record')
const out = publish ? 'results' : 'work/study'
const digest = s => createHash('sha256').update(s).digest('hex')
const sourceFiles = ['research/protocol.md', 'research/run.mjs',
  ...['controller', 'tasks', 'trial'].map(n => 'docs/study/' + n + '.js'),
  ...['model', 'experiment', 'graph', 'data', 'cpu', 'gpu'].map(n => 'docs/engine/' + n + '.js')]
const sources = Object.fromEntries(await Promise.all(sourceFiles.map(async f => [f, digest(await readFile(f))])))
const key = digest(JSON.stringify({ sources, node: process.version, arch: os.arch() }))
const dir = 'work/checkpoints/' + key
await mkdir(dir, { recursive: true })
await mkdir(out, { recursive: true })
const start = performance.now()
let reused = 0
async function checkpoint(name, work) {
  const path = dir + '/' + name + '.json'
  if (!process.argv.includes('--fresh')) {
    try {
      const { hash, data } = JSON.parse(await readFile(path, 'utf8'))
      assert.equal(hash, digest(JSON.stringify(data)))
      reused++
      return data
    } catch (error) { if (error.code !== 'ENOENT') throw error }
  }
  const data = await work()
  await writeFile(path + '.tmp', JSON.stringify({ hash: digest(JSON.stringify(data)), data }))
  await rename(path + '.tmp', path)
  return data
}

const history = []
for (const def of historyTasks) {
  const { id, texts, spec } = task(def)
  const features = describe(texts.train, spec)
  for (const seed of sourceSeeds) {
    for (const rate of rates) {
      const record = await checkpoint(id + '-' + seed + '-' + rate, () =>
        trial({ spec, texts, rate, seed, steps: budget.steps }))
      history.push({ id, features, ...record })
    }
  }
  console.log('history', id, history.length, 'trials')
}
const sourceText = JSON.stringify(history) + '\n'
await writeFile(publish ? 'docs/runs/history.json' : out + '/history.json', sourceText)
console.log('incumbent', previousBest(history), 'failures', history.filter(r => !r.success).length)

async function evaluate(def, seed, method) {
  const blockStart = performance.now()
  const { id, texts, spec, test } = task(def)
  const features = describe(texts.train, spec)
  const local = []
  let decisionMs = 0
  for (let slot = 0; slot < budget.trials; slot++) {
    const t = performance.now()
    const choice = propose(method, features, seed, local, history)
    decisionMs += performance.now() - t
    const record = await trial({ spec, texts, seed: trialSeed(seed, slot), rate: choice.rate, steps: budget.steps })
    local.push({ ...record, ranks: choice.ranks ?? null })
  }
  const beforeChoice = performance.now()
  const rate = recommend(local)
  decisionMs += performance.now() - beforeChoice
  const discoveryMs = performance.now() - blockStart
  const finalOptions = { spec, texts, rate, steps: budget.steps, seed: trialSeed(seed, budget.trials) }
  const { record, engine, state } = await trial({ ...finalOptions, keep: true })
  const refitEnd = performance.now()
  // The test stream is constructed only after the recipe and refit have been fixed.
  const labels = engine.data.encode(test())
  const score = engine.evaluator(labels, 24)
  const baseline = score(engine.start())
  const trained = score(state)
  const testEnd = performance.now()
  const result = { before: baseline.loss, after: trained.loss, gain: baseline.loss - trained.loss,
    correct: trained.correct, total: trained.total, unknown: labels.filter(x => !x).length }
  const second = await trial(finalOptions)
  const replayEnd = performance.now()
  assert.equal(fingerprint(state), second.final)
  assert.equal(record.after, second.after)
  return { id, seed, method, features, local, rate, refit: record, test: result, replayHash: second.final,
    cost: { decisionMs, discoveryMs, refitMs: refitEnd - blockStart - discoveryMs,
      testMs: testEnd - refitEnd, replayMs: replayEnd - testEnd, totalMs: replayEnd - blockStart } }
}

const cases = []
for (const [i, def] of developmentTasks.entries()) {
  for (const [j, seed] of seeds.entries()) {
    const block = []
    for (let k = 0; k < methods.length; k++) {
      const method = methods[(i + j + k) % methods.length]
      const row = await checkpoint(def[0] + '-' + seed + '-' + method, () => evaluate(def, seed, method))
      block.push(row)
    }
    for (const c of block) {
      for (const [j, t] of [...c.local, c.refit].entries()) {
        const ref = [...block[0].local, block[0].refit][j]
        assert.deepEqual([t.seed, t.initial, t.rng, t.tokens], [ref.seed, ref.initial, ref.rng, ref.tokens])
      }
    }
    cases.push(...block)
    console.log(def[0], seed, cases.length, '/', developmentTasks.length * seeds.length * methods.length)
  }
}
const data = {
  key, sources, historySha256: digest(sourceText), device: { cpu: os.cpus()[0]?.model, arch: os.arch(),
    os: os.platform(), release: os.release(), GiB: Math.round(os.totalmem() / 2 ** 30), node: process.version },
  budget, seeds, sourceSeeds, rates, previous: previousBest(history),
  wallMs: performance.now() - start, reused, cases
}
await writeFile(out + '/trials.json', JSON.stringify(data) + '\n')
console.log('wrote', out, data.wallMs, 'ms, reused', reused)
