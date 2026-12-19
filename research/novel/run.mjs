import { readFile, writeFile, mkdir, rename } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import os from 'node:os'
import { trial } from '../../docs/study/trial.js'
import { budget, trialSeed } from '../../docs/study/tasks.js'
import { describe, recommend } from '../../docs/study/controller.js'
import { holdout } from '../../docs/engine/data.js'
import { graph } from '../../docs/engine/graph.js'
import { workspace } from '../../docs/engine/cpu.js'
import { argmax } from '../../docs/engine/model.js'
import { setup, setups, seeds, verifySplits } from './splits.mjs'
import { policies, choose } from './plan.mjs'

const now = () => performance.now()
const hash = x => createHash('sha256').update(x).digest('hex')
const started = now()
const paths = ['research/novel/protocol.md', 'research/novel/splits.mjs', 'research/novel/run.mjs',
  'research/novel/plan.mjs', 'docs/runs/history.json', ...['controller','tasks','trial'].map(x => 'docs/study/' + x + '.js'),
  ...['cpu','graph','data','experiment','gpu','model'].map(x => 'docs/engine/' + x + '.js')]
const sources = Object.fromEntries(await Promise.all(paths.map(async path => [path, hash(await readFile(path))])))
const device = { node: process.version, cpu: os.cpus()[0]?.model, platform: os.platform(), arch: os.arch(),
  GiB: Math.round(os.totalmem() / 2**30), release: os.release() }
const key = hash(JSON.stringify({ device, sources }))
const history = JSON.parse(await readFile('docs/runs/history.json', 'utf8'))
const dir = 'work/novel-cache/' + key
const out = process.argv.includes('--record') ? 'results/novel' : 'work/novel'
await mkdir(dir, { recursive: true })
await mkdir(out, { recursive: true })

function score(engine, test, state) {
  const ids = engine.data.encode(test)
  assert.equal(ids.filter(id => !id).length, 0)
  const { x, y } = holdout(ids, budget.context, 24)
  const plan = graph(engine.spec, engine.vocab.length, 24)
  const execute = workspace(plan)
  const measure = s => {
    const { loss, a, logits } = execute(s.w, x, y)
    let full = 0, correct = 0, fullCorrect = 0
    for (const [i, target] of y.entries()) {
      const v = engine.vocab.length
      const hit = Number(argmax(logits.subarray(i * v, (i + 1) * v)) === target)
      correct += hit
      if ((i + 1) % budget.context === 0) {
        full += a[plan.losses + i]
        fullCorrect += hit
      }
    }
    return { loss, full: full / 24, correct, fullCorrect }
  }
  const before = measure(engine.start()), after = measure(state)
  return { before, after, gain: before.loss - after.loss, fullGain: before.full - after.full,
    targets: y.length, fullTargets: 24 }
}

async function run(id, seed, policy) {
  const start = now()
  const { texts, spec, test } = setup(id)
  const features = describe(texts.train, spec)
  const local = []
  let decisions = 0
  for (let i = 0; i < budget.trials; i++) {
    const t = now()
    const rate = choose(policy, features, seed, local, history)
    decisions += now() - t
    local.push(await trial({ texts, spec, rate, seed: trialSeed(seed, i), steps: budget.steps }))
  }
  const choice = now()
  const rate = recommend(local)
  decisions += now() - choice
  const fit = now()
  const options = { texts, spec, rate, seed: trialSeed(seed, budget.trials), steps: budget.steps }
  const { record: refit, engine, state } = await trial({ ...options, keep: true })
  const evaluate = now()
  const measurement = score(engine, test(), state)
  const repeat = now()
  const replay = await trial(options)
  const end = now()
  assert.equal(replay.final, refit.final)
  assert.deepEqual(replay.curve, refit.curve)
  return { id, seed, policy, local, rate, refit, test: measurement, replay: replay.final,
    ms: { decisions, discovery: fit - start, refit: evaluate - fit, test: repeat - evaluate,
      replay: end - repeat, total: end - start } }
}

let reused = 0
async function cached(id, seed, policy) {
  const path = dir + '/' + [id, seed, policy].join('-') + '.json'
  if (!process.argv.includes('--fresh')) {
    try {
      const file = JSON.parse(await readFile(path, 'utf8'))
      assert.equal(file.hash, hash(JSON.stringify(file.row)))
      reused++
      return file.row
    } catch (e) { if (e.code !== 'ENOENT') throw e }
  }
  const row = await run(id, seed, policy)
  await writeFile(path + '.tmp', JSON.stringify({ row, hash: hash(JSON.stringify(row)) }))
  await rename(path + '.tmp', path)
  return row
}

const rows = []
const splits = {}
for (const [i, id] of setups.entries()) {
  const { spec, texts, test } = setup(id)
  const counts = verifySplits(id)
  splits[id] = { spec, counts, train: hash(texts.train), validation: hash(texts.validation), test: hash(test()) }
  for (const [j, seed] of seeds.entries()) {
    const matches = new Map()
    for (let k = 0; k < policies.length; k++) {
      const policy = policies[(i + j + k) % policies.length]
      const row = await cached(id, seed, policy)
      for (const [slot, t] of [...row.local, row.refit].entries()) {
        const same = [t.seed, t.initial, t.rng, t.tokens, t.before]
        if (k) assert.deepEqual(same, matches.get(slot))
        else matches.set(slot, same)
      }
      rows.push(row)
    }
    console.log(id, seed, rows.length, '/', setups.length * seeds.length * policies.length)
  }
}
const report = { sources, key, device, splits, seeds, policies, budget, reused, rows, wallMs: now() - started }
await writeFile(out + '/trials.json', JSON.stringify(report) + '\n')
console.log('Finished', report.wallMs, 'ms. Pending analysis.')
