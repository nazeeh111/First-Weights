// CPU cost and non-interference test. Alternate order for three seeds.
import { writeFile, mkdir } from 'node:fs/promises'
import assert from 'node:assert/strict'
import { cpus, platform, arch, release, totalmem } from 'node:os'
import { example } from '../docs/lab/example.js'
import { Engine } from '../docs/engine/model.js'
import { Experiment, fingerprint, lastState, comparison } from '../docs/engine/experiment.js'
import { exchangeRate } from '../docs/engine/intervene.js'
import { save, recover, replay } from '../docs/engine/archive.js'

const out = process.argv.includes('--record') ? 'results' : 'work'
await mkdir(out, { recursive: true })
const now = () => performance.now()
const run = async (config, detailed) => {
  const engine = new Engine(config.spec, config.texts)
  let a = engine.start(), b = null
  const trace = []
  const t = now()
  let observationMs = 0
  for (let i = 1; i <= config.warmup + config.updates; i++) {
    if (i <= config.warmup) {
      a = (await engine.step(a, config.initialRate)).state
      b = structuredClone(a)
    } else {
      a = (await engine.step(a, config.rateA)).state
      b = (await engine.step(b, config.rateB)).state
    }
    if (detailed) {
      const begin = now()
      for (const state of i > config.warmup ? [a, b] : [a]) {
        engine.validation(state)
        engine.probe(state, config.prompt)
        engine.probe(state, config.prompt, { layer: 0, head: 0 })
        if (i % 12 === 0) engine.generate(state, config.prompt, 8)
      }
      observationMs += now() - begin
    }
    trace.push([fingerprint(a), fingerprint(b)])
  }
  return { ms: now() - t, observationMs, a, b, trace }
}
const observations = []
const seeds = [42, 71, 109]
for (const [idx, seed] of seeds.entries()) {
  const c = example()
  c.spec.seed = seed
  const first = await run(c, idx % 2 === 1)
  const second = await run(c, idx % 2 !== 1)
  assert.deepEqual(first.trace, second.trace)
  assert.deepEqual(first.a, second.a)
  assert.deepEqual(first.b, second.b)
  const [plain, inspected] = idx % 2 ? [second, first] : [first, second]
  observations.push({ seed, plainFirst: idx % 2 === 0, plainMs: plain.ms, inspectedMs: inspected.ms,
    observationMs: inspected.observationMs, endStatesEqual: true, pairedFingerprints: first.trace })
  console.log('checked', seed)
}

const config = example()
const exp = new Experiment(config)
const trainStart = now()
while (!exp.done) await exp.advance()
const trained = now()
const archive = await save(exp)
const saved = now()
const restored = await recover(archive)
const loaded = now()
const verify = await replay(restored.exp)
const replayed = now()
assert.equal(verify.mismatch, null)
const pos = comparison(exp.pair).first
const effects = {}
for (const side of ['A', 'B']) {
  const state = await exp.seek(side, pos)
  const probe = model => exp.engine.probe(model, config.prompt)
  const original = probe(state)
  const target = exp.engine.vocab.indexOf('b')
  const summarize = p => ({ top: exp.engine.vocab[p.top], confidence: p.probs[p.top],
    originalTokenProbability: p.probs[original.top], probabilityOfB: p.probs[target] })
  const effect = p => ({ ...summarize(p), probabilityPointChange: 100 * (p.probs[original.top] - original.probs[original.top]) })
  const weight = exp.pair[side].rows[pos].update.largest
  const undo = structuredClone(state)
  undo.w[weight.index] = weight.before
  effects[side] = { step: state.step, original: summarize(original), last: summarize(probe(lastState(exp.pair[side]))),
    muteHead1: effect(exp.engine.probe(state, config.prompt, { layer: 0, head: 0 })),
    muteHead2: effect(exp.engine.probe(state, config.prompt, { layer: 0, head: 1 })),
    undoLargest: effect(probe(undo)), weight, exchangeRate: effect(await exchangeRate(exp, side, pos, config.prompt)) }
  assert.deepEqual(await exp.seek(side, pos), state)
}
const report = { device: { cpu: cpus()[0]?.model, arch: arch(), os: platform(), release: release(), GiB: Math.round(totalmem() / 2**30),
  node: process.version }, observations, effects, trainMs: trained - trainStart, serializeMs: saved - trained,
  recoverMs: loaded - saved, replayMs: replayed - loaded, verify, digest: restored.digest }
await writeFile(out + '/inspection.json', JSON.stringify(report, null, 2) + '\n')
console.log(effects)
