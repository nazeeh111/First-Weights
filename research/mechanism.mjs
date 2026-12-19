import { readFile, writeFile, mkdir, rename } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import os from 'node:os'
import { copying, copyBanks, flags } from '../docs/lab/lessons.js'
import { Laboratory } from '../docs/engine/branches.js'
import { measureCurrent, measurementHistory } from '../docs/engine/meters.js'
import { comparison, lastState, fingerprint, sides } from '../docs/engine/experiment.js'
import { intervene } from '../docs/engine/microscope.js'
import { mean } from '../docs/study/controller.js'

const seeds = [5, 17, 29, 43, 59, 83, 101, 127]
const bank = copyBanks()
const hash = data => createHash('sha256').update(data).digest('hex')
const files = ['research/mechanism-plan.md', 'research/mechanism.mjs', 'docs/lab/lessons.js',
  ...['branches','meters','microscope','capability','model','data','experiment','cpu','graph'].map(n => 'docs/engine/' + n + '.js')]
const sources = Object.fromEntries(await Promise.all(files.map(async p => [p, hash(await readFile(p))])))
const device = { cpu: os.cpus()[0]?.model, node: process.version, os: os.platform(), release: os.release(),
  arch: os.arch(), GiB: Math.round(os.totalmem() / 2**30) }
const key = hash(JSON.stringify({ sources, device }))
const dir = 'work/mechanism/' + key
const out = process.argv.includes('--record') ? 'results' : 'work/mechanism'
await mkdir(dir, { recursive: true })
await mkdir(out, { recursive: true })

function calibrate(e, state) {
  const byHead = [[], []]
  for (const row of bank.calibration) {
    const p = e.probe(state, row.prompt)
    for (let h = 0; h < 2; h++) byHead[h].push(p.attention[1][h][row.source])
  }
  const attention = byHead.map(mean)
  return { byHead, attention, selected: Number(attention[1] > attention[0]) }
}

function test(e, state) {
  const stamp = fingerprint(state)
  const calibration = calibrate(e, state)
  const rows = bank.test.map(({ prompt, alternate, answer, foil, source }) => {
    const a = e.vocab.indexOf(answer), b = e.vocab.indexOf(foil)
    const brief = p => ({
      top: e.vocab[p.top], p: p.probs[a], q: p.probs[b], margin: p.logits[a] - p.logits[b]
    })
    const original = e.probe(state, prompt)
    const donor = e.probe(state, alternate)
    const heads = [0, 1].map(head => {
      const patch = text => intervene(e, state, prompt, { kind: 'activation', stage: 'head', layer: 1, head, donor: text })
      assert.deepEqual(patch(prompt).probs, original.probs)
      const muted = e.probe(state, prompt, { layer: 1, head })
      return { attention: original.attention[1][head][source], muted: brief(muted), patch: brief(patch(alternate)) }
    })
    return { original: brief(original), donor: brief(donor), heads }
  })
  assert.equal(fingerprint(state), stamp)
  return { step: state.step, state: stamp, calibration, rows }
}

async function run(config, copy) {
  const start = performance.now()
  const exp = new Laboratory(config)
  let fork, analysisMs = 0
  measureCurrent(exp)
  while (!exp.done) {
    await exp.advance()
    const before = performance.now()
    measureCurrent(exp)
    if (copy && exp.pair?.A.rows.length === 1) fork = test(exp.engine, lastState(exp.stem))
    analysisMs += performance.now() - before
  }
  const endpoints = {}
  for (const side of sides) {
    const t = performance.now()
    const state = lastState(exp.pair[side])
    endpoints[side] = copy ? test(exp.engine, state) : { state: fingerprint(state) }
    analysisMs += performance.now() - t
  }
  const { A, B } = measurementHistory(exp)
  assert.equal(exp.pair.A.rows.length, exp.pair.B.rows.length)
  for (let j = 1; j < exp.pair.A.rows.length; j++) {
    assert.deepEqual(exp.pair.A.rows[j].update.offsets, exp.pair.B.rows[j].update.offsets)
  }
  return { fork, endpoints, A, B, result: comparison(exp.pair), totalMs: performance.now() - start, analysisMs }
}

const cases = []
for (const seed of seeds) {
  const path = dir + '/' + seed + '.json'
  let item
  if (!process.argv.includes('--fresh')) {
    try {
      const file = JSON.parse(await readFile(path, 'utf8'))
      assert.equal(hash(JSON.stringify(file.item)), file.digest)
      item = file.item
    } catch (error) { if (error.code !== 'ENOENT') throw error }
  }
  if (!item) {
    item = { seed, copy: await run(copying(seed), true), flags: await run(flags(false, seed), false),
      conflict: await run(flags(true, seed), false) }
    await writeFile(path + '.tmp', JSON.stringify({ digest: hash(JSON.stringify(item)), item }))
    await rename(path + '.tmp', path)
  }
  cases.push(item)
  console.log('Completed seed', seed, cases.length, '/', seeds.length)
}
await writeFile(out + '/mechanism.json', JSON.stringify({ key, device, sources, bank, seeds, cases }) + '\n')
