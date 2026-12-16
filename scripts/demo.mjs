import assert from 'node:assert/strict'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import os from 'node:os'
import { example } from '../docs/lab/example.js'
import { Experiment, comparison, lastState } from '../docs/engine/experiment.js'
import { save, recover, replay, metricsCSV } from '../docs/engine/archive.js'

const record = process.argv.includes('--record')
const out = record ? 'docs/runs/sky.json' : 'work/demo.fw.json'
await mkdir('work', { recursive: true })
const start = performance.now()
const experiment = new Experiment(example())
while (!experiment.done) await experiment.advance()
const done = performance.now()
const score = comparison(experiment.pair)
assert.ok(score.done && score.first > 0 && score.winner !== 'tie')
const fork = experiment.pair.A.rows[0].step
const text = await save(experiment)
await writeFile(out, text + '\n')
const written = performance.now()
const { exp, digest } = await recover(await readFile(out, 'utf8'))
assert.deepEqual(lastState(exp.pair.A), lastState(experiment.pair.A))
assert.deepEqual(lastState(exp.pair.B), lastState(experiment.pair.B))
const reloaded = performance.now()
const point = await exp.inspect(score.first, exp.pair.prompt)
assert.notEqual(point.A.before.top, point.B.before.top)
const checked = await replay(exp)
assert.equal(checked.mismatch, null)
const end = performance.now()
if (record) {
  await writeFile('results/demo.csv', metricsCSV(exp))
} else {
  const recorded = await recover(await readFile('docs/runs/sky.json', 'utf8'))
  assert.deepEqual(comparison(recorded.exp.pair), score)
  assert.equal(recorded.digest, digest, 'Recording differs from a fresh CPU run')
}
const report = { device: { model: os.cpus()[0]?.model, arch: os.arch(), os: os.platform(), release: os.release(),
    GiB: Math.round(os.totalmem() / 2**30), node: process.version },
  parameters: exp.engine.plan.weights.count, trainMs: done - start, serializationAndWriteMs: written - done,
  readAndRecoverMs: reloaded - written, inspectAndReplayMs: end - reloaded, totalMs: end - start,
  fork, firstStep: fork + score.first, tokens: [point.A, point.B].map(r => exp.engine.vocab[r.before.top]),
  score, checked, digest, bytes: Buffer.byteLength(text) + 1 }
console.log(JSON.stringify(report, null, 2))
if (record) await writeFile('results/demo.json', JSON.stringify(report, null, 2) + '\n')
assert.ok(report.trainMs < 300000, 'CPU demo exceeded five minutes')
