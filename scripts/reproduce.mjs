// Train the default match from a random initialization, then close the loop
// through the real archive format. Does not depend on a running browser.
import assert from 'node:assert/strict'
import os from 'node:os'
import { readFile, writeFile, mkdir } from 'node:fs/promises'
import { Laboratory } from '../docs/engine/branches.js'
import { save, recover, replay, metricsCSV } from '../docs/engine/archive.js'
import { lastState, comparison, fingerprint, sides } from '../docs/engine/experiment.js'
import { measureCurrent, measureState, measurementHistory } from '../docs/engine/meters.js'
import { copying } from '../docs/lab/lessons.js'
import { donorTest } from '../docs/lab/donor.js'
import { inspect } from '../docs/lab/instrument.js'
import { stories } from '../docs/runs/frames.js'
import { proofs } from '../docs/runs/proofs.js'
import { trajectoryDigest } from '../docs/engine/proof.js'

await mkdir('work',{recursive:true})
const now = () => performance.now()
const archive = 'work/copy.fw.json'
const device = { model:os.cpus()[0]?.model, arch:os.arch(), os:os.platform(), release:os.release(),
  GiB:Math.round(os.totalmem()/2**30), node:process.version }
const instrumented = process.argv.includes('--instrumented')
const cpuStart = process.cpuUsage()
const start = now()
const exp = new Laboratory(copying())
if (instrumented) measureCurrent(exp)
let testsMs = 0, interventionMs = 0, inspections = 0
while (!exp.done) {
  await exp.advance()
  if (!instrumented) continue
  const before = now()
  measureCurrent(exp)
  const middle = now()
  testsMs += middle - before
  const state = lastState(exp.pair?.B ?? exp.stem)
  if (!(state.step % 16)) {
    const proof = fingerprint(state)
    donorTest(exp.engine,state,1,0)
    exp.engine.generate(state,exp.config.prompt,4,0.8,17)
    assert.equal(fingerprint(state),proof)
    inspections++
  }
  interventionMs += now() - middle
}
const trained = now()
const cpuTime = process.cpuUsage(cpuStart)
const matched = comparison(exp.pair)
assert.equal(matched.first,9)
assert.equal(matched.winner,'B')
assert.equal(exp.pair.A.rows.length,513)
for (let i=1;i<=matched.n;i++) assert.deepEqual(exp.pair.A.rows[i].update.offsets,exp.pair.B.rows[i].update.offsets)
const text = await save(exp) + '\n'
assert.ok(text === await readFile('docs/runs/copy.json','utf8'), 'Inspection changed the archive or the CPU recording differs')
await writeFile(archive,text)
await writeFile('work/copy.csv',metricsCSV(exp))
const written = now()
const saved = await readFile(archive,'utf8')
const restored = await recover(saved,null,{onState:measureState})
const { exp: fresh, digest } = restored
const recovered = now()
assert.equal(digest,stories.copy.digest)
assert.equal(await trajectoryDigest(JSON.parse(saved).body), proofs.copy)
if (instrumented) assert.deepEqual(measurementHistory(fresh),measurementHistory(exp))
const marks = measurementHistory(fresh)
assert.deepEqual(marks.B.onset,{step:432, confirmed:464, previous:416})
assert.equal(marks.A.onset,null)
const ends = {}
for (const side of sides) {
  const original = lastState(exp.pair[side]), after = lastState(fresh.pair[side])
  assert.deepEqual(original,after)
  ends[side] = { hash:fingerprint(after), scores:marks[side].points.at(-1), edits:donorTest(fresh.engine,after,1,0) }
}
const log = []
for (const at of [matched.first-1,matched.first]) {
  const items = await inspect(fresh,{ at, prompt:exp.config.prompt, tab:'tokens' })
  const tops = sides.map(s => fresh.engine.vocab[items[s].before.top])
  assert.equal(tops[0] === tops[1], at < matched.first)
  log.push({ step:items.A.row.step, tops })
}
const inspected = now()
const check = await replay(fresh)
assert.deepEqual(check,{checked:1155,mismatch:null})
const replayed = now()
const fork = { ...exp.config, updates:2, rateA:exp.config.rateB }
await fresh.fork('B',matched.n,fork)
let reference = lastState(exp.pair.B)
for (let j=0;j<2;j++) {
  await fresh.advance()
  reference = (await exp.engine.step(reference,fork.rateA)).state
  for (const side of sides) assert.deepEqual(lastState(fresh.pair[side]),reference)
}
assert.equal(fingerprint(lastState(fresh.pairs[0].B)),ends.B.hash)
const finished = now()
const receipt = { device,instrumented,digest,bytes:Buffer.byteLength(text),matched,log,ends,check,
  forkStep:reference.step,continuation:fingerprint(reference),inspections,matchesReleaseBytes:true,
  trainingProcessMs:(cpuTime.user + cpuTime.system)/1000,
  timingsMs:{trainToEnd:trained-start, testsDuringTraining:testsMs, inspectionsDuringTraining:interventionMs,
    exports:written-trained, readAndRecover:recovered-written, verifyAndInspect:inspected-recovered,
    replay:replayed-inspected, resumeControl:finished-replayed, total:finished-start} }
const out = JSON.stringify(receipt,null,2) + '\n'
await writeFile('work/copy-verification.json',out)
if(process.argv.includes('--record')) await writeFile(instrumented ? 'results/copy-instrumented.json' : 'results/copy-verification.json',out)
console.log(out)
