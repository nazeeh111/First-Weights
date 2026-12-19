// Run the prespecified comparison. Keep browser code on the computation path.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile, rename } from 'node:fs/promises'
import { Laboratory } from '../docs/engine/branches.js'
import { comparison, fingerprint, lastState } from '../docs/engine/experiment.js'
import { prepareTeaching } from '../docs/engine/teaching.js'
import { copying } from '../docs/lab/lessons.js'

const out = 'work/omission'
const pins = ['research/omission-plan.md','research/omission.mjs','docs/lab/lessons.js',
  ...['experiment','model','graph','cpu','data','branches','microscope','teaching'].map(s=>'docs/engine/'+s+'.js')]
const sources = {}
for (const file of pins) sources[file] = createHash('sha256').update(await readFile(file)).digest('hex')
const revision = JSON.stringify(sources)
const fresh = process.argv.includes('--fresh')

async function sweep(run,step) {
  const { engine,config,pair } = run
  const at = step - config.warmup
  const focus = engine.vocab.indexOf('A')
  const start = performance.now()
  const session = await prepareTeaching(run,'B',at,config.prompt,focus)
  const { summary:s } = session
  assert.ok(s.matched && s.canOmit && s.canFork && s.canScan)
  assert.equal(s.count,96)
  assert.equal(s.originalHash,pair.B.rows[at].hash)
  const probe = engine.probe(await run.seek('B',at),config.prompt)
  const ordered = [...probe.probs].sort((a,b)=>b-a)
  const controlGap = ordered[0]-ordered[1]
  const selectionMs = performance.now()-start
  const rows = s.table.map((row,slot)=>({slot,...row,omitted:session.measure(slot)}))
  const sweepMs = performance.now()-start-selectionMs
  // Independently execute the chosen forks through the public branch API.
  for (const slot of new Set([s.surprise,s.aligned])) {
    const {context} = engine.spec
    const treatment = {kind:'omit',index:Math.floor(slot/context),position:slot%context}
    run.active = 0
    await run.fork('B',at-1,{prompt:config.prompt,rateA:s.peak,rateB:s.peak,updates:1,treatment})
    await run.advance()
    const a = lastState(run.pair.A), b = lastState(run.pair.B)
    assert.deepEqual(a,await run.seek('B',at,0))
    assert.equal(a.rng,b.rng)
    assert.equal(fingerprint(b),rows[slot].omitted.hash)
    assert.equal(engine.probe(b,config.prompt).probs[focus],rows[slot].omitted.p)
    run.active = 0
  }
  return { step,prior:s.prior,actual:s.actual,originalHash:s.originalHash,controlHash:s.controlHash,
    controlGap,offsets:s.offsets,inputs:s.inputs,surprise:s.surprise,aligned:s.aligned,rows,
    selectionMs,sweepMs }
}

async function trial(seed) {
  const start = performance.now()
  const model = new Laboratory(copying(seed))
  while (model.pair?.B.rows.at(-1).step!==160) await model.advance()
  const trainMs=performance.now()-start
  const first = comparison(model.pair).first
  const firstAt = first==null?null:first+128
  const parent = structuredClone(model.pair)
  const fixed = await sweep(model,160)
  const split = firstAt==null?null:firstAt===160?fixed:await sweep(model,firstAt)
  assert.deepEqual(model.pair,parent)
  return {seed,trainMs,firstAt,fixed,split}
}

await mkdir(out,{recursive:true})
const trials = []
for(let seed=70001;seed<=70016;seed++) {
  const dest = out+'/'+seed+'.json'
  let prior
  if (!fresh) {
    try { prior = JSON.parse(await readFile(dest,'utf8')) }
    catch(err) { if(err.code!=='ENOENT') throw err }
  }
  const record = prior?.revision === revision ? prior.record : await trial(seed)
  assert.equal(record.seed,seed)
  await writeFile(dest+'.tmp',JSON.stringify({revision,record}))
  await rename(dest+'.tmp',dest)
  trials.push(record)
  console.log(seed,record.firstAt,'training',Math.round(record.trainMs),'ms')
}
const run = {protocol:'810e96cf54a6bc89e03a5db96e85ea4fdda66047',sources,
  device:{arch:process.arch,platform:process.platform,node:process.version},trials}
const raw = JSON.stringify(run)+'\n'
await writeFile(out+'/trials.json',raw)
if (process.argv.includes('--record')) await writeFile('results/omission.json',raw)
