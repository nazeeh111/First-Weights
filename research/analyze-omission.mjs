// Rebuild the summary from every omission and compare a fresh run if asked.
import { checkProjection } from './verify-numbers.mjs'
import assert from 'node:assert/strict'
import { checkedObservations } from './provenance.mjs'
import { readFile,writeFile } from 'node:fs/promises'
import { sampleBatch,stream } from '../docs/engine/data.js'
import { Engine } from '../docs/engine/model.js'
import { copying } from '../docs/lab/lessons.js'

const local=process.argv.includes('--local')
const record=process.argv.includes('--record')
const data=async path=>JSON.parse(await readFile(path,'utf8'))
const raw=await data(local?'work/omission/trials.json':'results/omission.json')
assert.equal(raw.protocol,'810e96cf54a6bc89e03a5db96e85ea4fdda66047')
const inputs=['research/omission-plan.md','research/omission.mjs','docs/lab/lessons.js',
  ...['experiment','model','graph','cpu','data','branches','microscope','teaching'].map(n=>'docs/engine/'+n+'.js')]
await checkedObservations('omission', inputs, raw, !local)
assert.deepEqual(raw.trials.map(x=>x.seed),Array.from({length:16},(_,i)=>70001+i))
const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length
const positive=x=>assert.ok(Number.isFinite(x) && x>=0)
const near=(x,y)=>assert.ok(Math.abs(x-y)<1e-10, `${x} differs from ${y}`)
const hash=x=>assert.match(x,/^[a-f0-9]{8}$/)
const score=q=>{
  assert.ok(Number.isInteger(q.top) && q.top>=0 && q.top<10)
  assert.ok(q.p>=0 && q.p<=q.win && q.win<=1)
  positive(q.loss)
  near(q.p,Math.exp(-q.loss))
}
function row(seed,s,step) {
  assert.equal(s.step,step)
  hash(s.originalHash)
  assert.equal(s.originalHash,s.controlHash)
  for(const result of [s.prior,s.actual]) score(result)
  for(const x of [s.selectionMs,s.sweepMs,s.controlGap]) positive(x)
  const cfg=copying(seed),engine=new Engine(cfg.spec,cfg.texts)
  let rng=engine.start().rng,batch
  for(let t=1;t<=s.step;t++) {
    batch=sampleBatch(cfg.spec,engine.data.training,rng)
    rng=batch.rng
  }
  assert.deepEqual(batch.offsets,s.offsets)
  assert.deepEqual([...batch.x],s.inputs)
  const {rows}=s
  assert.equal(rows.length,batch.y.length)
  for(const [i,r] of rows.entries()) {
    assert.equal(r.slot,i)
    assert.equal(r.target,batch.y[i])
    assert.ok(Number.isFinite(r.alignment))
    near(r.p,Math.exp(-r.loss))
    score(r.omitted)
    hash(r.omitted.hash)
  }
  for(const [key,metric] of [['aligned','alignment'],['surprise','loss']]){
    const values=rows.map(r=>Math.abs(r[metric]))
    assert.equal(values.indexOf(Math.max(...values)),s[key])
  }
  // log p = -cross entropy. Score the controlled displacement on the probe,
  // independently from the ranking proxies computed before training.
  const effects=rows.map(r=>s.actual.loss-r.omitted.loss)
  const magnitude=effects.map(Math.abs)
  const aligned=magnitude[s.aligned],surprise=magnitude[s.surprise]
  const best=Math.max(...magnitude)
  return {seed,step,hash:s.controlHash,control:s.actual.top,margin:s.controlGap,flips:rows.filter(r=>r.omitted.top!==s.actual.top).length,
    aligned,surprise,uniform:mean(magnitude),best,contrast:aligned-surprise,
    alignedSlot:s.aligned,surpriseSlot:s.surprise,bestSlot:magnitude.indexOf(best)}
}
function aggregate(points) {
  const rng=stream(40271)
  const paired=points.map(r=>r.contrast)
  const boot=Array.from({length:10000},()=>mean(paired.map(()=>paired[Math.floor(rng.next()*paired.length)]))).sort((a,b)=>a-b)
  const avg=Object.fromEntries(['aligned','surprise','uniform','best','contrast'].map(k=>[k,mean(points.map(r=>r[k]))]))
  return {...avg,low:boot[250],high:boot[9750],wins:paired.filter(x=>x>0).length,ties:paired.filter(x=>x===0).length,
    seeds:points.length,seedsWithFlip:points.filter(p=>p.flips>0).length,
    flips:points.reduce((n,r)=>n+r.flips,0),omissions:points.length*96,points}
}
const fixed=[],split=[]
let trainMs=0,selectionMs=0,sweepMs=0
for(const p of raw.trials) {
  positive(p.trainMs)
  trainMs+=p.trainMs
  fixed.push(row(p.seed,p.fixed,160))
  if(p.firstAt===null) assert.equal(p.split,null)
  else {
    assert.ok(p.firstAt>=129 && p.firstAt<=160)
    if (p.firstAt===160) assert.deepEqual(p.split,p.fixed)
    split.push(row(p.seed,p.split,p.firstAt))
  }
  for(const s of [p.fixed,...p.split && p.firstAt!==160?[p.split]:[]]){
    selectionMs+=s.selectionMs
    sweepMs+=s.sweepMs
  }
}
const report={fixed:aggregate(fixed),split:aggregate(split),trainMs,selectionMs,sweepMs}
const csv=[['selection',...Object.keys(fixed[0])],...fixed.map(r=>['fixed',...Object.values(r)]),
  ...split.map(r=>['split',...Object.values(r)])].map(c=>c.join(',')).join('\n')+'\n'
if(record){
  assert.ok(!local,'Collect the full raw file first')
  await writeFile('docs/runs/omission.json',JSON.stringify(report)+'\n')
  await writeFile('results/omission.csv',csv)
} else if(!local){
  await checkProjection('omission',report,csv)
}
const brief=({points,...r})=>r
console.log('Step 160',brief(report.fixed),'First split',brief(report.split))
if (process.argv.includes('--compare')){
  const previous=await data('results/omission.json'), fresh=await data('work/omission/trials.json')
  let numeric=0,discrete=0,worst=0
  function compare(a,b) {
    if (a!==null && typeof a==='object') {
      assert.deepEqual(Object.keys(a).sort(),Object.keys(b).sort())
      for(const name of Object.keys(a)) {
        if(!['selectionMs','trainMs','sweepMs','device'].includes(name)) compare(a[name],b[name])
      }
    } else if(typeof a==='number' && !Number.isInteger(a)) {
      near(a,b)
      numeric++
      worst=Math.max(worst,Math.abs(a-b))
    } else {
      assert.equal(a,b)
      discrete++
    }
  }
  compare(await checkedObservations('omission', inputs, previous, true),
    await checkedObservations('omission', inputs, fresh, false))
  console.log('::notice::Omission comparison '+JSON.stringify({numeric,discrete,worst}))
}
