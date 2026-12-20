import test from 'node:test'
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {copying, flags} from '../docs/lab/lessons.js'
import {Laboratory, trainingExample} from '../docs/engine/branches.js'
import {save, recover, replay, metricsCSV, sha256} from '../docs/engine/archive.js'
import {comparison, fingerprint, lastState} from '../docs/engine/experiment.js'
import {prepareTeaching} from '../docs/engine/teaching.js'
import {weightTrace} from '../docs/engine/microscope.js'
import {decisionScan, keepDecision, windowSize} from '../docs/engine/decision.js'
import {effectiveRate} from '../docs/engine/data.js'
import {stories} from '../docs/runs/frames.js'

const recording = async key => (await recover(await readFile('docs/runs/'+key+'.json','utf8'),null,
  {pinned:stories[key].digest})).exp
const short = async recipe=>{
  const run=new Laboratory({...recipe,warmup:3,updates:5})
  while(!run.done)await run.advance()
  return run
}

test('only updates 136 and 137 individually reverse the endpoint of the recorded B history',async()=>{
  const e=await recording('copy')
  const original=await save(e)
  const progress=[]
  const scan=await decisionScan(e,{step:137,side:'B'},p=>progress.push(p))
  assert.equal(scan.updates,54)
  assert.deepEqual(progress.map(p=>p.updates),Array.from({length:54},(_,i)=>i+1))
  assert.ok(progress.every(p=>p.total===54))
  assert.deepEqual(scan.flips,[136,137])
  assert.equal(scan.vocab[scan.result.top],'H')
  assert.equal(scan.vocab[scan.rows.at(-2).end.top],'B')
  const run=e.pair
  const current=await e.seek('B',9)
  assert.deepEqual(scan.result.probs,e.engine.probe(current,run.prompt).probs)
  for(const row of scan.rows){
    let state=await e.seek('B',row.step-129)
    for(let i=row.step;i<=137;i++) state=(await e.engine.step(state,i===row.step ? .001 : .005)).state
    assert.equal(row.end.hash,fingerprint(state))
    assert.equal(row.trace.length,138-row.step)
    assert.deepEqual(row.end.probs,e.engine.probe(state,run.prompt).probs)
  }
  assert.deepEqual((await decisionScan(e,{step:137,side:'A'})).flips,[])
  assert.equal(await save(e),original)
  await keepDecision(e,{step:137,change:136,side:'B',expected:scan.rows.at(-2).end.hash})
  assert.equal(e.active,1)
  assert.deepEqual(lastState(e.pair.A),current)
  assert.deepEqual(e.pair.parent,{pair:0,side:'B',at:7})
  assert.equal(e.pair.B.rows.at(-1).hash,scan.rows.at(-2).end.hash)
  assert.equal(e.pairs[0],run)
  assert.equal(comparison(run).first,9)
})

test('one rate change restores the common schedule and survives CSV, gradients, resume and a nested fork',async()=>{
  const input=copying()
  input.spec.tuning={ramp:5,end:12,cosine:true,clip:0.6,decay:0.01}
  const e=await short(input)
  const scan=await decisionScan(e,{side:'A',step:8,prompt:'BECAHBE'})
  await keepDecision(e,{side:'A',step:8,change:5,prompt:scan.prompt,expected:scan.rows[1].end.hash})
  const {A,B}=e.pair
  assert.deepEqual(lastState(A),lastState(e.pairs[0].A))
  assert.deepEqual([A.rows[1].update.offsets,A.rows[2].update.offsets],[B.rows[1].update.offsets,B.rows[2].update.offsets])
  const csv=metricsCSV(e).split('\r\n').map(x=>x.split(','))
  for(let i=1;i<=4;i++){
    const peak=i===1?input.rateB:input.rateA
    const expected=effectiveRate(peak,i+4,input.spec.tuning)
    const row=csv.find(v=>v[0]==='2'&&v[2]==='B'&&v[3]===String(i+4))
    assert.equal(Number(row[4]),expected)
    assert.equal(row.at(-1),i===1?'rate':'')
    const wt=await weightTrace(e,'B',i)
    assert.equal(wt.rate,expected)
    assert.equal(wt.peak,peak)
    const teach=await prepareTeaching(e,'B',i,scan.prompt)
    assert.equal(teach.summary.matched,true)
    assert.equal(teach.summary.rate,expected)
  }
  await e.fork('B',2,{prompt:scan.prompt,updates:3,rateA:.006,rateB:.005})
  await e.advance()
  const raw=await save(e)
  assert.equal(JSON.parse(raw).format,'first-weights/4')
  const restored=(await recover(raw)).exp
  assert.equal(await save(restored),raw)
  while(!e.done)assert.deepEqual(await restored.advance(),await e.advance())
  assert.equal((await replay(restored)).mismatch,null)
  const file=JSON.parse(raw)
  file.format='first-weights/3'
  await assert.rejects(recover(JSON.stringify(file)),/version/)
  file.format='first-weights/4'
  file.body.pairs[1].treatment.rate=.02
  file.digest=await sha256(JSON.stringify(file.body))
  await assert.rejects(recover(JSON.stringify(file)),/mismatch|checkpoint/i)
})

test('substituting one batch on the original stream is reversible in both directions',async()=>{
  for(const side of ['A','B']){
    const e=await short(flags(true)),p=e.pair,other=side==='A'?'B':'A'
    const scan=await decisionScan(e,{step:8,side})
    assert.equal(scan.kind,'batch')
    assert.ok(scan.rows.some(r=>r.batch.changedTargets>0))
    await keepDecision(e,{step:8,change:4,side,expected:scan.rows[0].end.hash})
    assert.deepEqual(lastState(e.pair.A),lastState(p[side]))
    assert.deepEqual(await e.seek('B',1),await e.seek(other,1,0))
    for(let i=1;i<=5;i++){
      for(const arm of ['A','B']){
        const original=arm==='B'&&i===1?other:side
        for(let j=0;j<e.engine.spec.batch;j++)
          assert.deepEqual(trainingExample(e.engine,e.pair[arm],i,j),trainingExample(e.engine,p[original],i,j))
      }
    }
    const text=await save(e)
    const fresh=(await recover(text)).exp
    assert.equal(await save(fresh),text)
    assert.deepEqual(lastState(fresh.pair.B),lastState(e.pair.B))
    assert.equal((await replay(fresh)).mismatch,null)
  }
})

test('scans stop at a GPU boundary, reject invalid comparisons and never append a failed fork',async()=>{
  assert.equal(windowSize(4608,8,12),16)
  assert.equal(windowSize(167936,8,64),1)
  const e=await short(copying()),origin=await save(e)
  const options={step:8,change:5,side:'B'}
  await assert.rejects(decisionScan(e,{...options,step:3}),/after the fork/)
  await assert.rejects(decisionScan(e,{...options,side:'Z'}),/trained branch/)
  await assert.rejects(keepDecision(e,{...options,change:3}),/Changed step/)
  await assert.rejects(keepDecision(e,{...options,expected:'stale'}),/changed/)
  const stop=()=>{throw Error('Cancelled')}
  await assert.rejects(keepDecision(e,options,{progress:stop}),/Cancelled/)
  await assert.rejects(decisionScan(e,options,stop),/Cancelled/)
  await assert.rejects(keepDecision(e,options,{prepare:stop}),/Cancelled/)
  assert.equal(await save(e),origin)
  e.pair.B.rows[5].backend='webgpu'
  await assert.rejects(decisionScan(e,options),/CPU/)
  const equal=await short({...copying(),rateA:.005})
  await assert.rejects(decisionScan(equal,options),/two learning rates/)
})
