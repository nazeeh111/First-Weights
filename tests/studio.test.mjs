import { test } from 'node:test'
import assert from 'node:assert/strict'
import { effectiveRate, limits, shape } from '../docs/engine/data.js'
import { Laboratory } from '../docs/engine/branches.js'
import { Engine, optimize } from '../docs/engine/model.js'
import { lastState } from '../docs/engine/experiment.js'
import { metricsCSV, save, recover, replay, sha256 } from '../docs/engine/archive.js'
import { weightTrace } from '../docs/engine/microscope.js'
import { layout } from '../docs/engine/graph.js'
import { fits, readShape } from '../docs/lab/builder.js'
import { estimateBytes } from '../docs/lab/resources.js'
import { recipe } from '../docs/lab/lessons.js'
import { measureCurrent, measurementHistory } from '../docs/engine/meters.js'
import { coordinates, selection, learningMap } from '../docs/lab/learning-map.js'
import { verifyHashes } from '../research/provenance.mjs'

const tune={decay:.2,ramp:2,cosine:true,end:6,clip:.45}
const config=()=>({...recipe('sky'),spec:{width:8,context:6,batch:2,heads:2,layers:2,seed:34,tuning:{...tune}},
  warmup:2,updates:5})
const near = (a,b,t=1e-7) => assert.ok(Math.abs(a-b)<t, `${a} versus ${b}`)

test('v3 checks the optimizer and shape before allocating a training state',()=>{
  for (const tuning of [null,{},true,{...tune,ramp:-1},{...tune,clip:0},{...tune,end:1},
    {...tune,cosine:1},{...tune,decay:1.001},{...tune,clip:NaN}]) {
    assert.throws(()=>shape({...config().spec,tuning}))
  }
  for (const invalid of [{width:65},{width:63},{layers:5},{context:65}]) assert.throws(()=>shape({...config().spec,...invalid}))
  assert.equal(fits(512,0,Number.MAX_VALUE,false),null)
  const s={...config().spec,width:64,context:64,layers:4,heads:4}
  const max=layout(s,256).count
  assert.equal(max,167936)
  for(const gpu of [false,true]) {
    const fit=fits(max,128,512,gpu)
    assert.ok(fit && fit.updates>0)
    assert.ok(estimateBytes(max,fit.warmup,fit.updates,gpu)<limits.archive)
  }
  const fields={...s,...tune,schedule:'cosine',warmup:'2',updates:'4'}
  const fresh=readShape({get:k=>String(fields[k])})
  assert.deepEqual(fresh,s)
})

test('global clipping precedes Adam moments, decay stays decoupled and the schedule follows absolute step',()=>{
  const x={step:0,rng:42,w:Float32Array.of(.25,-.75),m:new Float32Array(2),v:new Float32Array(2)}
  const grad=Float32Array.of(3,4)
  const r=optimize(x,{loss:1,gradient:grad},{offsets:[3],rng:9},.04,[{start:0,size:2}],tune)
  near(r.update.clip,.45/5)
  for(let i=0;i<2;i++){
    const g=grad[i]*.09
    near(r.state.m[i],g*.1)
    near(r.state.v[i],g*g*.001)
    near(r.state.w[i],x.w[i]*(1-.02*.2)-.02*g/(Math.abs(g)+1e-8))
  }
  for (const [k,v] of [[1,.5],[2,1],[4,.55],[6,.1],[7,.1],[70,.1]]) near(effectiveRate(.04,k,tune),.04*v)
  assert.equal(effectiveRate(.005,217),.005)
  assert.deepEqual(Array.from(x.m),[0,0])
})

test('scheduled evidence edits, rate trace, resume and replay use the same optimizer after forking',async()=>{
  const c=config(), exp=new Laboratory(c)
  while (!exp.done) await exp.advance()
  const w=await weightTrace(exp,'B',2)
  near(w.rate,c.rateB*.55)
  near(w.change,-w.rate*(w.direction+tune.decay*w.before))
  const parent=lastState(exp.pair.B)
  await exp.fork('B',2,{...c,updates:3,rateB:c.rateA,treatment:{kind:'example',index:0,sequence:'the sky'}})
  await exp.advance()
  const snap=await save(exp)
  assert.equal(JSON.parse(snap).format,'first-weights/3')
  const {exp:restored}=await recover(snap)
  assert.deepEqual(restored.config.spec,c.spec)
  while(!exp.done){await exp.advance();await restored.advance()}
  assert.equal(await save(exp),await save(restored))
  assert.notDeepEqual(lastState(exp.pair.A).w,lastState(exp.pair.B).w)
  assert.deepEqual(parent,lastState(restored.pairs[0].B))
  assert.equal((await replay(restored)).mismatch,null)
  const rows=metricsCSV(restored).split('\r\n').map(l=>l.split(','))
  near(Number(rows.find(c=>c[0]==='2' && c[2]==='B' && c[3]==='7')[4]),c.rateA*.1)
  const modified=JSON.parse(snap)
  modified.body.config.spec.tuning.decay=.7
  modified.digest=await sha256(JSON.stringify(modified.body))
  await assert.rejects(recover(JSON.stringify(modified)),/mismatch|nconsistent/)
  modified.format='first-weights/2'
  await assert.rejects(recover(JSON.stringify(modified)),/optimizer/)
})

test('four real transformer layers and width 64 train through both branches, restore and replay',async()=>{
  const c={...config(),warmup:0,updates:1}
  c.spec={...c.spec,width:64,layers:4,context:6,batch:1,heads:4}
  const exp=new Laboratory(c)
  assert.ok(exp.engine.plan.weights.count>131000)
  const initial=lastState(exp.pair.B)
  await exp.advance()
  assert.notDeepEqual(initial.w,lastState(exp.pair.B).w)
  const restored=await recover(await save(exp))
  assert.deepEqual(lastState(restored.exp.pair.B),lastState(exp.pair.B))
  assert.deepEqual(await replay(restored.exp),{checked:5,mismatch:null})
})

test('every map cell agrees with an independent probe on a recovered checkpoint, including a shortened final interval',async()=>{
  const c={...config(),warmup:0,updates:9,tests:[{prompt:'the s',answer:'k'},{prompt:'the sk',answer:'y'}]}
  const exp=new Laboratory(c)
  measureCurrent(exp)
  while (!exp.done){ await exp.advance(); measureCurrent(exp) }
  const readings=measurementHistory(exp,true)
  assert.deepEqual(readings.B.points.map(r=>r.step),[0,8,9])
  for(const side of ['A','B']) for(const [n,row] of readings[side].points.entries()) {
    const model=await exp.seek(side,row.step)
    for(const [j,t] of c.tests.entries()){
      const result=selection(readings,side,j,row.step)
      const p=exp.engine.probe(model,t.prompt)
      assert.equal(result.top,p.top)
      assert.equal(result.probability,p.probs[exp.engine.vocab.indexOf(t.answer)])
      assert.deepEqual(coordinates(readings,side,(n+.5)/3,(j+.5)/2),{column:n,index:j,step:row.step,side})
    }
    assert.equal(row.main.correct,row.results.filter(([top,,target])=>top===target).length)
  }
  assert.equal(selection(readings,'B',0,7).step,0)
  assert.equal(coordinates(readings,'A',1,1).step,9)
  assert.match(learningMap({timeline:exp.timeline(),vocab:exp.engine.vocab,readings},9,{side:'A'},false),/3 samples/)
  assert.equal(new Engine(c.spec,c.texts).spec.tuning.clip,tune.clip)
})

test('source pins reject changes to either the measured or the current revision',()=>{
  assert.throws(()=>verifyHashes('docs/engine/model.js','invented','invented'))
  assert.throws(()=>verifyHashes('docs/study/tasks.js','wrong','recorded'))
})
