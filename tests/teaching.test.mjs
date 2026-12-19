import test from 'node:test'
import assert from 'node:assert/strict'
import { route } from '../docs/lab/guided.js'
import { batchFor, labelsFor, Laboratory } from '../docs/engine/branches.js'
import { fingerprint, lastState } from '../docs/engine/experiment.js'
import { metricsCSV, recover, replay, save, sha256 } from '../docs/engine/archive.js'
import { prepareTeaching } from '../docs/engine/teaching.js'
import { ignoredLabel } from '../docs/engine/data.js'
import { transition, weightTrace } from '../docs/engine/microscope.js'
import { currentFrame, previousStates } from '../docs/lab/instrument.js'
import { dataEdits } from '../docs/lab/lineage.js'
import { example } from '../docs/lab/example.js'

const setup = (tuned=true)=>({...example(),warmup:0,updates:5,prompt:'sky',
  spec:{width:8,heads:2,layers:2,context:4,batch:3,seed:14,
    ...(tuned?{tuning:{ramp:3,clip:.3,decay:.2,cosine:true,end:5}}:{})}})
const near=(x,y,tolerance=2e-7)=>assert.ok(Math.abs(x-y)<tolerance, x+' vs '+y)
const control={kind:'omit',index:1,position:1}

test('answer links accept only positions on actual public updates',()=>{
  const point=route('#sky/76/B/1/1/answer/6')
  assert.equal(point.slot,5)
  assert.equal(point.step,76)
  for(const invalid of ['#copy/137/B/2/1/answer/97','#flags/112/B/1/1/answer/1','#sky/0/A/1/1/answer/4',
    '#sky/54/A/1/1/answer/0','#sky/76/B/1/1/answer/1?test']) assert.equal(route(invalid,null),null)
})

test('the browser display traces one factor of the true batch gradient through a real AdamW step',async()=>{
  const exp=new Laboratory(setup())
  await exp.advance()
  const prior=previousStates(exp)
  await exp.advance()
  const archived=await save(exp)
  const focus=exp.engine.vocab.indexOf('b')
  const session=await prepareTeaching(exp,'B',2,'sky',focus)
  const {summary:s}=session
  assert.ok(s.canOmit && s.matched && s.canFork)
  assert.equal(s.count,12)
  const before=prior.get(exp.pair.B),after=lastState(exp.pair.B)
  const engine=exp.engine, plan=engine.plan
  const frame=currentFrame(exp,prior)
  const batch=batchFor(engine,before.rng,exp.pair.B,2)
  const {logits,a,gradient,loss}=engine.cpu(before.w,batch.x,batch.y,true)
  const z=logits.slice(),values=a.slice(),grad=gradient.slice()
  const probe=engine.forward(before,engine.data.encode('sky'))
  const v=plan.vocab
  near(s.table.reduce((sum,r)=>sum+r.loss/12,0),loss)
  for(let i=0;i<s.count;i++) {
    const {signal,channels,masked}=session.select(i)
    assert.equal(masked.hash,session.measure(i).hash)
    const start=i*v
    const exps=Array.from(z.slice(start,start+v),x=>Math.exp(x))
    const p=exps.map(x=>x/exps.reduce((a,b)=>a+b,0))
    const id=batch.y[i]
    const slice=batch.x.slice(i-i%4,i+1)
    const result=engine.forward(after,slice)
    near(result.probs[id],signal.to)
    near(signal.from,p[id])
    near(signal.loss,-Math.log(p[id]))
    if(i===3) assert.deepEqual(frame.b.stats.signal,signal)
    const omitted=engine.cpu(before.w,batch.x,labelsFor({...batch,omit:i}),true)
    near(omitted.loss,loss+Math.log(p[id])/12)
    let dot=0
    for(let k=0;k<plan.spec.width;k++){
      const h=values[plan.last+i*8+k], j=plan.weights.readout+k*v+id
      assert.equal(h,signal.hidden[k])
      near(signal.contribution[k],(p[id]-1)/12*h)
      near(grad[j]-omitted.gradient[j],signal.contribution[k])
      assert.equal(channels[k].gradient,grad[j])
      assert.equal(channels[k].masked,omitted.gradient[j])
      assert.equal(signal.change[k],after.w[j]-before.w[j])
      assert.equal(channels[k].index,j)
      for(let col=0;col<v;col++){
        const training=(p[col]-Number(id===col))*h
        // The probe workspace can be reused by a selection. Reconstruct its
        // hidden value directly at the proper prefix each time.
        const original=engine.forward(before,engine.data.encode('sky'))
        const hidden=original.a[original.plan.last+16+k]
        dot+=training*hidden*(probe.probs[col]-Number(col===focus))
      }
    }
    near(dot,s.table[i].alignment)
  }
  assert.equal(await save(exp),archived)
})

test('masking a single training loss leaves later inputs and labels intact, and persists exactly once',async()=>{
  for(const tuned of [true,false]){
    const exp=new Laboratory(setup(tuned))
    while(!exp.done) await exp.advance()
    const snapshot=structuredClone(exp.pair)
    const teacher=await prepareTeaching(exp,'B',2,'sky')
    const {summary:s}=teacher, preview=teacher.select(5)
    await exp.fork('B',1,{prompt:'sky',updates:4,rateA:s.peak,rateB:s.peak,treatment:control})
    await exp.advance()
    const a=await transition(exp,'A',1),b=await transition(exp,'B',1)
    assert.deepEqual(a.old,b.old)
    assert.deepEqual(a.state,await exp.seek('B',2,0))
    assert.deepEqual(b.batch.x,a.batch.x)
    assert.deepEqual(b.batch.y,a.batch.y)
    assert.equal(a.batch.rng,b.batch.rng)
    assert.equal(a.batch.omit,undefined)
    assert.equal(labelsFor(b.batch)[5],ignoredLabel)
    assert.equal(labelsFor(b.batch).filter(x=>x===ignoredLabel).length,1)
    assert.equal(b.batch.x[6],b.batch.y[5])
    assert.equal(preview.masked.hash,fingerprint(b.state))
    assert.equal(preview.masked.probe.top,b.row.top)
    assert.deepEqual(dataEdits(exp),[])
    const trace=await weightTrace(exp,'B',1,preview.channels[0].index)
    assert.equal(trace.raw,preview.channels[0].masked)
    assert.equal(trace.rate,s.rate)
    assert.equal(trace.peak,s.peak)
    assert.equal(trace.omit,5)
    const masked=await prepareTeaching(exp,'B',1,'sky')
    assert.equal(masked.summary.canOmit,false)
    assert.equal(masked.select(5).signal.slope,0)
    assert.equal(masked.select(5).masked,null)
    assert.throws(()=>masked.measure(1))
    const file=await save(exp)
    const parsed=JSON.parse(file)
    assert.equal(parsed.format,'first-weights/3')
    const {exp:again}=await recover(file)
    while(!again.done) { await again.advance(); await exp.advance() }
    assert.equal(await save(exp),await save(again))
    assert.deepEqual(exp.pairs[0],snapshot)
    assert.equal((await transition(again,'B',2)).batch.omit,undefined)
    assert.deepEqual(lastState(again.pair.A),lastState(snapshot.B))
    assert.notDeepEqual(lastState(again.pair.A),lastState(again.pair.B))
    assert.equal((await replay(again)).mismatch,null)
    const csv=metricsCSV(again)
    assert.equal(csv.split('\r\n').filter(r=>r.endsWith(',2,2')).length,1)
    parsed.format='first-weights/2'
    await assert.rejects(recover(JSON.stringify(parsed)),/version/)
    parsed.format='first-weights/3'
    parsed.body.pairs[1].treatment.position=2
    parsed.digest=await sha256(JSON.stringify(parsed.body))
    await assert.rejects(recover(JSON.stringify(parsed)),/mismatch|Inconsistent/)
  }
})

test('a device failure while masking retries the complete transaction with identical RNG',async()=>{
  const c={...setup(),rateA:.01,rateB:.01,treatment:control}
  const exp=new Laboratory(c), normal=new Laboratory(c)
  const seen=[]
  await exp.runtime.use('webgpu',async()=>({close(){},async gradient(w,x,y){
    seen.push([...y])
    if(seen.length===2) throw Error('test device lost')
    return exp.engine.cpu(w,x,y,true)
  }}))
  await exp.advance()
  await normal.advance()
  assert.equal(seen[1][5],ignoredLabel)
  assert.notEqual(seen[0][5],ignoredLabel)
  assert.equal(exp.runtime.name,'cpu')
  assert.equal(await save(exp),await save(normal))
  for(const treatment of [{...control,index:3},{...control,position:-1},{...control,position:4},{...control,index:1.2}])
    assert.throws(()=>new Laboratory({...c,treatment}))
  assert.throws(()=>new Laboratory({...c,rateB:.02}),/equal/)
})
