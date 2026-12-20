import assert from 'node:assert/strict'
import test from 'node:test'
import { Laboratory, batchFor, trainingExample } from '../docs/engine/branches.js'
import { sampleBatch } from '../docs/engine/data.js'
import { capture } from '../docs/lab/telemetry.js'
import { lastState, fingerprint } from '../docs/engine/experiment.js'
import { recipe } from '../docs/lab/lessons.js'
import { currentFrame, inspect } from '../docs/lab/instrument.js'
import { save } from '../docs/engine/archive.js'
import { stories } from '../docs/runs/frames.js'

const close = (x,y,tol=2e-6) => assert.ok(Math.abs(x-y)<tol, `${x} versus ${y}`)
const small = () => {
  const c = { ...recipe('copy'),warmup:0,updates:4 }
  Object.assign(c.spec,{batch:2,width:8})
  return c
}

test('the measured path crops only the drawing, preserves attention mass and reads the final output exactly',async()=>{
  const c = small()
  c.spec.context=16
  const lab = new Laboratory(c)
  const engine=lab.engine, state = lastState(lab.pair.A)
  const prompt='ABCDEFABCDEFABCD'
  const p=capture(engine,state,prompt,lab.pair.A,0)
  const direct=engine.forward(state,engine.data.encode(prompt))
  const { layers,from,n } = p.flow
  assert.equal(n,12)
  assert.equal(from,4)
  assert.equal(layers.length,3)
  assert.equal(layers.at(-1).top,p.top)
  assert.equal(layers.at(-1).confidence,p.probs[p.top])
  for(const [l,layer] of layers.entries()){
    assert.equal(atob(layer.stripe.pixels).length,n*c.spec.width)
    if(!l)continue
    for(const [h,flat] of layer.matrices.entries()) {
      assert.equal(flat.length,n*(n+1)/2)
      for(let q=0;q<n;q++) {
        const offset=direct.plan.attention[l-1].scores+(h*16+q+from)*16
        const missed = direct.a.slice(offset,offset+from).reduce((a,b)=>a+b,0)
        const row=flat.slice(q*(q+1)/2,(q+1)*(q+2)/2)
        assert.deepEqual(row,Array.from(direct.a.slice(offset+from,offset+from+q+1)))
        close(row.reduce((a,b)=>a+b,missed),1)
      }
    }
  }
  assert.equal(p.flow.weights.length,engine.plan.weights.tensors.length)
  for (const [j,g] of p.flow.weights.entries()) {
    const { start, size } = engine.plan.weights.tensors[j]
    const bytes=atob(g.pixels)
    assert.equal(bytes.length,size)
    for(let k=0;k<size;k++) assert.equal(bytes.charCodeAt(k),128+Math.round(127*Math.tanh(state.w[start+k]*3)))
  }
})

test('live observations and repeated deep inspection leave both CPU histories byte-identical',async()=>{
  const run = new Laboratory(small()), untouched = new Laboratory(small())
  while(!run.done){
    const before = lastState(run.pair.B)
    const previous = fingerprint(before)
    const b = sampleBatch(run.engine.spec,run.engine.data.training,before.rng)
    await run.advance()
    await untouched.advance()
    const live=currentFrame(run)
    const { stats } = live.b
    assert.equal(previous,fingerprint(before))
    assert.equal(stats.step,live.step)
    assert.deepEqual(stats.example,[...b.x.slice(0,12),b.y[11]])
    const results=await inspect(run,{at:live.step,prompt:run.config.prompt,tab:'tokens'})
    assert.deepEqual(results.B.before.flow,live.b.flow)
    assert.equal(stats.change,run.pair.B.rows.at(-1).update.change)
    assert.equal(stats.valid,run.pair.B.rows.at(-1).valid)
    close(stats.byTensor.reduce((s,d)=>s+d*d,0),stats.change**2)
    assert.deepEqual(lastState(untouched.pair.A),lastState(run.pair.A))
    assert.deepEqual(lastState(untouched.pair.B),lastState(run.pair.B))
  }
  assert.equal(await save(run),await save(untouched))
})

test('presented examples follow the real one-shot and full-corpus interventions',async()=>{
  const c=small()
  for(const treatment of [
    {kind:'example',index:0,sequence:'AAAAABBBBBCCC'},
    {kind:'corpus',A:c.texts.train,B:[...c.texts.train].reverse().join('')}
  ]){
    const exp=new Laboratory({...c,rateA:c.rateB,treatment})
    for(let i=1;i<=2;i++){
      const rng=lastState(exp.pair.A).rng
      await exp.advance()
      const frame=currentFrame(exp)
      for(const s of ['A','B']){
        const track=exp.pair[s]
        const batch=batchFor(exp.engine,rng,track,i)
        const actual=trainingExample(exp.engine,track,i)
        assert.deepEqual(actual,[...batch.x.slice(0,12),batch.y[11]])
        assert.deepEqual(frame[s.toLowerCase()].stats.example,actual)
      }
      if (i===1) assert.notDeepEqual(frame.a.stats.example,frame.b.stats.example)
      else if(treatment.kind==='example')assert.deepEqual(frame.a.stats.example,frame.b.stats.example)
    }
  }
})

test('all recorded diagrams use the same next token and layer outputs as the checkpoint',()=>{
  for (const story of Object.values(stories)) for(const {a,b,step} of story.frames){
    for (const row of [a,b].filter(Boolean)){
      assert.equal(row.stats.step,step)
      assert.equal(row.flow.layers.at(-1).top,row.top)
      close(row.flow.layers.at(-1).confidence,row.probs[row.top])
      const n=row.flow.n
      let j=0
      for(const layer of row.flow.layers.slice(1)) for(const head of layer.matrices){
        assert.deepEqual(head.slice(-n),row.attention[j++].slice(-n))
      }
    }
  }
})

test('editing one head redraws the verified downstream pass without touching a checkpoint',async()=>{
  const lab=new Laboratory(small())
  await lab.advance()
  const saved=await save(lab)
  const setup={at:1,side:'B',prompt:'BEACHBE',tab:'tokens',layer:0,head:1}
  for (const patch of [
    {kind:'head'},
    {kind:'activation',stage:'head',position:2,value:0},
    {kind:'activation',stage:'head',position:1,channel:0,value:-1},
    {kind:'activation',stage:'head',donor:'BECAHBE'}
  ]) {
    const intervention={...patch,side:'B',layer:0,head:1}
    const {A,B}=await inspect(lab,{...setup,intervention})
    assert.equal(A.after,undefined)
    const projected=B.after.flow.layers
    const final=projected.at(-1)
    assert.equal(final.top,B.after.top)
    close(final.confidence,B.after.probs[final.top])
    assert.deepEqual(projected[0],B.before.flow.layers[0])
    assert.deepEqual(projected[1].matrices,B.before.flow.layers[1].matrices)
    assert.notDeepEqual(projected[1].stripe,B.before.flow.layers[1].stripe)
    assert.notDeepEqual(projected[2].matrices,B.before.flow.layers[2].matrices)
    assert.equal(await save(lab),saved)
  }
})
