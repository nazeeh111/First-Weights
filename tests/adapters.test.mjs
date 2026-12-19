import assert from 'node:assert/strict'
import test from 'node:test'
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { checkRecipe, defaults, exampleShape, firstLapse, smolShape, parseTrace, planAdapter, readShapeFile } from '../docs/lab/adapters.js'
import { memoryPanel } from '../docs/lab/adapter-view.js'

const proof=JSON.parse(await readFile('results/adapters.json'))
const get=k=>readFile('docs/runs/'+k+'.json','utf8')

test('native recipe and parameter budget agree with both independent PEFT exports',async()=>{
  assert.deepEqual(defaults,JSON.parse(await readFile('native/recipe.json')))
  for(const [key,ref,model] of [
    ['adapters',proof.small,{...exampleShape,hidden_size:64,intermediate_size:128,num_hidden_layers:2,num_attention_heads:4,num_key_value_heads:2}],
    ['scale',proof.large,exampleShape]
  ]){
    const text=await get(key)
    assert.equal(createHash('sha256').update(text).digest('hex'),ref.traceSha256)
    const trace=parseTrace(text)
    const plan=planAdapter(model,trace.config)
    assert.equal(trace.baseParameters,plan.parameters)
    assert.equal(trace.trainablePerBranch,plan.trainable)
    assert.equal(trace.config.steps,ref.steps)
    assert.equal(trace.controlStep,ref.steps)
    assert.ok(ref.reload && ref.resume && ref.control)
    assert.deepEqual(ref.loss,[trace.base.loss,trace.rows.at(-1).A.loss,trace.rows.at(-1).B.loss])
    assert.deepEqual(trace.rows[0].A,trace.rows[0].B)
    assert.ok(trace.rows.at(-1).A.gradient>0)
    assert.notEqual(trace.rows.at(-1).A.loss,trace.rows.at(-1).B.loss)
  }
  const big=planAdapter(exampleShape,defaults)
  assert.ok(big.parameters>1e9)
  assert.equal(big.trainable,53248)
  assert.equal(big.fp32-big.bf16,2*big.parameters)
  assert.equal(planAdapter(exampleShape,{...defaults,targets:'qkvo'}).trainable,2*big.trainable)
  assert.match(memoryPanel(exampleShape,defaults),/53,248/)
})

test('reject malformed or mislabeled native traces, impossible probabilities and changed controls',async()=>{
  const s=await get('adapters')
  for(const edit of [
    r=>r.config.batch=-4, r=>r.config.path='/tmp',
    r=>r.rows[1].B.confidence=1.1,r=>r.rows[1].B.hidden.pop(),r=>r.control.targetP=.5,
    r=>r.rows[1].A.attention.fill(0), r=>r.rows[0].A.loss=0, r=>r.rows[1].B.lr=1e-4,
    r=>r.tokens.__bad='label',r=>r.rows[1].step=0,r=>r.rows[2].B.target=4,
    r=>r.validationWindows=0, r=>r.model='bad<model>',r=>r.rows[1].B.targetP=.95
  ]){
    const t=JSON.parse(s);edit(t)
    assert.throws(()=>parseTrace(t))
  }
  for(const edit of [{model_type:'unknown'},{quantization_config:{}},{num_attention_heads:0},{num_key_value_heads:3}])
    assert.throws(()=>readShapeFile({...exampleShape,...edit}))
  assert.throws(()=>checkRecipe({...defaults,rateA:Infinity}))
  assert.throws(()=>checkRecipe({...defaults,steps:500,every:1}))
  assert.throws(()=>planAdapter(exampleShape,{...defaults,layers:48}))
})

test('the trained 1.7B badge experiment has measured probes at every sample and correct model dimensions',async()=>{
  const receipt=JSON.parse(await readFile('results/pretrained.json'))
  const text=await get('badges')
  assert.equal(createHash('sha256').update(text).digest('hex'),receipt.traceSHA256)
  const trace=parseTrace(text)
  assert.equal(trace.baseParameters,1711376384)
  const estimate=planAdapter(smolShape,trace.config)
  assert.equal(estimate.parameters,trace.baseParameters)
  assert.equal(estimate.trainable,trace.trainablePerBranch)
  assert.equal(trace.trainablePerBranch,786432)
  assert.ok(receipt.control && receipt.reload && receipt.resume)
  assert.equal(trace.questions.length,4)
  const {before,after,question,side}=firstLapse(trace)
  assert.deepEqual([trace.rows[before].step,trace.rows[after].step,question,side],[12,16,1,'B'])
  for(const row of trace.rows) for(const s of ['A','B']) {
    for(const q of row[s].probes) assert.equal(q.attention.length,14)
    assert.equal(row[s].targetP,row[s].probes[0].targetP)
    assert.equal(row[s].top,row[s].probes[0].top)
  }
  for(const s of ['base','A','B']){
    const q=(s==='base'?trace.base:trace.rows.at(-1)[s]).probes
    for(const [i,r] of q.entries())assert.equal(r.targetP,receipt.probes[s][i].p)
  }
  const plain=JSON.parse(await readFile('results/badges-basic.json'))
  assert.ok(!firstLapse(parseTrace(plain)))
  const stripped=JSON.parse(text)
  stripped.labels=false
  stripped.tokens={}
  for(const q of stripped.questions)delete q.prompt
  assert.equal(parseTrace(stripped).questions[0].prompt,undefined)
  for(const mutate of [
    r=>r.rows[1].A.probes.pop(),r=>r.control.probes[0].targetP=1,r=>r.questions[0].length=1,
    r=>r.labels=false,r=>r.questions[1].prompt=null,r=>r.rows[1].B.probes[2].target=9,
    r=>r.base.probes[1].loss=3
  ]){
    const t=JSON.parse(text)
    mutate(t)
    assert.throws(()=>parseTrace(t))
  }
})
