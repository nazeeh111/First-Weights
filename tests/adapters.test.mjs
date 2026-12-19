import assert from 'node:assert/strict'
import test from 'node:test'
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { checkRecipe, defaults, exampleShape, parseTrace, planAdapter, readShapeFile } from '../docs/lab/adapters.js'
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
