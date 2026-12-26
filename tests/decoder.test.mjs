import {test} from 'node:test'
import assert from 'node:assert/strict'
import {smallFiles,smallLesson} from './decoder-fixture.js'
import {planDecoder,runDecoder,multiply,attend} from '../docs/engine/decoder.js'
import {openDecoder,decoderShape} from '../docs/engine/safe-decoder.js'
import {ReadoutRun,openLesson,saveLesson} from '../docs/engine/readout-run.js'

test('Decode real safetensor layouts with shared prefixes, GQA, RoPE and byte merges',async()=>{
  const sample=smallLesson()
  let reference
  for(const dtype of ['F32','BF16','F16']){
    const task=await planDecoder(smallFiles({dtype}),sample)
    const {nodes,tokenizer,plan}=task
    assert.ok(nodes.length<plan.rows.reduce((s,v)=>s+v.prefix.length,0))
    assert.deepEqual(tokenizer.encode('ab a b12é'),[256,257,258,49,50,195,169])
    assert.equal(tokenizer.decode(257),' a')
    assert.throws(()=>tokenizer.encode('<eos>'))
    const events=[]
    const pack=await runDecoder(task,u=>events.push(u))
    assert.equal(events.length,6)
    assert.equal(events.at(-1).value,events[0].total)
    assert.equal(pack.model.parameters,260*8+8+2*(2*8+2*8*8+2*4*8+3*16*8))
    if(reference)assert.deepEqual(pack.rows,reference.rows)
    reference=pack
    const experiment=new ReadoutRun(pack)
    experiment.train(12)
    const reopened=await openLesson(await saveLesson(experiment,{pass:9}))
    assert.deepEqual(reopened.run.train(13),experiment.train(13))
  }
})

test('A different leaf in the prefix tree cannot affect a sibling prompt',async()=>{
  const spec=smallFiles({tied:false}),plan=smallLesson()
  const first=await runDecoder(await planDecoder(spec,plan))
  plan.lessons[0].teach=['Changed text']
  const second=await runDecoder(await planDecoder(spec,plan))
  assert.deepEqual(first.model,second.model)
  assert.deepEqual(first.rows.slice(1),second.rows.slice(1))
  assert.notEqual(first.rows[0].vector,second.rows[0].vector)
})

test('Reject unsupported models, corrupted files and lessons that break answer boundaries',async()=>{
  for(const mutate of [
    ({header})=>header['model.norm.weight'].data_offsets[0]++,
    ({header})=>header['model.norm.weight'].dtype='I8',
    ({header})=>header['model.layers.0.input_layernorm.weight'].data_offsets=header['model.norm.weight'].data_offsets,
    ({config})=>config.quantization_config={},
    ({config})=>config.rope_scaling={},
    ({config})=>config.num_hidden_layers=246,
    ({tokenizer})=>tokenizer.normalizer={type:'Lowercase'},
    ({tokenizer})=>tokenizer.model.merges.push('no such word'),
    ({tokenizer})=>tokenizer.model.vocab.ab=0
  ])await assert.rejects(()=>planDecoder(smallFiles({mutate}),smallLesson()))
  const files=smallFiles()
  await assert.rejects(()=>openDecoder({...files,weights:new Blob(['a'.repeat(64)])}))
  await assert.rejects(()=>openDecoder({...files,weights:{size:5*1024**3}}))
  await assert.rejects(()=>openDecoder({...files,config:new Blob(['{'])}))
  const corrupt=smallFiles({mutate:({blocks})=>{blocks[0][0]=Infinity}})
  await assert.rejects(async()=>runDecoder(await planDecoder(corrupt,smallLesson())))
  assert.throws(()=>decoderShape({model_type:'arbitrary'}))
  const plan=smallLesson()
  await assert.rejects(()=>planDecoder(files,{...plan,labels:[' ab',' b']}))
  await assert.rejects(()=>planDecoder(files,{...plan,labels:[' a',' a']}))
  plan.lessons[0].test=['A cat']
  await assert.rejects(()=>planDecoder(files,plan))
})

test('Tiled matrix projection honors offsets and attention is numerically stable',()=>{
  const input=Float32Array.from({length:30},(_,i)=>i)
  const out=new Float32Array(6*7)
  multiply(input,5,[1,0,0,0,0,0,0,1,0,0],out,7,2)
  for(let i=0;i<6;i++)assert.deepEqual([...out.slice(i*7,i*7+7)],[0,0,i*5,i*5+2,0,0,0])
  const z=attend([{path:[0]},{path:[0,1]}],{size:2,heads:2,groups:1,theta:10000},
    new Float32Array(8).fill(100),new Float32Array(4).fill(100),Float32Array.of(1,2,4,8))
  assert.deepEqual([...z],[1,2,1,2,4,8,4,8])
})
