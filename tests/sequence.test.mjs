import {test} from 'node:test'
import assert from 'node:assert/strict'
import {sha256} from '../docs/engine/archive.js'
import {planSequence,runSequence} from '../docs/engine/sequence.js'
import {openDecoder} from '../docs/engine/safe-decoder.js'
import {smallFiles} from './decoder-fixture.js'

async function adapter(files,change=()=>{}){
  const base=await openDecoder(files)
  const length=Number(new DataView(await files.weights.slice(0,8).arrayBuffer()).getBigUint64(0,true))
  const config=JSON.parse(await files.weights.slice(8,8+length).text())
  for(const key of Object.keys(config))await base.visit(key,()=>{})
  const data=(n,offset=0)=>Buffer.from(Float32Array.from({length:n},(_,i)=>Math.sin(i*1.21+offset)*.35).buffer).toString('base64')
  const payload={format:'first-weights/sequence-browser-1',base:await base.identity(),width:8,depth:2,kv:4,
    rank:3,epoch:4,context:48,labels:['sky','sea'],head:data(16,3),
    adapters:[{q:[data(24,4),data(24,6)],v:[data(24,2),data(12,1)]}]}
  change(payload)
  return new Blob([JSON.stringify({payload,sha256:await sha256(JSON.stringify(payload))})])
}

test('adapter removal holds the label head fixed, regular files stay isolated',async()=>{
  for(const opt of [{},{tied:false,dtype:'F16'},{tied:true,dtype:'BF16'}]){
    const files=smallFiles(opt)
    files.adapter=await adapter(files)
    const messages=['hello friend','hello dad','hello friend']
    const task=await planSequence(files,messages)
    const steps=[]
    const result=await runSequence(task,s=>steps.push(s))
    assert.ok(steps.at(-1).value===steps.at(-1).total)
    assert.equal(result.on.length,3)
    assert.deepEqual(result.cut,[false,false,false])
    assert.deepEqual(result.on[0],result.on[2])
    assert.notDeepEqual(result.on[0],result.off[0])
    for(const item of [...result.on,...result.off])assert.ok(Math.abs(item.probabilities.reduce((a,b)=>a+b)-1)<1e-6)
    const alone=await runSequence(await planSequence(files,messages.slice(1,2)))
    assert.deepEqual(alone.on[0],result.on[1])
    assert.deepEqual(alone.off[0],result.off[1])
    const zero=await planSequence(files,messages)
    zero.adapters.forEach(layer=>{layer.q[1].fill(0);layer.v[1].fill(0)})
    const baseline=await runSequence(zero)
    assert.deepEqual(baseline.on,result.off)
    assert.deepEqual(baseline.on,baseline.off)
  }
})

test('wrong base, invalid rank, bad checksum and unsupported inputs never receive scores',async()=>{
  const original=smallFiles()
  const file=await adapter(original)
  const different=smallFiles({mutate:({blocks})=>{blocks[1][3]+=.09}})
  const mismatch=await planSequence({...different,adapter:file},['hello'])
  await assert.rejects(()=>runSequence(mismatch),/base files differ/)
  for(const change of [p=>p.rank=0,p=>p.width=9,p=>p.kv=1,p=>p.labels.push('sea'),
    p=>p.head='',p=>p.adapters[0].v.reverse(),p=>p.adapters=[]]){
    const modified=await adapter(original,change)
    await assert.rejects(()=>planSequence({...original,adapter:modified},['hello']))
  }
  const bad=new Blob([(await file.text()).replace('"sky"','"red"')])
  await assert.rejects(()=>planSequence({...original,adapter:bad},['test']),/checksum/)
  for(const input of [[],['   '],Array(33).fill('test'),['q'.repeat(1201)],['<eos>']]){
    await assert.rejects(()=>planSequence({...original,adapter:file},input))
  }
  const valid=await planSequence({...original,adapter:file},['x'.repeat(60),'ok'])
  assert.deepEqual(valid.cut,[true,false])
  assert.equal(valid.prefixes[0].prefix.length,48)
})
