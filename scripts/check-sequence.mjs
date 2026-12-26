// Independent PEFT vs streamed browser inference, including the Q/V removal.
import {readFile,writeFile} from 'node:fs/promises'
import {openAsBlob} from 'node:fs'
import assert from 'node:assert/strict'
import {planSequence,runSequence} from '../docs/engine/sequence.js'

const name=process.argv[2]
assert(['compact','pretrained'].includes(name))
const base='work/'+name+'-base/'
const work='work/sequence-'+name+'/'
const sample=JSON.parse(await readFile(work+'reference.json','utf8'))
const files={config:await openAsBlob(base+'config.json'),tokenizer:await openAsBlob(base+'tokenizer.json'),
  weights:await openAsBlob(base+'model.safetensors'),adapter:await openAsBlob(work+'adapter.fwsequence.json')}
const t=performance.now()
const job=await planSequence(files,sample.messages)
assert.deepEqual(job.prefixes.map(r=>r.prefix),sample.inputs)
const r=await runSequence(job,({title})=>console.log(title))
assert.deepEqual(r.labels,sample.labels)
assert(!r.cut.some(Boolean))
const maxError={on:0,off:0}
for(const [kind,target] of [['on',sample.trained],['off',sample.headOnly]]){
  const values=r[kind]
  for(const [i,row] of target.entries()){
    assert.equal(values[i].top,row.indexOf(Math.max(...row)))
    for(let j=0;j<row.length;j++){
      const err=Math.abs(row[j]-values[i].logits[j])
      maxError[kind]=Math.max(err,maxError[kind])
      assert.ok(err<.01,'logit disagreement '+[i,j,err])
    }
  }
}
const proof={name,ms:performance.now()-t,epoch:r.epoch,positions:job.nodes.length,maxError,
  parameters:job.source.parameters,labels:r.labels,allWinnersAgree:true,rows:r.on.map((v,i)=>({on:v,off:r.off[i]}))}
await writeFile(work+'verified.json',JSON.stringify(proof)+'\n',{flag:'wx'})
console.log('::notice::Internal adapter parity '+JSON.stringify(proof))
