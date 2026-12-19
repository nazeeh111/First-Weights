// Reconstruct only public synthetic measurements from a completed native test job.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'

const [runId, sha, mode]=process.argv.slice(2)
assert.match(runId,/^\d+$/)
assert.match(sha,/^[0-9a-f]{40}$/)
const api=path=>JSON.parse(execFileSync('gh',['api','repos/nazeeh111/First-Weights/'+path],{encoding:'utf8'}))
const run=api('actions/runs/'+runId)
assert.equal(run.event,'workflow_dispatch')
assert.equal(run.head_sha,sha)
assert.equal(run.name,'First Weights checks')
const job=api('actions/runs/'+runId+'/jobs').jobs.find(j=>j.name==='adapters')
assert.equal(job.head_sha,sha)
assert.equal(job.conclusion,'success')
const messages=api('check-runs/'+job.id+'/annotations?per_page=100').map(a=>a.message)
const versions=messages.find(s=>s.startsWith('Native versions ')).slice('Native versions '.length)
const tests=messages.filter(s=>s.startsWith('LoRA test ')).map(s=>JSON.parse(s.slice(10)))
const small=tests.find(t=>t.test==='recovery')
const large=tests.find(t=>t.test==='scale')
assert.ok(small.resume && small.reload && small.control && small.steps===24)
assert.ok(large.parameters>=1e9 && large.control && large.reload && large.steps===8 && large.resume)
const collect=label=>{
  let text=''
  for (const [offset,chunk] of messages.filter(s=>s.startsWith(label+' ')).map(s=>s.slice(label.length+1).split(' ')).sort((a,b)=>Number(a[0])-Number(b[0]))) {
    assert.equal(text.length,Number(offset))
    text+=chunk
  }
  return Buffer.from(text,'base64')
}
const scale=collect('LoRA scale')
assert.equal(createHash('sha256').update(scale).digest('hex'),large.traceSha256)
assert.deepEqual(JSON.parse(scale).tokens,{})
const demo=collect('LoRA example')
assert.equal(createHash('sha256').update(demo).digest('hex'),small.traceSha256)
const trace=JSON.parse(demo)
assert.equal(trace.format,'first-weights/lora-trace-1')
assert.equal(trace.baseParameters,small.parameters)
assert.equal(trace.controlStep,small.steps)
assert.deepEqual(trace.base,trace.control)
assert.ok(trace.labels && trace.tokens && Object.values(trace.tokens).every(t=>['<unk>','<pad>','sun','moon','sky','sea','is','gold','white','red','blue','.'].includes(t)))
const record={commit:sha,run:run.html_url,job:job.html_url,versions,small,large}
const out='work/native-'+runId
await mkdir(out,{recursive:true})
await writeFile(out+'/trace.json',demo)
await writeFile(out+'/scale.json',scale)
await writeFile(out+'/verification.json',JSON.stringify(record,null,2)+'\n')
if(mode==='--record') {
  await writeFile('docs/runs/adapters.json',demo)
  await writeFile('docs/runs/scale.json',scale)
  await writeFile('results/adapters.json',JSON.stringify(record,null,2)+'\n')
}
console.log('Verified the toy and billion-parameter LoRA runs.',demo.length,'bytes in the public example.')
console.log(trace.rows.map(row=>[row.step,row.A.top,row.B.top,row.B.targetP.toFixed(2)]))
