// Verify only the public, fixed badge lesson. The generic CLI never posts traces.
import assert from 'node:assert/strict'
import { gunzipSync } from 'node:zlib'
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { mkdir, writeFile } from 'node:fs/promises'
import { parseTrace } from '../docs/lab/adapters.js'

const [runId,sha,mode]=process.argv.slice(2)
assert.match(runId,/^\d+$/)
assert.match(sha,/^[0-9a-f]{40}$/)
const api=path=>JSON.parse(execFileSync('gh',['api','repos/nazeeh111/First-Weights/'+path],{encoding:'utf8'}))
const run=api('actions/runs/'+runId)
assert.equal(run.event,'workflow_dispatch')
assert.equal(run.head_sha,sha)
assert.equal(run.name,'First Weights checks')
const job=api('actions/runs/'+runId+'/jobs').jobs.find(j=>j.name==='pretrained')
assert.equal(job.head_sha,sha)
assert.equal(job.conclusion,'success')
const messages=api('check-runs/'+job.id+'/annotations?per_page=100').map(a=>a.message)
const collect=label=>{
  let text=''
  for (const [offset,chunk] of messages.filter(s=>s.startsWith(label+' ')).map(s=>s.slice(label.length+1).split(' ')).sort((a,b)=>Number(a[0])-Number(b[0]))) {
    assert.equal(text.length,Number(offset))
    text+=chunk
  }
  const raw=Buffer.from(text,'base64')
  return raw[0]===31 && raw[1]===139 ? gunzipSync(raw) : raw
}
const versions=messages.find(s=>s.startsWith('Pretrained versions ')).slice('Pretrained versions '.length)
const result=JSON.parse(collect('Badge report')),raw=collect('Badge trace')
assert.equal(result.model,'HuggingFaceTB/SmolLM2-1.7B')
assert.equal(result.revision,'d4c18ccb8a25e6e637e0609aac08a5d1a0436d1b')
assert.equal(result.weights,'1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0')
assert.equal(createHash('sha256').update(raw).digest('hex'),result.traceSHA256)
assert.ok(result.reload && result.control && result.resume)
const trace=parseTrace(String(raw))
assert.ok(trace.labels && trace.controlStep===24 && trace.config.steps===24)
assert.equal(trace.baseParameters,result.parameters)
assert.equal(trace.trainablePerBranch,result.perAdapter)
assert.equal(trace.device,'cpu')
const probes=result.probes
for (const key of ['base','A','B']){
  const r=key==='base'?trace.base:trace.rows.at(-1)[key]
  assert.equal(probes[key].length,4)
  assert.equal(probes[key][0].p,r.targetP)
  assert.equal(probes[key][0].topId,r.top)
  assert.deepEqual(probes[key].map(p=>p.answer),['green','blue','red','white'])
  for(const [i,q] of probes[key].entries()) {
    if(trace.questions.length) {
      assert.equal(trace.questions.length,4)
      assert.equal(trace.questions[i].prompt,q.prompt)
      assert.equal(r.probes[i].targetP,q.p)
      assert.equal(r.probes[i].top,q.topId)
    }
    assert.equal(q.prompt,'At the north gate, visitors learn that the badge for the '+['moon','sun','sea','leaf'][i]+' is')
    assert.equal(q.target,probes.base[i].target)
    assert.ok(q.p>=0 && q.p<=q.confidence && q.confidence<=1)
  }
  console.log(key,r.loss,'nats',probes[key].map(q=>[q.answer,q.top,q.p.toFixed(5)]))
}
if (result.inspection) {
  assert.deepEqual(result.inspection.matchedSteps,[12,24])
  assert.ok(result.inspection.sameHost && result.inspection.withoutQuestionsSeconds>0 &&
    result.inspection.withoutQuestionsSeconds>0 && trace.questions.length===4)
}
const record={commit:sha,run:run.html_url,job:job.html_url,versions,...result}
const check=messages.find(s=>s.startsWith('Readout checks '))
const readout=check?JSON.parse(check.slice('Readout checks '.length)):null
if(job.steps.some(step=>step.name.includes('dense PyTorch')))assert.ok(readout,'Missing readout proof')
if(readout){
  assert.equal(readout.model,result.model)
  assert.equal(readout.revision,result.revision)
  assert.equal(readout.parameters,result.parameters)
  assert.equal(readout.vocab,49152)
  assert.equal(readout.steps,64)
  assert.ok(readout.stateDrift<.002)
  for(const side of ['A','B']){
    const {peft,dense}=readout[side]
    assert.ok(peft.adapterDisabled&&peft.unloaded&&peft.fixedLogits)
    assert.equal(peft.topMatches,readout.prompts)
    assert.ok(peft.logit<.004&&peft.probability<.0005)
    assert.ok(Math.max(...Object.values(dense))<1e-6)
  }
  assert.ok(readout.B.peft.maxProtectedTV<.0005)
  console.log('Full decoder and independent optimizer checked',readout.prompts,'prompts on each branch.')
}
const out='work/native-'+runId
await mkdir(out,{recursive:true})
const info=JSON.stringify(record,null,2)+'\n'
if(readout)await writeFile(out+'/readout.json',JSON.stringify({commit:sha,run:run.html_url,job:job.html_url,versions,...readout},null,2)+'\n')
await writeFile(out+'/badges.json',raw)
await writeFile(out+'/pretrained.json',info)
if (mode==='--record') {
  await writeFile('docs/runs/badges.json',raw)
  await writeFile('results/pretrained.json',info)
}
console.log(trace.baseParameters,trace.trainablePerBranch,trace.elapsed,trace.config.context,trace.tokens)
