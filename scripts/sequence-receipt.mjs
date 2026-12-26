// Extract only the public example measurements from a successful hosted job.
import {execFileSync} from 'node:child_process'
import {readFile,mkdir,writeFile} from 'node:fs/promises'
import assert from 'node:assert/strict'
const [id,commit]=process.argv.slice(2)
assert.match(id??'',/^\d+$/)
assert.match(commit??'',/^[0-9a-f]{40}$/)
const api=path=>JSON.parse(execFileSync('gh',['api','repos/nazeeh111/First-Weights/'+path],{maxBuffer:10*1024**2}))
const run=api('actions/runs/'+id)
const {jobs}=api('actions/runs/'+id+'/jobs')
const job=jobs.find(row=>row.name==='pretrained')
assert.equal(run.head_sha,commit)
assert.equal(job.head_sha,commit)
assert.equal(job.conclusion,'success')
assert.equal(run.event,'workflow_dispatch')
const events=api('check-runs/'+job.id+'/annotations?per_page=100')
const reports=tag=>events.filter(e=>e.message.startsWith(tag)).map(e=>JSON.parse(e.message.slice(tag.length)))
const inbox=JSON.parse(await readFile('results/inbox.json','utf8'))
const native=reports('Sequence classifier ').sort((a,b)=>a.frozen-b.frozen)
const pairs=reports('Internal adapter parity ').sort((a,b)=>a.parameters-b.parameters)
assert.deepEqual(native.map(v=>v.frozen),[134515008,1711376384])
assert.deepEqual(pairs.map(v=>v.name),['compact','pretrained'])
for(const [i,model] of native.entries()){
  const pair=pairs[i]
  assert.equal(pair.epoch,model.best)
  assert.equal(pair.parameters,model.frozen)
  assert.deepEqual(pair.labels,inbox.labels)
  assert.equal(model.dataSHA,inbox.nativeExamples)
  assert.ok(model.peftReload&&model.paddingCheck&&model.exactResume&&pair.allWinnersAgree)
  assert.equal(model.counts.train,96)
  assert.equal(model.training.length,3)
  assert.equal(model.test.total,24)
  assert.equal(model.bestValidation.total,24)
  assert.equal(pair.rows.length,2)
  assert(Math.max(...Object.values(pair.maxError))<.01)
}
const live=reports('Sequence file passed ')
const proof={commit,run:run.html_url,job:job.html_url,native,pairs,...(live.length?{live}:{})}
await mkdir('work',{recursive:true})
const name='work/sequence-'+id+'.json'
await writeFile(name,JSON.stringify(proof)+'\n',{flag:'wx'})
console.log(name)
for(const {name,rows,maxError} of pairs)console.log(name,maxError,rows.map(r=>[r.on.top,r.off.top,r.on.probabilities[r.on.top],r.off.probabilities[r.on.top]]))
