// Validate full-model training and offline Chrome downloads from a
// pinned Actions job before publishing the numerical evidence.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {mkdir,writeFile,readFile} from 'node:fs/promises'
import {createHash} from 'node:crypto'
const [id,sha]=process.argv.slice(2)
assert.match(id??'',/^\d+$/)
assert.match(sha??'',/^[0-9a-f]{40}$/)
const api=path=>JSON.parse(execFileSync('gh',['api','repos/nazeeh111/First-Weights/'+path],{encoding:'utf8',maxBuffer:8<<20}))
const run=api('actions/runs/'+id)
assert.equal(run.name,'First Weights checks')
assert.equal(run.event,'workflow_dispatch')
assert.equal(run.head_sha,sha)
const job=api('actions/runs/'+id+'/jobs').jobs.find(j=>j.name==='pretrained')
assert.equal(job.head_sha,sha)
assert.equal(job.conclusion,'success')
const notes=api('check-runs/'+job.id+'/annotations?per_page=100').map(n=>n.message)
const collect=prefix=>notes.filter(s=>s.startsWith(prefix+' ')).map(s=>JSON.parse(s.slice(prefix.length+1)))
const version=notes.find(n=>n.startsWith('Pretrained versions ')).slice('Pretrained versions '.length)
const raw={commit:sha,run:run.html_url,job:job.html_url,version,
  lesson: createHash('sha256').update(await readFile('native/lunar.json')).digest('hex'),entries:{}}
for(const [name,size] of [['compact',134515008],['pretrained',1711376384]]){
  const proof=collect('Decoder comparison').find(v=>v.parameters===size)
  const sensitivity=collect('Decoder sensitivity').find(v=>v.size===name).pilot
  const browser=collect('Model file passed').find(v=>v.name===name)
  const exported=collect('Browser export check').find(v=>v.name===name)
  assert.equal(proof.winners,proof.total)
  assert.equal(proof.total,2*8*((browser.steps??64)+1))
  if(browser.steps===96)assert.deepEqual(proof.selected.trace.at(-1).slice(-2),[2,2])
  assert.equal(proof.encodings,20)
  assert.ok(proof.hiddenError<.01&&proof.logitError<.01&&proof.probabilityError<.005)
  assert.equal(proof.weightsHash,name==='pretrained'?
    '1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0':
    '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1')
  assert.equal(browser.parameters,size)
  assert.ok(browser.standalone&&browser.matchedRestoration&&browser.measureMs>0&&browser.trainAndPaintMs>0)
  assert.equal(exported.parameters,size)
  for(const side of ['A','B']){
    assert.equal(exported[side].winners,8)
    assert.ok(exported[side].maxProbabilityError<.005&&exported[side].maxLogitError<.01)
    assert.ok(browser.artifacts.find(x=>x.side===side).bytes>0)
  }
  console.log(name,proof.winners,'matched winners,',browser.measureMs.toFixed(1),'ms to prepare,',
    browser.trainAndPaintMs.toFixed(1),'ms to train and draw,',exported.A.winners+exported.B.winners,'exported answers')
  raw.entries[name]={proof,sensitivity,browser,exported}
}
const root='work/native-'+id
await mkdir(root,{recursive:true})
await writeFile(root+'/decoder.json',JSON.stringify(raw,null,2)+'\n')
