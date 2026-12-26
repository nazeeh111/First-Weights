// Read measurements for the fixed public prompts from a verified Actions job.
import {execFileSync} from 'node:child_process'
import {gunzipSync} from 'node:zlib'
import {createHash} from 'node:crypto'
import {readFile,writeFile,mkdir} from 'node:fs/promises'
import assert from 'node:assert/strict'

const [id,sha,mode]=process.argv.slice(2)
const extra=mode==='--transfer', name=extra?'questions':'vela'
assert.match(id??'',/^\d+$/)
assert.match(sha??'',/^[a-f0-9]{40}$/)
const api=path=>JSON.parse(execFileSync('gh',['api','repos/nazeeh111/First-Weights/'+path],{encoding:'utf8',maxBuffer:8<<20}))
const run=api('actions/runs/'+id)
assert.equal(run.head_sha,sha)
assert.equal(run.event,'workflow_dispatch')
assert.equal(run.name,'First Weights checks')
const job=api('actions/runs/'+id+'/jobs').jobs.find(x=>x.name==='pretrained')
assert.equal(job?.head_sha,sha)
assert.equal(job.conclusion,'success','Wait for a successful pretrained job before collecting measurements.')
assert.equal(job.steps.find(x=>x.name.includes('public Vela prompts'))?.conclusion,'success')
const notes=api('check-runs/'+job.id+'/annotations?per_page=100').map(x=>x.message)
const log=await readFile('work/'+name+'-'+id+'.log','utf8')
const pattern=extra?/Questions vector \d+ [a-zA-Z0-9+/=]+/g:/Vela vector \d+ [a-zA-Z0-9+/=]+/g
const rows=[...log.matchAll(pattern)].map(m=>m[0].split(' ')).sort((a,b)=>+a[2]-b[2])
const digest=notes.find(s=>s.startsWith(extra?'Additional questions SHA-256 ':'Vela sha256 '))?.split(' ').at(-1)
assert.ok(rows.length&&digest,'This run did not publish any feature vectors.')
assert.match(digest,/^[a-f0-9]{64}$/)
let encoded=''
for (const [,,start,chunk] of rows){
  assert.equal(encoded.length,Number(start))
  encoded+=chunk
}
const raw=gunzipSync(Buffer.from(encoded,'base64'),{maxOutputLength:4<<20})
assert.equal(createHash('sha256').update(raw).digest('hex'),digest)
const data=JSON.parse(raw)
const lesson=JSON.parse(await readFile('native/vela.json','utf8'))
assert.deepEqual(data.labels.map(v=>v.text),lesson.labels)
if(extra){
  const source=await readFile('research/vela-protocol.md','utf8')
  const frames=source.split('\n').filter(s=>s.startsWith('- ') && s.includes('SUBJECT')).map(s=>s.slice(2))
  assert.equal(frames.length,4)
  assert.equal(data.format,'first-weights/vela-transfer-1')
  assert.deepEqual(data.rows.map(r=>r.prompt),lesson.lessons.flatMap(x=>['Vela','Earth'].flatMap(planet=>
    frames.map(f=>f.replace('WORLD',planet).replace('SUBJECT',x.name)))))
}else{
  assert.equal(data.name,'Vela')
  assert.deepEqual(data.subjects,lesson.lessons.map(({name,target})=>({name,target})))
  assert.deepEqual(data.rows.map(r=>r.prompt),lesson.lessons.flatMap(x=>[...x.teach,...x.test,...x.guard,...x.check]))
}
assert.equal(data.model.parameters,1711376384)
assert.equal(data.model.revision,'d4c18ccb8a25e6e637e0609aac08a5d1a0436d1b')
console.log(job.html_url, raw.length, digest)
await mkdir('work',{recursive:true})
await writeFile('work/'+name+'-'+id+'.json',raw,{flag:'wx'})
