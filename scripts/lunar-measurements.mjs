// Reproducible bootstrap for the public lunar lesson. Exclusively the
// predeclared badge prompts measured on fixed, published checkpoints.
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {gzipSync} from 'node:zlib'
import {createHash} from 'node:crypto'
const plan=JSON.parse(await readFile('native/lunar.json','utf8'))
const prompts=plan.lessons.flatMap(r=>[...r.teach,...r.test,...r.guard,...r.check])
const records={}
for(const name of ['compact','pretrained']){
  const expected=JSON.parse(await readFile('work/decoder-'+name+'.json','utf8')).pack
  const measured=JSON.parse(await readFile('work/decoder-'+name+'-browser.json','utf8'))
  for(const p of [expected,measured]){
    assert.equal(p.name,'Lunar badges')
    assert.deepEqual(p.rows.map(r=>r.prompt),prompts)
    assert.deepEqual(p.labels.map(l=>l.text),plan.labels)
    assert.equal(p.model.parameters,name==='compact'?134515008:1711376384)
  }
  records[name]={expected,measured}
}
const raw=Buffer.from(JSON.stringify(records))
const bytes=gzipSync(raw).toString('base64')
console.log('::notice::Public lunar digest '+createHash('sha256').update(raw).digest('hex'))
for(let i=0;i<bytes.length;i+=3000)console.log('Public lunar data '+i+' '+bytes.slice(i,i+3000))
