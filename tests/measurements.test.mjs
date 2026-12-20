import test from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { measurementReport } from '../docs/engine/proof.js'
import { measurementTable } from '../docs/lab/screens.js'
import { stories } from '../docs/runs/frames.js'

test('public measurement comparison counts every score and update and rejects stale recordings',async()=>{
  const text=await readFile('docs/runs/sky.json','utf8')
  const {body:exp,digest}=JSON.parse(text)
  assert.equal(digest,stories.sky.digest)
  const reference=await measurementReport(exp,text,digest)
  assert.equal(reference.checked,171)
  assert.equal(reference.outside,0)
  assert.equal(reference.first,null)
  assert.deepEqual(reference.groups.map(g=>g.different),[0,0,0,0,0])
  const count=exp.pairs[0].A.rows[1].update.byTensor.length
  assert.deepEqual(reference.groups.map(g=>g.count),[171,171,168,3*168,(3+count)*168])
  const row=exp.pairs[0].B.rows[1]
  row.valid+=1e-15
  row.confidence+=1e-14
  row.update.loss+=1e-14
  row.update.norm+=1e-14
  row.update.largest.gradient+=1e-14
  row.update.byTensor[1]+=1e-15
  const rounding=await measurementReport(exp,text,digest)
  assert.equal(rounding.outside,0)
  assert.deepEqual(rounding.groups.map(g=>g.different),[1,1,1,2,1])
  assert.match(measurementTable(rounding),/6 of [\d,]+ numbers differ/)
  row.update.byTensor[1]+=1
  const failure=await measurementReport(exp,text,digest)
  assert.deepEqual(failure.first,{side:'B',step:row.step})
  assert.equal(failure.outside,1)
  assert.ok(failure.groups.at(-1).maximum>=1)
  assert.match(measurementTable(failure),/outside tolerance/)
  await assert.rejects(measurementReport(exp,text,stories.copy.digest),/checksum/)
  await assert.rejects(measurementReport(exp,JSON.stringify({body:exp,digest}),digest),/checksum/)
})
