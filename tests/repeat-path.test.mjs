import assert from 'node:assert/strict'
import test from 'node:test'
import { readFile } from 'node:fs/promises'
import { repeatPath,compareRerun } from '../docs/lab/repeat-path.js'

const study=JSON.parse(await readFile('docs/runs/routing.json','utf8'))
const reference=study.perSeed.filter(r=>r.seed===72010)
test('published path replay checks the selected model, both dates and every outcome',()=>{
  assert.equal(study.primary.positive,6)
  assert.equal(study.primary.negative,6)
  assert.ok(study.primary.lower<0 && study.primary.upper>0)
  assert.equal(reference[1].hash,'82f94793')
  assert.ok(compareRerun(reference,reference).matched)
  for(const key of ['upstream','downstream','clean','muted','attention','values','both','otherAttention','otherValues','otherBothCorrect']){
    const different=structuredClone(reference)
    different[1][key]+=1
    assert.ok(!compareRerun(different,reference).matched,key)
  }
})

test('invalid reruns stop before starting training',async()=>{
  const options={seed:72010,bank:study.bank,reference}
  await assert.rejects(repeatPath({...options,seed:42}),/Seed/)
  await assert.rejects(repeatPath({...options,seed:72011}),/published model/)
  await assert.rejects(repeatPath({...options,reference:reference.slice().reverse()}),/published model/)
  await assert.rejects(repeatPath({...options,bank:study.bank.slice(1)}),/question bank/)
  const wrong=structuredClone(study.bank)
  wrong[0].source+=1
  await assert.rejects(repeatPath({...options,bank:wrong}),/question bank/)
})
