import {test} from 'node:test'
import assert from 'node:assert/strict'
import {workflowNotes} from '../scripts/workflow-notes.mjs'

test('workflow check names survive byte-limited GitHub annotations',()=>{
  const labels=Array.from({length:484},(_,i)=>i>350&&i<370?
    'Print café 100% → '+('measured predictions '.repeat(8))+i:'Verify both scores in a restored run '+i)
  const notes=workflowNotes(labels)
  const recovered=[]
  for(const note of notes){
    assert.ok(Buffer.byteLength(note)<=3970)
    const {at,names}=JSON.parse(note.split('Workflow checks ')[1].replaceAll('%25','%'))
    assert.equal(at,recovered.length)
    recovered.push(...names)
  }
  assert.deepEqual(recovered,labels)
  assert.ok(notes.length<=8)
  assert.throws(()=>workflowNotes(['π'.repeat(2100)]),/exceeds/)
})
