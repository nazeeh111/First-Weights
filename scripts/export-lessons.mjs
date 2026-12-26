// Only the pinned public measurements from the reviewed commit are accepted.
// The packager supplies those bytes on stdin. Never enumerate a work folder.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {ReadoutRun,openLesson,saveLesson,verifyPublic} from '../docs/engine/readout-run.js'
const publicData=JSON.parse(readFileSync(0,'utf8'))
const output={}
for(const [name,size,question] of [['vela',null,6],['lunar-135m',135,0],['lunar-1.7b',1700,0]]){
  const pack=await verifyPublic(size?publicData.lunar:publicData.vela,size)
  const run=new ReadoutRun(pack)
  const steps=run.view().steps
  run.train(steps)
  const view=run.view({pass:steps,id:question,side:'B'})
  const saved=await saveLesson(run,view)
  const restored=await openLesson(saved)
  assert.deepEqual(restored.view,view)
  assert.deepEqual(restored.run.states,run.states)
  output[name+'.lesson.json']=saved+'\n'
}
process.stdout.write(JSON.stringify(output))
