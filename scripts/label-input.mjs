// Only the initial Float32 parameters and the original encoded rows are
// shared with the independent PyTorch calculation. No JS updates are used.
import {readFile} from 'node:fs/promises'
import {TextTrainer,classifierOrder} from '../docs/engine/text-trainer.js'
import {textRuntime} from '../docs/engine/text-runtime.js'
import {inboxCSV,inboxProbe} from '../docs/lab/text-sample.js'
import assert from 'node:assert/strict'

const {trials}=JSON.parse(await readFile('results/label-signal.json'))
const runtime=textRuntime()
const starts=trials.map(({seed})=>{
  const run=new TextTrainer(inboxCSV,{seed})
  const {settings,recipe,state}=run
  assert.equal(state.step,0)
  const rows=run.order.map(j=>{
    const {ids,target}=run.train[j]
    return {row:run.data.sets.train[j]+1,ids,target}
  })
  const message=runtime.sequence(run.encode(inboxProbe),settings.context).ids
  const order=Array.from({length:settings.epochs},(_,epoch)=>
    classifierOrder(run.train.length,seed,epoch).map(j=>run.data.sets.train[j]+1))
  return {seed,settings,vocabulary:recipe.inputs,steps:recipe.steps,w:Array.from(state.w),rows,message,order}
})
process.stdout.write(JSON.stringify(starts))
