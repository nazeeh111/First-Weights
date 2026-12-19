import assert from 'node:assert/strict'
import test from 'node:test'
import { Laboratory } from '../docs/engine/branches.js'
import { clockTask, measureChallenge, observeChallenge } from '../docs/lab/clock.js'
import { displayedScores, dataEdits } from '../docs/lab/lineage.js'
import { recipe } from '../docs/lab/lessons.js'
import { design } from '../docs/lab/guided.js'
import { recover, save } from '../docs/engine/archive.js'

test('an edited example changes the evaluation label only along its actual lineage', async () => {
  const c = { ...clockTask(),warmup:0,updates:2 }
  const exp = new Laboratory(c)
  const advance = async () => { await exp.advance(); measureChallenge(exp) }
  const fork = async (side,at,edit) => {
    await exp.fork(side,at,{...c,treatment:edit,rateA:0.01,rateB:0.01})
    measureChallenge(exp)
  }
  measureChallenge(exp)
  await advance()
  await fork('B',0,{kind:'example',index:0,sequence:'2+4=1|0+0'})
  assert.deepEqual(dataEdits(exp),[])
  await advance()
  assert.deepEqual(dataEdits(exp),['B'])
  assert.equal(displayedScores(exp).label,'Probe sums')
  await fork('B',1)
  assert.deepEqual(dataEdits(exp),['A','B'])
  await fork('B',-1)
  assert.deepEqual(dataEdits(exp),[])
  exp.active = 1
  await fork('A',1)
  assert.deepEqual(dataEdits(exp),[])
  exp.active = 2
  const {exp:restored} = await recover(await save(exp),null,{onState:observeChallenge})
  assert.deepEqual(dataEdits(restored),['A','B'])
  restored.active = 0
  assert.equal(displayedScores(restored).label,'Unseen sums')
})

test('custom designs use the selected configuration', () => {
  const c = { ...recipe('copy'),warmup:0,updates:3,rateA:0.1,rateB:0.2 }
  c.spec.seed = 23
  const html = design('copy',c)
  for (const s of ['Seed 23','0 shared steps','3 updates','0.1 and 0.2']) assert.ok(html.includes(s),s)
  assert.ok(!html.includes('512 updates'))
})

test('pause remains queued across fork preparation and resumes from the intact pair', async () => {
  // Exercise the actual worker queue in this test's isolated Node process.
  // Deliver a pause during the first asynchronous yield while preparing a
  // different prompt over the shared prefix. No engine methods are stubbed.
  let seq = 0
  const pending = new Map()
  globalThis.onmessage = null
  globalThis.postMessage = ({id,value,error}) => {
    if (!id) return
    const cb = pending.get(id)
    pending.delete(id)
    if (error) cb.reject(Error(error))
    else cb.resolve(value)
  }
  await import('../docs/lab/worker.js')
  const send = (type,options) => {
    const request = Promise.withResolvers()
    pending.set(++seq,request)
    onmessage({data:{id:seq,type,options}})
    return request.promise
  }
  const pause = () => onmessage({data:{type:'pause'}})
  const config = { ...recipe('sky'), warmup:0,updates:18 }
  Object.assign(config.spec,{width:4,batch:1,context:4})
  const base = await send('new',{config,backend:'cpu',train:true})
  assert.ok(base.done)
  const ready = send('fork',{side:'B',at:18,updates:4,rateA:0.001,rateB:0.003,prompt:'is ',backend:'cpu',train:true})
  const timer = setTimeout(pause,0)
  const child = await ready
  clearTimeout(timer)
  assert.equal(child.timeline.base,18)
  assert.equal(child.timeline.end,0)
  assert.equal(child.done,false)
  const resumed = await send('train')
  assert.equal(resumed.timeline.end,4)
  assert.ok(resumed.done)
  const parent = await send('select',{pair:0})
  assert.deepEqual(parent.timeline,base.timeline)
  const cancelled = send('select',{pair:1})
  pause()
  await assert.rejects(cancelled,/cancelled/)
  assert.equal((await send('status')).active,0)
})
