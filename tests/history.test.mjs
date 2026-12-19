import assert from 'node:assert/strict'
import test from 'node:test'
import { Laboratory } from '../docs/engine/branches.js'
import { save,recover } from '../docs/engine/archive.js'
import { recipe } from '../docs/lab/lessons.js'
import { trajectory,measurePrediction,remember } from '../docs/lab/trajectory.js'
import { probabilityCurve,recentPicks } from '../docs/lab/history.js'
import { stories } from '../docs/runs/frames.js'

test('every exact public observation agrees with the overlapping diagram and its previous prediction',()=>{
  for (const name of ['copy','conflict','flags']){
    const {trail,frames,config}=stories[name]
    assert.equal(trail.prompt,config.prompt)
    for(const side of ['A','B']) {
      const path=trail[side]
      assert.equal(path.length,config.warmup+config.updates+1)
      for(const row of path) {
        assert.ok(Number.isSafeInteger(row[0]) && row[1]>=0 && row[1]<=1)
      }
      for (const {a,b,step} of frames){
        const sample=side==='B' && b?b:a
        assert.equal(path[step][0],sample.top)
        assert.equal(path[step][1],sample.probs[trail.target])
        const prev=sample.stats.previous
        if(prev) assert.deepEqual(path[step-1],[prev.top,prev.probs[trail.target]])
      }
    }
  }
  const {trail,vocab}=stories.copy
  assert.equal(vocab[trail.B[136][0]],'B')
  assert.equal(vocab[trail.B[137][0]],'H')
  assert.equal(vocab[trail.A[137][0]],'B')
  assert.match(probabilityCurve(trail,vocab,640,128,137,true),/every trained step/)
  assert.doesNotMatch(probabilityCurve(trail,vocab,640,128,137,true),/1000\.00,/)
  assert.match(recentPicks(trail,vocab,137,128,true),/step 137 · chose H/)
})

test('history observer is reproducible after file verification, absent from archives and inert on forks',async()=>{
  const c={...recipe('copy'),warmup:1,updates:2}
  const watched=new Laboratory(c),unobserved=new Laboratory(c)
  measurePrediction(watched)
  while(!watched.done){
    await watched.advance()
    await unobserved.advance()
    measurePrediction(watched)
    measurePrediction(watched)
  }
  const file=await save(watched)
  assert.equal(file,await save(unobserved))
  const {exp}=await recover(file,null,{onState:remember})
  const trail=structuredClone(trajectory(watched))
  assert.deepEqual(trajectory(exp),trail)
  await exp.fork('B',1,{...c,prompt:'ABCAB'})
  await exp.advance()
  measurePrediction(exp)
  assert.equal(trajectory(exp),null)
  exp.active=0
  assert.deepEqual(trajectory(exp),trail)
  const plain=new Laboratory({...recipe('sky'),tests:[{prompt:'sky',answer:' '}]})
  assert.equal(trajectory(plain),null)
})
