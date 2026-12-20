import test from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { save,recover } from '../docs/engine/archive.js'
import { stories } from '../docs/runs/frames.js'
import { routingTest } from '../docs/engine/routing.js'
import { pathPanel } from '../docs/lab/path-view.js'
import { route } from '../docs/lab/guided.js'
import { Laboratory } from '../docs/engine/branches.js'
import { copying } from '../docs/lab/lessons.js'

test('equivalent original and repaired head vectors, including every channel and every final score',async()=>{
  const archive=(await readFile('docs/runs/copy.json','utf8')).trimEnd()
  const {exp}=await recover(archive,null,{pinned:stories.copy.digest})
  const state=exp.pair.B.saved.at(-1).state
  const run=routingTest(exp.engine,state,'BEACHBE',2,1,1)
  assert.ok(Math.abs(run.clean.p-.8418295)<1e-6)
  assert.ok(Math.abs(run.muted.p-.4590534)<1e-6)
  assert.ok(Math.abs(run.choices[0].row.p-.7647)<1e-6)
  assert.ok(Math.abs(run.choices[0].value.p-.4956729)<1e-6)
  assert.ok(Math.abs(run.choices[1].row.p-.45949)<1e-6)
  for (const choice of run.choices) {
    const {vector,...sham}=choice.neither
    assert.deepEqual(sham,run.muted)
    for(const k of ['neither','row','value','both']){
      const row=k==='row'||k==='both'?choice.originalRow:choice.mutedRow
      const values=k==='value'||k==='both'?choice.originalValues:choice.mutedValues
      assert.ok(Math.abs(row.reduce((a,b)=>a+b)-1)<1e-6)
      for (let i=0;i<8;i++) {
        const dot=row.reduce((sum,p,j)=>sum+p*values[j][i],0)
        assert.equal(Math.fround(dot),choice[k].vector[i])
      }
    }
  }
  const html=pathPanel({...run,side:'B'},{row:true,value:false,head:0,channel:7},exp.engine.vocab,null)
  assert.match(html,/76.5%/)
  assert.match(html,/Channel 8/)
  assert.doesNotMatch(html,/undefined|NaN|data-path="share"/)
  assert.equal(await save(exp),archive)
})

test('restoration is isolated at earlier tokens and cannot reach into a different session',async()=>{
  const cfg={...copying(60),warmup:1,updates:1},exp=new Laboratory(cfg),control=new Laboratory(cfg)
  const state=exp.stem.saved[0].state
  for(const p of [0,1,4,5])for(const h of [0,1]){
    const snapshot=routingTest(exp.engine,state,'BEACHBE',p,h,1)
    for(const record of snapshot.choices){
      // With first-layer attention zeroed at one query, earlier normalized
      // residuals at the other positions and their values are unchanged.
      for(const [i,row] of record.originalValues.entries()) if (i!==p) assert.deepEqual(row,record.mutedValues[i])
    }
  }
  assert.throws(()=>routingTest(exp.engine,state,'BEACHBE',6,0,1),/before the last/)
  assert.throws(()=>routingTest(exp.engine,state,'BEACHBE',-1,1,1),/before the last/)
  assert.throws(()=>routingTest(exp.engine,state,'BEACHBE',0,3,1),/first-layer/)
  while(!exp.done){await exp.advance();await control.advance()}
  assert.equal(await save(exp),await save(control))
})

test('the public path route allows only actual layers and earlier positions',()=>{
  const target=route('#path')
  assert.deepEqual(target,{key:'copy',step:640,layer:0,head:1,side:'B',effect:'mute/3',path:{head:0,row:false,value:false}})
  const link='#copy/640/B/1/2/mute/3/path/1/row'
  assert.deepEqual(route(link).path,{head:0,row:true,value:false})
  for (const next of [link+'?data',link.replace('640','641'),link.replace('mute/3','mute/7'),
    link.replace('copy','sky'),link.replace('B/1/','B/2/'),link.replace('path/1','path/4')]) assert.equal(route(next,null),null)
})
