import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import { save, recover } from '../docs/engine/archive.js'
import { Laboratory } from '../docs/engine/branches.js'
import { intervene } from '../docs/engine/microscope.js'
import { change, publicMode } from '../docs/lab/donor.js'
import { headChart, peakChange, measuredIndex } from '../docs/lab/head-chart.js'
import { measureHeads, positionTests } from '../docs/lab/head-effects.js'
import { recipe } from '../docs/lab/lessons.js'
import { permalink, route } from '../docs/lab/guided.js'
import { stories } from '../docs/runs/frames.js'

test('every head and saved checkpoint is a real paired inference on the original prompt', async () => {
  const text=(await readFile('docs/runs/copy.json','utf8')).trimEnd()
  const {exp}=await recover(text,null,{pinned:stories.copy.digest})
  const {engine,config}=exp
  const lens={layer:0,head:1,side:'B'}
  const all=measureHeads(exp,'B','mute')
  const only=measureHeads(exp,'B','mute/3')
  const last=measureHeads(exp,'B','mute/7')
  const swap=measureHeads(exp,'B','swap')
  const same=measureHeads(exp,'B','control')
  const other=measureHeads(exp,'A','mute')
  assert.equal(all.samples.length,55)
  assert.equal(all.samples.filter(row=>row.step===128).length,1)
  assert.equal(all.samples[measuredIndex(all.samples,137)].step,128)
  assert.equal(all.samples[measuredIndex(all.samples,140)].step,140)
  assert.deepEqual(all.samples.slice(0,12),other.samples.slice(0,12))
  assert.notEqual(other.samples.at(-1).p,all.samples.at(-1).p)
  for(const [i,row] of all.samples.entries()){
    assert.deepEqual([row.top,row.p],stories.copy.trail.B[row.step])
    const state=await exp.seek('B',row.step-config.warmup)
    for(const [id,v] of row.heads.entries()){
      const z=engine.forward(state,engine.data.encode(config.prompt),{ layer:Math.floor(id/2),head:id%2 })
      assert.equal(v.top,z.top)
      assert.equal(v.p,z.probs[engine.vocab.indexOf('A')])
      if(id>=2){
        // No token mixing after the last attention block.
        assert.equal(only.samples[i].heads[id].p,row.p)
        assert.deepEqual(last.samples[i].heads[id],v)
      }
    }
  }
  const max=peakChange(all.samples)
  assert.equal(max.id,1)
  assert.equal(all.samples[max.index].step,620)
  assert.ok(Math.abs(max.amount+.918885)<1e-5)
  const final=exp.pair.B.saved.at(-1).state
  const sites=positionTests(engine,final,0,1)
  assert.equal(sites.single.length,7)
  assert.deepEqual(sites.single[2],only.samples.at(-1).heads[1])
  assert.ok(Math.abs(sites.single[2].p-sites.p+.3828)<.0001)
  assert.ok(Math.abs(sites.all.p-sites.p+.8324)<.0001)
  for(const series of [swap,same]){
    const edit=change(lens,series.mode)
    const manual=intervene(engine,final,config.prompt,edit)
    assert.equal(series.samples.at(-1).heads[1].p,manual.probs[1])
  }
  const view=headChart({effects:{...only,sites},lens,edit:change(lens,'mute/3'),step:640,max:640,config,vocab:engine.vocab})
  assert.match(view.readout,/Mute only at 3 · A/)
  assert.match(view.readout,/-38.3 pp/)
  assert.equal(view.timeline.match(/class="head-sample/g).length,220)
  assert.equal(view.sites.match(/class="site-test"/g).length,8)
  assert.doesNotMatch(JSON.stringify(view),/undefined|NaN/)
  assert.equal(await save(exp),text)
})

test('observing head effects during training preserves updates, restoration and branch isolation',async()=>{
  const config={...recipe('copy'),warmup:2,updates:3}
  const a=new Laboratory(config),b=new Laboratory(config)
  while(!a.done){
    const first=measureHeads(a,'A','mute')
    assert.deepEqual(first,measureHeads(a,'A','mute'))
    measureHeads(a,'B','mute/2')
    if(a.pair) positionTests(a.engine,a.pair.B.saved.at(-1).state,1,0)
    await a.advance()
    await b.advance()
  }
  assert.equal(await save(a),await save(b))
  const series=measureHeads(a,'B','swap')
  assert.deepEqual(series.samples.map(r=>r.step),[0,2,5])
  const {exp}=await recover(await save(a))
  assert.deepEqual(measureHeads(exp,'B','swap'),series)
  await a.fork('A',2,{...config,updates:1})
  assert.equal(measureHeads(a,'B','mute'),null)
  a.active=0
  assert.deepEqual(measureHeads(a,'B','swap'),series)
  const custom=new Laboratory({...config,prompt:'AB'})
  assert.equal(measureHeads(custom,'A','mute'),null)
})

test('public links and files retain the one-position mute without encoding private content',async()=>{
  const lens={side:'B',layer:0,head:1,channel:0,mask:15}
  const edit=change(lens,'mute/3')
  assert.deepEqual(edit,{kind:'activation',stage:'head',head:1,layer:0,side:'B',position:2,value:0})
  const link=permalink('copy',640,lens,edit)
  assert.equal(link,'#copy/640/B/1/2/mute/3')
  assert.equal(route(link).effect,'mute/3')
  assert.equal(publicMode(lens,{...edit,channel:0}),'view')
  assert.equal(publicMode(lens,{...edit,value:1}),'view')
  assert.equal(permalink('flags',10,lens,edit),'#flags/10/B/1/2/view')
  for(const hash of ['#flags/10/A/1/2/mute/3',link+'?text',link+'0',link.slice(0,-1)+'0',link.slice(0,-1)+'8']) {
    assert.equal(route(hash,null),null)
  }
  const exp=new Laboratory({...recipe('copy'),warmup:0,updates:1})
  await exp.advance()
  const text=await save(exp,null,{at:1,lens,tab:'tokens',prompt:'BEACHBE',intervention:edit})
  const {view}=await recover(text)
  assert.equal(publicMode(view.lens,view.intervention),'mute/3')
})
