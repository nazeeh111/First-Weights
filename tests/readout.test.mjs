import {channelTrace} from '../docs/engine/channel.js'
import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {features,packFormat,prepareReadout,recipeFor,initialReadout,scoreReadout,measureReadout,
  marginReadout,factors,updateReadout} from '../docs/engine/readout.js'
import {adapterZip} from '../docs/engine/peft.js'
import {stream} from '../docs/engine/data.js'

const close=(a,b,eps=1e-10)=>assert.ok(Math.abs(a-b)<=eps,`${a} ≠ ${b}`)
const checkArray=(a,b,eps)=>{assert.equal(a.length,b.length);a.forEach((x,i)=>close(x,b[i],eps))}
const zeros=n=>new Float64Array(n)
const dot=(x,y,offset=0)=>x.reduce((s,v,i)=>s+v*y[offset+i],0)
function miniature(){
  const rng=stream(135)
  const samples=n=>Float32Array.from({length:n},()=>2*rng.next()-1)
  const width=10, vocab=15
  const labels=[1,4,5,8].map(id=>({id,text:' l'+id}))
  const subjects=[{name:'test one',target:1},{name:'test two',target:0}]
  const rows=[], logits=[]
  const weights=samples(width*vocab)
  for(const subject of [0,1])for(const role of ['teach','teach','test','guard','check']){
    const x=samples(width)
    const s=Array.from({length:vocab},(_,j)=>dot(x,weights,j*width))
    logits.push(s)
    const fixed=s.flatMap((score,id)=>labels.some(l=>id===l.id)?[]:[{score,id,text:' v'+id}])
    rows.push({subject,role,prompt:'row '+rows.length,length:4,
      scores:labels.map(l=>s[l.id]),vector:Buffer.from(x.buffer).toString('base64'),
      other:Math.log(fixed.reduce((s,x)=>s+Math.exp(x.score),0)),top:fixed.sort((a,b)=>b.score-a.score).slice(0,4)})
  }
  const model={width,vocab,name:'Small',parameters:width*vocab,identity:'a'.repeat(64),revision:null}
  return {pack:{format:packFormat,name:'Miniature',subjects,labels,model,rows},logits}
}

test('Coefficient updates equal dense SGD, including clipping, momentum and a masked example',()=>{
  const {pack,logits}=miniature()
  const settings=recipeFor(pack,{rank:3,rate:.7,seed:729})
  for(const protect of [true,false])for(const omit of [-1,1]){
    const input=features(pack)
    const m=prepareReadout(input,protect)
    const {width,vocab}=pack.model, {rank,rate,momentum}=settings
    // Independent projector for these two protected rows via a 2×2 inverse.
    const [x,y]=m.indices.guard.map(i=>input.vectors[i])
    const xx=dot(x,x), xy=dot(x,y), yy=dot(y,y), det=xx*yy-xy**2
    const normalized=input.vectors.map(h=>{
      const u=(dot(h,x)*yy-dot(h,y)*xy)/det, v=(dot(h,y)*xx-dot(h,x)*xy)/det
      return h.map((q,j)=>q-(protect?u*x[j]+v*y[j]:0))
    })
    const n=m.indices.teach.length
    const scale=Math.sqrt(m.indices.teach.reduce((s,i)=>s+dot(normalized[i],normalized[i]),0)/n)
    close(m.scale,scale)
    const h=normalized.map(row=>row.map(x=>x/scale))
    let state=initialReadout(m,settings)
    const initial=measureReadout(m,state,settings)
    const a=zeros(width*rank), b=state.output.slice()
    const va=zeros(a.length), vb=zeros(b.length)
    for(let step=0;step<20;step++){
      const da=zeros(a.length), db=zeros(b.length)
      let expected=0
      for(const [i,row] of pack.rows.entries()){
        const z=Array.from({length:rank},(_,r)=>dot(h[i],a,r*width))
        const s=logits[i].slice()
        for(const [l,label] of pack.labels.entries())s[label.id]+=dot(z,b,l*rank)
        const sum=s.reduce((t,v)=>t+Math.exp(v),0)
        const p=s.map(t=>Math.exp(t)/sum)
        const measured=scoreReadout(m,state,i)
        checkArray(measured.probs,pack.labels.map(x=>p[x.id]))
        close(measured.rest+measured.probs.reduce((s,v)=>s+v,0),1)
        assert.equal(measured.top,p.indexOf(Math.max(...p)))
        const {margin,base,contributions}=marginReadout(m,state,settings,i)
        close(base+contributions.reduce((s,v)=>s+v.value,0),margin)
        if(omit>=0)assert.equal(Math.abs(contributions[omit].value),0)
        if(row.role!=='teach'||i===m.indices.teach[omit])continue
        const target=settings.targets[row.subject]
        expected-=Math.log(p[pack.labels[target].id])/n
        for(const [l,label] of pack.labels.entries()){
          const e=(p[label.id]-Number(l===target))/n
          for(let r=0;r<rank;r++){
            db[l*rank+r]+=e*z[r]
            for(let d=0;d<width;d++)da[r*width+d]+=e*b[l*rank+r]*h[i][d]
          }
        }
      }
      const norm=Math.hypot(...da,...db)
      for(const [param,velocity,grad] of [[a,va,da],[b,vb,db]]){
        for(let j=0;j<param.length;j++){
          velocity[j]=velocity[j]*momentum+grad[j]/Math.max(1,norm)
          param[j]-=rate*velocity[j]
        }
      }
      const saved=structuredClone(state), next=updateReadout(m,state,settings,omit)
      assert.deepEqual(state,saved)
      close(next.gradient,norm)
      close(next.loss,expected)
      const folded=factors(m,next,settings)
      checkArray(folded.a,a.map(x=>x/scale))
      const denseB=zeros(rank*vocab)
      pack.labels.forEach(({id},l)=>denseB.set(b.slice(l*rank,(l+1)*rank),id*rank))
      checkArray(folded.b,denseB)
      if(protect)close(measureReadout(m,next,settings,initial).metrics.guard.tv,0)
      state=next
    }
  }
})

test('Reject malformed and overlapping feature sets, bad optimizer knobs and empty exports',()=>{
  const {pack}=miniature()
  for(const mutate of [
    p=>p.rows[1].vector='n/a',p=>p.rows[3].role='test',p=>p.rows[0].top[0].id=p.labels[0].id,
    p=>p.rows[2].scores[0]=NaN,p=>p.rows[9].other=-1000,p=>p.rows[5].length=129,
    p=>p.rows[7].prompt=p.rows[1].prompt,p=>p.labels[0].id=-10,p=>p.model.vocab=500000,
    p=>p.model.width=1,p=>p.model.identity=null,p=>p.subjects[0].target=55,
    p=>p.rows[1].vector=Buffer.from(new Float32Array(10).fill(Infinity).buffer).toString('base64')
  ]){
    const p=structuredClone(pack)
    mutate(p)
    assert.throws(()=>features(p))
  }
  for(const bad of [{rank:0},{targets:[0,5]},{rate:7},{seed:-1},{momentum:NaN}])assert.throws(()=>recipeFor(pack,bad))
  const m=prepareReadout(features(pack),false), params=recipeFor(pack)
  const zero=initialReadout(m,params)
  assert.throws(()=>adapterZip(m,zero,params))
  const trained=updateReadout(m,zero,params)
  const bytes=adapterZip(m,trained,params)
  assert.deepEqual(bytes,adapterZip(m,trained,params))
  for(const row of pack.rows)assert.ok(!Buffer.from(bytes).includes(row.prompt))
  const degenerate=structuredClone(pack)
  for(const row of degenerate.rows)row.vector=pack.rows[3].vector
  assert.throws(()=>prepareReadout(features(degenerate),true),/no trainable/)
})

import {ReadoutRun,openLesson,saveLesson,studioRoute,studioHash} from '../docs/engine/readout-run.js'
import {sha256} from '../docs/engine/archive.js'

test('Lossless save, independent continuation, omission replay and corruption checks', async()=>{
  const {pack}=miniature()
  const run=new ReadoutRun(pack)
  run.train(16)
  const before=structuredClone(run.states)
  const view={side:'A',pass:9,id:7,steps:40}
  const original=run.trajectory[16]
  const result=run.without('B',16,1)
  const skip=new ReadoutRun(pack,run.config,1)
  assert.deepEqual(skip.train(16).B,result)
  assert.deepEqual(run.states,before)
  assert.notDeepEqual(original.B,result)
  assert.notDeepEqual(run.states.A.at(-1).coef,run.states.B.at(-1).coef)
  const saved=await saveLesson(run,view)
  const restored=await openLesson(saved)
  assert.deepEqual(restored.view,view)
  assert.deepEqual(restored.run.states,before)
  restored.run.train(25)
  assert.deepEqual(run.states,before)
  assert.deepEqual(restored.run.trajectory[25],run.train(25))
  assert.deepEqual(restored.run.export('B',20),run.export('B',20))
  const changed=JSON.parse(saved)
  changed.body.checkpoint[0][2][0]=6
  await assert.rejects(()=>openLesson(JSON.stringify(changed)),/damaged/)
  changed.digest=await sha256(JSON.stringify(changed.body))
  await assert.rejects(()=>openLesson(JSON.stringify(changed)),/momentum/)
  await assert.rejects(()=>openLesson(' '.repeat(6*1024*1024+1)),/6 MiB/)
  assert.throws(()=>run.view({...view,steps:6}))
  assert.throws(()=>run.export('C',1))
  assert.throws(()=>run.train(129))
  assert.throws(()=>skip.without('A',1,0))
  assert.equal((await openLesson(JSON.stringify(pack))).run.states.A.length,1)
})

test('Public link parser has a bounded, numeric-only grammar',()=>{
  const view={side:'A',pass:12,steps:128,id:26}
  const config={targets:[6,8,4,0],seed:4294967295,rank:32,rate:.01,momentum:.85}
  const hash=studioHash(config,view,-1)
  assert.deepEqual(studioRoute(hash),{view,config,omit:-1})
  assert.deepEqual(studioRoute('#studio'),{})
  for(const s of ['#studio/2','#studio/1/evil',hash.replace('6840','6940'),hash.replace('/A/','/C/'),
    hash+'?x',hash.replace('/128/','/129/'),hash.replace('/26/','/28/'),hash.replace('0.01','1e4'),
    hash.replace('4294967295','4294967296'),hash.replace('/-1','/12'),hash+'x'.repeat(180)]){
    assert.equal(studioRoute(s),null)
  }
})

import {verifyPublic,lessonSteps,matchesVela} from '../docs/engine/readout-run.js'

test('The pinned 1.7B fixture reveals an exact-prompt win and a transfer failure',async()=>{
  const raw=readFileSync('docs/runs/vela.json','utf8')
  const pack=await verifyPublic(raw)
  assert.equal(await matchesVela(pack),true)
  assert.equal(await matchesVela({...pack,name:'My lesson'}),false)
  const run=new ReadoutRun(pack)
  assert.equal(pack.model.parameters,1711376384)
  assert.equal(pack.model.vocab,49152)
  assert.equal(run.B.basis,4)
  assert.deepEqual(run.trajectory[0].A,run.trajectory[0].B)
  const {A,B}=run.train(lessonSteps)
  assert.deepEqual([A,B].map(d=>['teach','test','guard','check'].map((key,i)=>
    d.metrics[key][i<2?'hits':'flips'])),[[12,8,4,4],[12,5,0,4]])
  const {a,b,width,rank}=factors(run.B,run.states.B.at(-1),run.config)
  const {vectors}=features(pack)
  for(const [id,row] of pack.rows.entries()){
    const z=Array.from({length:rank},(_,i)=>dot(vectors[id],a,i*width))
    const expected=row.scores.map((v,i)=>v+dot(z,b,pack.labels[i].id*rank))
    const detail=run.explain('B',lessonSteps,id)
    checkArray(expected,detail.logits,1e-9)
    close(detail.margin-detail.base,detail.contributions.reduce((s,t)=>s+t.value,0),1e-9)
    if(row.role==='guard')checkArray(row.scores,expected,1e-9)
    close(B.answers[id].rest+B.answers[id].probs.reduce((s,v)=>s+v,0),1,1e-12)
  }
  const view={id:7,side:'B',pass:18,steps:lessonSteps}
  const resumed=await openLesson(await saveLesson(run,view))
  assert.deepEqual(run.export('A',18,true),resumed.run.export('A',18,true))
  assert.deepEqual(run.train(65),resumed.run.train(65))
  await assert.rejects(()=>verifyPublic(raw.replace('Vela','Earth')),/verify/)
})


test('Channel sums and temporary mutes agree with directly deleting one dense matrix column',()=>{
  const {pack}=miniature()
  const run=new ReadoutRun(pack)
  const end=run.train(20)
  const before=structuredClone(run.states)
  for(const side of ['A','B']){
    const {a,b,width,rank}=factors(run[side],run.states[side][20],run.config)
    for(const id of [0,3,6,8])for(const index of [0,4,9]){
      const trace=channelTrace(run,{side,id,pass:20,channel:index})
      const row=pack.rows[id]
      const enabled=trace.h.slice()
      enabled[index]=0
      const z=Array.from({length:rank},(_,i)=>dot(enabled,a,i*width))
      const logits=row.scores.map((v,i)=>v+dot(z,b,pack.labels[i].id*rank))
      const partition=Math.log(logits.reduce((s,v)=>s+Math.exp(v),Math.exp(row.other)))
      close(trace.muted.goal,Math.exp(logits[trace.target]-partition))
      close(trace.muted.logit,logits[trace.target])
      close(trace.total,trace.parts.reduce((s,v)=>s+v,0))
      close(trace.actual.logit-trace.original,trace.total)
      close(trace.parts[index],trace.unit*trace.h[index])
      close(trace.actual.logit-trace.muted.logit,trace.parts[index])
      close(trace.actual.goal,end[side].answers[id].goal)
      trace.h.fill(0)
      trace.parts.fill(0)
      assert.ok(run.vectors[id].some(x=>x!==0))
    }
  }
  assert.deepEqual(run.states,before)
  assert.throws(()=>channelTrace(run,{side:'A',id:0,pass:20,channel:10}))
  const control=new ReadoutRun(pack)
  assert.deepEqual(run.train(21),control.train(21))
})

test('A model-size link holds the exact lesson, seed, branch and step fixed',async()=>{
  const options={targets:[2,0],rate:.125,rank:8,momentum:.8,seed:42}
  const view={side:'B',pass:23,steps:96,id:0}
  const text=readFileSync('docs/runs/lunar.json','utf8')
  const data=JSON.parse(readFileSync('results/lunar-features.json','utf8'))
  for(const size of [135,1700]){
    const link=studioHash(options,view,-1,size)
    assert.deepEqual(studioRoute(link),{badge:size,config:options,view,omit:-1})
    assert.deepEqual(studioRoute('#studio/lunar/'+size),{badge:size})
    assert.equal(studioRoute(link.replace('/B/0/','/B/9/')),null)
    assert.equal(studioRoute(link.replace('/20/','/24/')),null)
    const pack=await verifyPublic(text,size)
    const measured=data[size===135?'compact':'pretrained'].measured
    assert.deepEqual(pack.rows,measured.rows)
    assert.equal(pack.model.identity,measured.model.identity)
    const run=new ReadoutRun(pack)
    assert.deepEqual(run.config,options)
    assert.equal(run.view().steps,96)
    const {A,B}=run.train(96)
    assert.equal(A.metrics.teach.hits,2)
    assert.equal(B.metrics.teach.hits,2)
    const step=run.trajectory.find(t=>t.A.answers[0].top!==t.B.answers[0].top).pass
    assert.equal(step,size===135?11:22)
  }
  await assert.rejects(()=>verifyPublic(text,420))
  await assert.rejects(()=>verifyPublic(text.replace('Moon','Fake'),135))
  assert.equal(studioRoute('#studio/lunar/1355'),null)
})
