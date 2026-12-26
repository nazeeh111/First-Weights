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
