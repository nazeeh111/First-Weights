import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFile,writeFile} from 'node:fs/promises'
import {methods} from '../docs/engine/guards.js'

const root=process.argv.includes('--local')?'work/vela-study/':'results/vela/'
const read=async path=>JSON.parse(await readFile(path,'utf8'))
const raw=await read(root+'results.json')
const pack=await read('docs/runs/vela.json')
const extra=await read('docs/runs/velaextra.json')
const prompts=[...pack.rows,...extra.rows]
for(const [file,sha] of Object.entries(raw.sources)){
  assert.equal(createHash('sha256').update(await readFile(file)).digest('hex'),sha,file)
}
assert.deepEqual(raw.settings,{rank:8,rate:.3,momentum:.8})
assert.equal(raw.steps,64)
assert.deepEqual(raw.methods,methods)
assert.deepEqual(raw.lessons,[[6,7,3,5],[2,5,8,3],[7,1,6,0],[8,3,0,2]])
assert.deepEqual(raw.trials.map(t=>t.seed),Array.from({length:16},(_,i)=>31001+i))
assert.equal(raw.prompts.length,60)
for(const [i,p] of raw.prompts.entries()){
  const row=prompts[i]
  const winner=row.scores.map((s,j)=>[pack.labels[j].id,s]).concat([[row.top[0].id,row.top[0].score]])
    .sort((a,b)=>b[1]-a[1]||a[0]-b[0])[0]
  assert.equal(p.original[0],winner[0])
  assert.ok(Math.abs(Math.exp(winner[1])/(Math.exp(row.other)+row.scores.reduce((s,z)=>s+Math.exp(z),0))-p.original[1])<1e-9)
  assert.deepEqual([p.prompt,p.subject,p.role,p.fresh],[row.prompt,row.subject,row.role,i>=28])
}

const mean=a=>a.reduce((s,v)=>s+v,0)/a.length
function evaluate(o){
  assert.equal(o.answers.length,prompts.length)
  const scored=o.answers.map(([id,p,goal,loss,tv],i)=>{
    const row=raw.prompts[i]
    const target=pack.labels[raw.lessons[o.lesson][row.subject]].id
    assert.ok(Number.isSafeInteger(id)&&id>=0&&id<pack.model.vocab&&p>=0&&p<=1+1e-12&&goal>=0&&goal<=p+1e-12)
    assert.ok(Number.isFinite(loss)&&loss>=-1e-9&&Math.abs(Math.exp(-loss)-goal)<1e-10)
    assert.ok(Number.isFinite(tv)&&tv>=0&&tv<=1+1e-10)
    return {tv,loss,goal,hit:Number(id===target),flip:Number(id!==row.original[0])}
  })
  const group=(role,fresh=false)=>scored.filter((_,i)=>raw.prompts[i].role===role&&raw.prompts[i].fresh===fresh)
  const avg=(samples,field)=>mean(samples.map(x=>x[field]))
  const earth=group('check',true),vela=group('test',true)
  const result={earthTV:avg(earth,'tv'),earthFlips:avg(earth,'flip'),velaHits:avg(vela,'hit'),velaNLL:avg(vela,'loss'),
    practice:avg(group('teach'),'hit'),maxGuard:Math.max(...group('guard').map(r=>r.tv)),
    pilotTV:avg(group('check'),'tv'),pilotFlips:avg(group('check'),'flip')}
  if(o.method!=='free')assert.ok(result.maxGuard<1e-8)
  if(o.method==='eight')assert.ok(result.pilotTV<1e-8)
  return result
}
const results=new Map(),failures=[]
let cpu=0,wall=0,count=0
for(const t of raw.trials){
  assert.equal(t.observations.length,24)
  for(const [i,o] of t.observations.entries()){
    assert.equal(o.lesson,Math.floor(i/6))
    assert.equal(o.method,methods[i%6])
    assert.ok(o.cpuMs>=0&&o.wallMs>=0)
    cpu+=o.cpuMs
    wall+=o.wallMs
    count++
    if(o.failure)failures.push({seed:t.seed,lesson:o.lesson,method:o.method,reason:o.failure})
    else results.set([t.seed,o.lesson,o.method].join('/'),evaluate(o))
  }
}
const metrics=Object.keys(results.values().next().value)
const estimates={}
const contrasts=[['eight','protected'],['fixed','free'],['protected','fixed'],['parallel','control'],['protected','free']]
for(const [a,b] of [...methods.map(k=>[k]),...contrasts]){
  const label=[a,b].filter(Boolean).join(' minus ')
  const row=estimates[label]={}
  for(const field of metrics){
    const seeds=[], seedIds=[]
    for(const {seed} of raw.trials){
      const subset=[]
      for(let j=0;j<4;j++){
        const at=k=>results.get([seed,j,k].join('/'))?.[field]
        if(at(a)!=null&&(!b||at(b)!=null))subset.push(at(a)-(b?at(b):0))
      }
      if(subset.length===4){seeds.push(mean(subset));seedIds.push(seed)}
    }
    const m=mean(seeds), n=seeds.length
    const half=n===16?2.13145*Math.sqrt(seeds.reduce((s,v)=>s+(v-m)**2,0)/(n-1)/n):null
    row[field]={mean:m,interval:half==null?null:[m-half,m+half],n,seedIds,seeds}
  }
}
const summary={seeds:raw.trials.length,lessons:4,updates:64,attempted:count,failures,estimates,cpuMs:cpu,wallMs:wall}
const reference=await (async()=>{
  if(process.argv.includes('--write')){
    assert.equal(root,'work/vela-study/')
    await writeFile(root+'summary.json',JSON.stringify(summary)+'\n')
  }else{
    const record=await read('results/vela/summary.json')
    if(!process.argv.includes('--compare'))assert.deepEqual(summary,record)
    else{
      const original=await read('results/vela/results.json')
      for(const [i,t] of raw.trials.entries())for(const [j,o] of t.observations.entries()){
        const expected=original.trials[i].observations[j]
        assert.equal(o.failure,expected.failure)
        if(o.failure)continue
        for(const [k,row] of o.answers.entries())row.forEach((v,l)=>assert.ok(
          Math.abs(v-expected.answers[k][l])<1e-7,`Drift ${t.seed}/${o.method}/${o.lesson}/${k}/${l}`))
      }
    }
  }
  return summary
})()
for(const [label,row] of Object.entries(estimates)){
  console.log(label,...metrics.map(field=>row[field].mean.toFixed(5)))
}
console.log('::notice::Vela transfer '+JSON.stringify({trials:reference.attempted,failures:failures.length,
  prompts:prompts.length,novel:32,cpuMs:cpu,wallMs:wall,paired:estimates['eight minus protected'].earthTV.n}))
