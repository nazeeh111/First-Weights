// Independent implementation of the readout ranking. Materialize the two
// gradient matrices, then take their inner product. The browser instead uses
// the product of two dot products, avoiding the width × vocabulary matrix.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdir,readFile,rename,writeFile } from 'node:fs/promises'
import { Engine,copyState,optimize,probabilities } from '../docs/engine/model.js'
import { fingerprint } from '../docs/engine/experiment.js'
import { ignoredLabel,stream,sampleBatch } from '../docs/engine/data.js'
import { alphabet,copyBanks,copying } from '../docs/lab/lessons.js'

const hash=bytes=>createHash('sha256').update(bytes).digest('hex')
const out='work/transfer'
const sources={}
for(const file of ['research/transfer-plan.md','research/transfer.mjs','results/controls.json','docs/lab/lessons.js',
  ...['cpu','data','experiment','graph','model'].map(k=>'docs/engine/'+k+'.js')]) sources[file]=hash(await readFile(file))
const cfg=copying()
const controls=JSON.parse(await readFile('results/controls.json','utf8'))
const excluded=new Set(['BEACHBE','BECAHBE','BEAHCBE'])
for(const row of Object.values(copyBanks()).flat()) {
  excluded.add(row.prompt)
  excluded.add(row.alternate)
}
for(const {prompt,changed,control} of controls.tests) [prompt,changed,control].forEach(s=>excluded.add(s))
const rng=stream(740011)
const choose=n=>Math.floor(rng.next()*n)
const bank=Array.from({length:32},(_,i)=>{
  const size=5+Math.floor(i/8)%2, answer=alphabet[i%8]
  for(let attempt=0;attempt<10000;attempt++){
    const letters=[...alphabet]
    const word=Array.from({length:size},()=>letters.splice(choose(letters.length),1)[0]).join('')
    const repeated=1+choose(size-1)
    const prompt=word+word.slice(0,repeated)
    if(word[repeated]!==answer || excluded.has(prompt) || cfg.texts.train.includes(prompt) ||
      cfg.texts.validation.includes(prompt)) continue
    excluded.add(prompt)
    return {prompt,answer}
  }
  throw Error('Could not construct the disjoint bank')
})
function signal(plan,a,logits,i,target) {
  const v=plan.vocab,d=plan.spec.width
  const hidden=a.slice(plan.last+i*d,plan.last+(i+1)*d)
  const p=probabilities(logits.slice(i*v,(i+1)*v))
  const residual=p.map((x,j)=>x-Number(j===target))
  const gradient=Array.from(hidden,h=>residual.map(x=>x*h)).flat()
  return {gradient,residual,target,loss:-Math.log(p[target])}
}
const similarity=(a,b)=>Math.abs(a.reduce((s,x,i)=>s+x*b[i],0))
const max=xs=>xs.indexOf(Math.max(...xs))

async function evaluate(engine,old,state) {
  const start=performance.now()
  const step=state.step,draw=stream(engine.spec.seed*1000+step)
  const prev=copyState(old),saved=copyState(state)
  const batch=sampleBatch(engine.spec,engine.data.training,old.rng)
  const compute=y=>engine.cpu(old.w,batch.x,y,true)
  const apply=r=>optimize(old,r,batch,cfg.rateB,engine.plan.weights.tensors).state
  const base=compute(batch.y)
  assert.deepEqual(apply(base),state)
  const examples=Array.from(batch.y,(target,i)=>signal(engine.plan,base.a,base.logits,i,target))
  const surprise=max(examples.map(x=>x.loss))
  const plans=bank.map(({prompt,answer})=>{
    const ids=engine.data.encode(prompt),target=engine.vocab.indexOf(answer)
    const run=engine.forward(old,ids)
    const h=run.a.slice(run.plan.last+(ids.length-1)*engine.spec.width,run.plan.last+ids.length*engine.spec.width)
    const residual=run.probs.map((p,j)=>p-Number(j===target))
    const g=Array.from(h,v=>residual.map(d=>v*d)).flat()
    const alignment=examples.map(r=>similarity(r.gradient,g))
    const output=examples.map(r=>similarity(r.residual,residual))
    const particular=examples.map((_,i)=>i).filter(i=>batch.y[i]===target)
    const sample=draw.next()
    const same=particular.length?particular[Math.floor(sample*particular.length)]:Math.floor(sample*examples.length)
    const uniform=Math.floor(draw.next()*examples.length)
    const choices={aligned:max(alignment),surprise,residual:max(output),same,uniform}
    return {choices,target,ids}
  })
  const selectionMs=performance.now()-start
  const states=new Map()
  function counterfactual(i) {
    if(!states.has(i)) {
      const y=batch.y.slice()
      y[i]=ignoredLabel
      const alternate=apply(compute(y))
      assert.equal(alternate.rng,state.rng)
      states.set(i,alternate)
    }
    return states.get(i)
  }
  const results=plans.map(({choices,target,ids})=>{
    const score=model=>{
      const {probs,top}=engine.forward(model,ids)
      return {top,p:probs[target],confidence:probs[top]}
    }
    const outcomes={}
    for(const i of new Set(Object.values(choices))) outcomes[i]=score(counterfactual(i))
    return {target,full:score(state),choices,outcomes}
  })
  assert.deepEqual(old,prev)
  assert.deepEqual(state,saved)
  const alternatives=Object.fromEntries([...states].map(([i,s])=>[i,fingerprint(s)]))
  return {step,before:fingerprint(old),full:fingerprint(state),offsets:batch.offsets,targets:[...batch.y],
    alternatives,results,selectionMs,interventionMs:performance.now()-start-selectionMs}
}

async function train(seed) {
  const start=performance.now(),path=copying(seed)
  assert.equal(path.initialRate,path.rateB)
  const engine=new Engine(path.spec,path.texts)
  let state=engine.start()
  const samples=[]
  while(state.step<512) {
    const old=state
    state=(await engine.step(old,path.rateB)).state
    if([160,512].includes(state.step)) samples.push(await evaluate(engine,old,state))
  }
  return {seed,samples,totalMs:performance.now()-start}
}
const key=hash(JSON.stringify({bank,sources}))
const rows=[]
await mkdir(out,{recursive:true})
for(let seed=71001;seed<=71012;seed++) {
  const dest=out+'/'+seed+'.json'
  let cache
  if (!process.argv.includes('--fresh')) {
    try {cache=JSON.parse(await readFile(dest,'utf8'))}
    catch(err){if(err.code!=='ENOENT')throw err}
  }
  const run=cache?.key===key?cache.run:await train(seed)
  assert.equal(run.seed,seed)
  await writeFile(dest+'.tmp',JSON.stringify({key,run}))
  await rename(dest+'.tmp',dest)
  rows.push(run)
  console.log(seed,Math.round(run.totalMs),'ms')
}
const result={protocol:'a36943c0f07a9e4f26b0675e31a0466ea3a289f3',key,sources,bank,
  device:{arch:process.arch,platform:process.platform,node:process.version},rows}
const raw=JSON.stringify(result)+'\n'
await writeFile(out+'/trials.json',raw)
if(process.argv.includes('--record')) await writeFile('results/transfer.json',raw)
