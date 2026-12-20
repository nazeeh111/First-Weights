// Check all selections and reconstruct the paired estimates from token probabilities.
import assert from 'node:assert/strict'
import { readFile,writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { alphabet,copyBanks,copying,expectedFor } from '../docs/lab/lessons.js'
import { stream,sampleBatch } from '../docs/engine/data.js'
import { Engine } from '../docs/engine/model.js'

const hash=x=>createHash('sha256').update(x).digest('hex')
const read=async p=>JSON.parse(await readFile(p,'utf8'))
const local=process.argv.includes('--local')
const raw=await read(local?'work/transfer/trials.json':'results/transfer.json')
const { bank,sources }=raw
assert.equal(raw.protocol,'a36943c0f07a9e4f26b0675e31a0466ea3a289f3')
assert.equal(raw.key,hash(JSON.stringify({bank,sources})))
for(const file of ['research/transfer-plan.md','research/transfer.mjs','results/controls.json','docs/lab/lessons.js',
  ...['cpu','data','experiment','graph','model'].map(k=>'docs/engine/'+k+'.js')]) {
  assert.equal(hash(await readFile(file)),sources[file])
}
assert.deepEqual(raw.rows.map(t=>t.seed),Array.from({length:12},(_,i)=>71001+i))
const exclude=new Set(['BEACHBE','BECAHBE','BEAHCBE'])
for(const {prompt,alternate} of Object.values(copyBanks()).flat()) [prompt,alternate].forEach(s=>exclude.add(s))
for(const {prompt,changed,control} of (await read('results/controls.json')).tests)
  [prompt,changed,control].forEach(s=>exclude.add(s))
const texts=copying().texts
assert.equal(bank.length,32)
for (const [i,{prompt,answer}] of bank.entries()){
  assert.equal(answer,alphabet[i%8])
  const result=expectedFor('copy',prompt)
  assert.equal(result.answer,answer)
  assert.equal(result.size,5+Math.floor(i/8)%2)
  assert.ok(!exclude.has(prompt) && !texts.train.includes(prompt) && !texts.validation.includes(prompt))
  exclude.add(prompt)
}
const methods=['aligned','surprise','residual','same','uniform']
const mean=v=>v.reduce((x,y)=>x+y,0)/v.length
const valid=r=>{
  assert.ok(r.p>0 && r.p<=r.confidence && r.confidence<=1)
  assert.ok(Number.isInteger(r.top) && r.top>=0 && r.top<10)
}
const digest=s=>assert.match(s,/^[0-9a-f]{8}$/)
const stats=rows=>{
  const random=stream(40272)
  const b=Array.from({length:10000},()=>mean(rows.map(()=>rows[Math.floor(random.next()*rows.length)])))
  b.sort((a,b)=>a-b)
  return {mean:mean(rows),low:b[250],high:b[9750],wins:rows.filter(v=>v>0).length,ties:rows.filter(v=>v===0).length}
}
const perSeed=[]
let totalMs=0,selectionMs=0,interventionMs=0,unique=0
for (const {seed,samples,totalMs:elapsed} of raw.rows) {
  assert.deepEqual(samples.map(s=>s.step),[160,512])
  const config=copying(seed),engine=new Engine(config.spec,config.texts)
  let current=engine.start().rng,step=0
  totalMs+=elapsed
  for(const s of samples) {
    selectionMs+=s.selectionMs
    interventionMs+=s.interventionMs
    let batch
    while(step<s.step){
      batch=sampleBatch(engine.spec,engine.data.training,current)
      current=batch.rng
      step++
    }
    assert.deepEqual(batch.offsets,s.offsets)
    assert.deepEqual([...batch.y],s.targets)
    assert.equal(s.results.length,bank.length)
    digest(s.before)
    digest(s.full)
    const used=new Set(),random=stream(seed*1000+s.step)
    const values=Object.fromEntries(methods.map(key=>[key,[]]))
    const flips=Object.fromEntries(methods.map(key=>[key,0]))
    let correct=0
    for(const [j,r] of s.results.entries()) {
      assert.equal(engine.vocab[r.target],bank[j].answer)
      assert.equal(r.choices.surprise,s.results[0].choices.surprise)
      valid(r.full)
      correct+=Number(r.full.top===r.target)
      const matches=s.targets.flatMap((y,i)=>y===r.target?[i]:[])
      const draw=random.next()
      assert.equal(r.choices.same,matches.length?matches[Math.floor(draw*matches.length)]:Math.floor(draw*96))
      assert.equal(r.choices.uniform,Math.floor(random.next()*96))
      assert.deepEqual(Object.keys(r.choices),methods)
      assert.equal(Object.keys(r.outcomes).length,new Set(Object.values(r.choices)).size)
      for(const method of methods){
        const i=r.choices[method]
        assert.ok(Number.isInteger(i) && i>=0 && i<96)
        used.add(i)
        const q=r.outcomes[i]
        valid(q)
        digest(s.alternatives[i])
        values[method].push(Math.abs(Math.log(q.p)-Math.log(r.full.p)))
        flips[method]+=Number(q.top!==r.full.top)
      }
    }
    assert.equal(Object.keys(s.alternatives).length,used.size)
    unique+=used.size
    const effects=Object.fromEntries(methods.map(k=>[k,mean(values[k])]))
    perSeed.push({seed,step,correct,...effects,contrast:effects.aligned-effects.surprise,
      ...Object.fromEntries(methods.map(k=>[k+'Flips',flips[k]]))})
  }
}
const estimates=[160,512].map(step=>{
  const rows=perSeed.filter(r=>r.step===step)
  return {step,accuracy:mean(rows.map(r=>r.correct/32)),methods:methods.map(name=>({name,
    absolute:mean(rows.map(r=>r[name])),flips:rows.reduce((sum,r)=>sum+r[name+'Flips'],0),
    difference:stats(rows.map(r=>r.aligned-r[name]))}))}
})
const report={estimates,perSeed,unique,totalMs,selectionMs,interventionMs}
const csv=[Object.keys(perSeed[0]),...perSeed.map(r=>Object.values(r))].map(row=>row.join(',')).join('\n')+'\n'
if(process.argv.includes('--record')){
  assert.ok(!local)
  await writeFile('docs/runs/transfer.json',JSON.stringify(report)+'\n')
  await writeFile('results/transfer.csv',csv)
} else if(!local) {
  assert.deepEqual(await read('docs/runs/transfer.json'),report)
  assert.equal(await readFile('results/transfer.csv','utf8'),csv)
}
console.log(JSON.stringify({estimates,unique,totalMs,selectionMs,interventionMs},null,1))
if(process.argv.includes('--compare')){
  const previous=await read('results/transfer.json'),fresh=await read('work/transfer/trials.json')
  let numeric=0,discrete=0,worst=0
  function compare(a,b){
    if(a!==null && typeof a==='object'){
      assert.deepEqual(Object.keys(a).sort(),Object.keys(b).sort())
      for(const key of Object.keys(a)) if(!['selectionMs','interventionMs','totalMs','device'].includes(key))
        compare(a[key],b[key])
    }else if(typeof a==='number' && !Number.isInteger(a)){
      assert.ok(Math.abs(a-b)<1e-10)
      numeric++
      worst=Math.max(worst,Math.abs(a-b))
    }else{
      assert.equal(a,b)
      discrete++
    }
  }
  compare(previous,fresh)
  console.log('::notice::Transfer comparison '+JSON.stringify({numeric,discrete,worst}))
}
