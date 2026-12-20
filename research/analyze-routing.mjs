// Recompute the prespecified contrast from the per-prompt observations.
// The uncertainty unit is one entire model seed, never one question.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile,writeFile } from 'node:fs/promises'
import { stream } from '../docs/engine/data.js'
import { Engine } from '../docs/engine/model.js'
import { alphabet,copyBanks,copying } from '../docs/lab/lessons.js'
import { checkProjection } from './verify-numbers.mjs'

const local=process.argv.includes('--local')
const record=process.argv.includes('--record')
const data=async path=>JSON.parse(await readFile(path,'utf8'))
const hash=raw=>createHash('sha256').update(raw).digest('hex')
const raw=await data((local||record)?'work/routing/trials.json':'results/routing.json')
const {protocol,sources,bank,runs}=raw
assert.equal(protocol,'c65ed0479d93e222cf30a7ac77e52b997169cdf1')
const inputs=['research/routing-plan.md','research/routing.mjs','docs/lab/lessons.js',
  'results/controls.json','results/transfer.json',
  ...['cpu','data','experiment','graph','model','microscope','routing'].map(n=>'docs/engine/'+n+'.js')]
assert.deepEqual(Object.keys(sources),inputs)
for(const file of inputs)assert.equal(hash(await readFile(file)),sources[file],file)
assert.equal(raw.key,hash(JSON.stringify({protocol,sources,bank})))
assert.deepEqual(runs.map(r=>r.seed),Array.from({length:12},(_,i)=>72001+i))

const {spec,texts}=copying()
const {vocab}=new Engine(spec,texts)
const excluded=new Set(['BEACHBE','BECAHBE','BEAHCBE'])
for(const r of Object.values(copyBanks()).flat()){
  excluded.add(r.prompt)
  excluded.add(r.alternate)
}
for(const r of (await data('results/controls.json')).tests)
  for(const x of [r.prompt,r.changed,r.control]) excluded.add(x)
for(const row of (await data('results/transfer.json')).bank) excluded.add(row.prompt)
assert.equal(bank.length,32)
for(const [i,{prompt,answer,source}] of bank.entries()){
  const n=5+Math.floor(i/8)%2
  assert.equal(prompt.length,n+source)
  assert.equal(new Set(prompt.slice(0,n)).size,n)
  assert.ok([...prompt].every(x=>alphabet.includes(x)))
  assert.ok(source>0 && source<n)
  assert.equal(prompt.slice(n),prompt.slice(0,source))
  assert.equal(answer,prompt[source])
  assert.equal(answer,alphabet[i%8])
  assert.ok(!excluded.has(prompt) && Object.values(texts).every(x=>!x.includes(prompt)))
  excluded.add(prompt)
}

const sum=xs=>xs.reduce((a,b)=>a+b,0)
const mean=xs=>sum(xs)/xs.length
const probability=v=>assert.ok(Number.isFinite(v) && v>=0 && v<=1)
function validate(s,target){
  probability(s.p)
  probability(s.confidence)
  assert.ok(Number.isInteger(s.top) && s.top>=0 && s.top<vocab.length)
  assert.ok(s.p<=s.confidence && s.confidence>=1/vocab.length-1e-12)
  if(s.top===target) assert.equal(s.p,s.confidence)
}
function describe(values){
  return {mean:mean(values),positive:values.filter(x=>x>0).length,
    negative:values.filter(x=>x<0).length,tied:values.filter(x=>x===0).length}
}

const perSeed=[]
const costs={trainingMs:0,selectionMs:0,testMs:0}
for(const {seed,upstream,downstream,calibration,checkpoints,timings} of runs){
  for(const k of Object.keys(costs)){
    assert.ok(Number.isFinite(timings[k]) && timings[k]>=0)
    costs[k]+=timings[k]
  }
  const items=copyBanks().calibration
  assert.equal(calibration.length,48)
  for(const [i,row] of calibration.entries()){
    assert.equal(row.prompt,items[i].prompt)
    assert.equal(row.source,items[i].source)
    for(const layer of [row.first,row.second]) {
      assert.equal(layer.length,2)
      layer.forEach(probability)
    }
  }
  for(const [id,layer] of [[upstream,'first'],[downstream,'second']]){
    const totals=[0,1].map(j=>sum(calibration.map(row=>row[layer][j])))
    assert.equal(id,totals.indexOf(Math.max(...totals)))
  }
  assert.deepEqual(checkpoints.map(s=>s.step),[160,640])
  for(const {step,hash,rows} of checkpoints) {
    assert.match(hash,/^[0-9a-f]{8}$/)
    assert.equal(rows.length,bank.length)
    const keys=['clean','muted','attention','values','both','otherAttention','otherValues','otherBoth']
    const outcomes=rows.map(({target,clean,muted,heads},i)=>{
      assert.equal(vocab[target],bank[i].answer)
      assert.equal(heads.length,2)
      for(const h of heads){
        probability(h.cleanAttention)
        probability(h.mutedAttention)
        assert.deepEqual(h.neither,muted)
        for(const v of [clean,muted,h.row,h.value,h.both])validate(v,target)
      }
      const chosen=heads[downstream],other=heads[1-downstream]
      return {target,clean,muted,attention:chosen.row,values:chosen.value,both:chosen.both,
        otherAttention:other.row,otherValues:other.value,otherBoth:other.both}
    })
    const result={seed,step,hash,upstream:upstream+1,downstream:downstream+1}
    for(const key of keys){
      result[key]=mean(outcomes.map(r=>r[key].p))
      result[key+'Correct']=outcomes.filter(r=>r[key].top===r.target).length
    }
    result.contrast=mean(outcomes.map(r=>r.attention.p-r.values.p))
    result.otherContrast=mean(outcomes.map(r=>r.otherAttention.p-r.otherValues.p))
    assert.ok(Math.abs(result.contrast-(result.attention-result.values))<1e-12)
    perSeed.push(result)
  }
}

function collect(step){
  const rows=perSeed.filter(r=>r.step===step)
  const result={step,count:rows.length,questions:rows.length*bank.length}
  for(const key of Object.keys(rows[0]).slice(5)){
    const obs=rows.map(r=>r[key])
    result[key]=key.endsWith('Correct')?sum(obs):mean(obs)
  }
  result.signs=describe(rows.map(r=>r.contrast))
  return result
}
const rng=stream(760033)
const test=perSeed.filter(r=>r.step===640)
const samples=Array.from({length:10000},()=>
  mean(test.map(()=>test[Math.floor(rng.next()*test.length)].contrast))).sort((a,b)=>a-b)
const primary={...describe(test.map(r=>r.contrast)),lower:samples[249],upper:samples[9749]}
const report={protocol,bank,calibration:48,questions:bank.length,seeds:test.length,early:collect(160),late:collect(640),primary,perSeed}
const header=Object.keys(perSeed[0])
const csv=[header.join(','),...perSeed.map(row=>header.map(k=>row[k]).join(','))].join('\n')+'\n'
if(process.argv.includes('--project')){
  assert.ok(!record && !local)
  await writeFile('docs/runs/routing.json',JSON.stringify(report)+'\n')
  await writeFile('results/routing.csv',csv)
} else if(record){
  await writeFile('results/routing.json',JSON.stringify(raw)+'\n',{flag:'wx'})
  await writeFile('docs/runs/routing.json',JSON.stringify(report)+'\n',{flag:'wx'})
  await writeFile('results/routing.csv',csv,{flag:'wx'})
} else if(!local)await checkProjection('routing',report,csv)
if(process.argv.includes('--compare')){
  assert.ok(local && !record)
  const released=await data('results/routing.json')
  let numeric=0,discrete=0,worst=0
  function compare(a,b){
    if(a && typeof a==='object'){
      assert.equal(Array.isArray(a),Array.isArray(b))
      assert.deepEqual(Object.keys(a).sort(),Object.keys(b).sort())
      for(const key of Object.keys(a))if(!['timings','device'].includes(key))compare(a[key],b[key])
    }else if(typeof a==='number' && !Number.isInteger(a)){
      assert.ok(Number.isFinite(b) && Math.abs(a-b)<1e-10)
      numeric++
      worst=Math.max(worst,Math.abs(a-b))
    }else{
      assert.equal(a,b)
      discrete++
    }
  }
  compare(released,raw)
  console.log('::notice::Routing comparison '+JSON.stringify({numeric,discrete,worst}))
}
console.log(JSON.stringify({primary,costs,early:report.early,late:report.late},null,2))
