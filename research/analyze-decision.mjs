// Recalculate from the saved per-position probability vectors. Never count
// nine interventions from one training seed as nine independent samples.
import assert from 'node:assert/strict'
import { readFile, writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { stream } from '../docs/engine/data.js'
import { checkProjection, verifyNumbers } from './verify-numbers.mjs'

const record=process.argv.includes('--record')
const local=process.argv.includes('--local')
const compare=process.argv.includes('--compare')
assert.ok(!compare || local && !record)
const hash=bytes=>createHash('sha256').update(bytes).digest('hex')
const load=async file=>JSON.parse(await readFile(file,'utf8'))
const protocol='325c493adae76b342805c58f242a64ae98a4d9ba'
const inputs=['research/decision-plan.md','research/decision.mjs','docs/lab/lessons.js',
  ...['cpu','graph','data','model','branches','experiment','decision','archive','verification'].map(f=>'docs/engine/'+f+'.js')]
const raw=await load(local||record?'work/decision/trials.json':'results/decision.json')
const index=Array.from({length:16},(_,i)=>73001+i)
const hash8=value=>assert.match(value,/^[0-9a-f]{8}$/)
const close=(actual,expected)=>assert.ok(Number.isFinite(actual) && Math.abs(actual-expected)<1e-12)
const sum=a=>a.reduce((v,x)=>v+x,0)
const mean=a=>sum(a)/a.length

function point(p,step) {
  assert.equal(p.step,step)
  hash8(p.hash)
  assert.equal(p.probs.length,10)
  assert.ok(p.probs.every(v=>v>=0 && v<=1))
  close(sum(p.probs),1)
  assert.equal(p.top,p.probs.indexOf(Math.max(...p.probs)))
}
function scan(result,step) {
  const {baseline,updates,rows}=result
  point(baseline,step)
  const n=Math.min(16,step-128)
  assert.equal(updates,n+n*(n+1)/2)
  assert.equal(rows.length,Math.min(n,9))
  for(const [k,r] of rows.entries()) {
    hash8(r.prior)
    assert.equal(r.step,step+1-rows.length+k)
    point(r.end,step)
    assert.equal(r.flipped,r.end.top!==baseline.top)
    if(r.flipped)assert.notEqual(r.firstChange,null)
    if(r.firstChange!=null)assert.ok(Number.isInteger(r.firstChange) && r.firstChange>=r.step && r.firstChange<=step)
    if(r.firstChange===step)assert.ok(r.flipped)
    close(r.delta,r.end.probs[baseline.top]-baseline.probs[baseline.top])
  }
}
async function validate({protocol:pin,sources,device,trials,key,wallMs}) {
  assert.equal(pin,protocol)
  assert.deepEqual(Object.keys(sources),inputs)
  for(const file of inputs)assert.equal(hash(await readFile(file)),sources[file],file)
  assert.equal(key,hash(JSON.stringify({protocol,sources,device})))
  assert.deepEqual(trials.map(t=>t.seed),index)
  assert.ok(Number.isFinite(wallMs) && wallMs>0)
  for(const t of trials) {
    assert.equal(t.key,key)
    assert.match(t.archive,/^[0-9a-f]{64}$/)
    scan(t.fixed,137)
    assert.deepEqual(t.verified,t.fixed.rows.map(r=>r.end.hash))
    if(t.eventStep==null)assert.equal(t.event,null)
    else {
      assert.ok(Number.isInteger(t.eventStep) && t.eventStep>128 && t.eventStep<=160)
      scan(t.event,t.eventStep)
      if(t.eventStep===137)assert.deepEqual(t.fixed,t.event)
    }
    assert.deepEqual(Object.keys(t.times),['trainingAndSave','primary','additionalEvent','forkChecks'])
    assert.ok(Object.values(t.times).every(n=>Number.isFinite(n) && n>=0))
  }
}
await validate(raw)
const {trials}=raw
function interval(values) {
  const random=stream(731137)
  const boot=Array.from({length:10000},()=>mean(values.map(()=>values[Math.floor(random.next()*values.length)])))
  boot.sort((a,b)=>a-b)
  return [boot[249],boot[9749]]
}
function position(t) {
  const winner=t.baseline.top
  return t.rows.map(({end})=>100*(end.probs[winner]-t.baseline.probs[winner]))
}
function row(t,field) {
  const data=t[field]
  const differences=position(data)
  assert.equal(differences.length,9)
  const first=mean(differences.slice(0,3).map(Math.abs))
  const last=mean(differences.slice(-3).map(Math.abs))
  return {seed:t.seed,step:data.baseline.step,first,last,contrast:last-first,
    flips:data.rows.filter(r=>r.flipped).map(r=>r.step),differences}
}
function analyze(trials,field) {
  const rows=trials.map(t=>row(t,field))
  const differences=rows.map(r=>r.contrast)
  return {seeds:rows.length,early:mean(rows.map(r=>r.first)),late:mean(rows.map(r=>r.last)),
    difference:mean(differences),interval:interval(differences),
    positive:differences.filter(x=>x>0).length,negative:differences.filter(x=>x<0).length,
    equal: differences.filter(x=>x===0).length,
    flips:sum(rows.map(r=>r.flips.length)),any:rows.filter(r=>r.flips.length).length,
    byPosition:Array.from({length:9},(_,i)=>({
      offset:i-8,meanAbsolute:mean(rows.map(r=>Math.abs(r.differences[i]))),
      reversals:sum(trials.map(t=>Number(t[field].rows[i].flipped)))
    })),rows}
}
const events=trials.filter(t=>t.eventStep!=null)
const eligible=events.filter(t=>t.eventStep>=137)
const excluded=trials.filter(t=>t.eventStep==null||t.eventStep<137).map(({eventStep,seed})=>({
  seed,eventStep,reason:eventStep==null?'No disagreement by 160':'Fewer than nine updates since the fork'}))
const primary=analyze(trials,'fixed')
const selected=analyze(eligible,'event')
const last=events.filter(t=>t.event.rows.at(-1).flipped).map(t=>t.seed)
const timeMs=Object.fromEntries(Object.keys(trials[0].times).map(k=>[k,sum(trials.map(t=>t.times[k]))]))
const costs={timeMs,wallMs:raw.wallMs,device:raw.device,trainingUpdates:trials.length*(128+64),
  primaryUpdates:sum(trials.map(t=>t.fixed.updates)),
  additionalEventUpdates:sum(events.map(t=>t.eventStep===137?0:t.event.updates)),
  verifiedForks:sum(trials.map(t=>t.verified.length))}
const report={protocol,primary,selected,excluded,firstDisagreements:events.length,last,costs}
const rows=[['endpoint','seed','step','change','winner_id','original_p','changed_id','changed_p_original_winner',
  'delta_pp','absolute_pp','flipped','first_changed','control_state','changed_state']]
for(const field of ['fixed','event'])for(const t of trials){
  const test=t[field]
  if(!test)continue
  const {top,step,probs,hash}=test.baseline
  for(const r of test.rows){
    const delta=100*(r.end.probs[top]-probs[top])
    rows.push([field,t.seed,step,r.step,top,probs[top],r.end.top,r.end.probs[top],delta,Math.abs(delta),
      Number(r.flipped),r.firstChange,hash,r.end.hash])
  }
}
const csv=rows.map(r=>r.join(',')).join('\n')+'\n'
if(record) {
  for(const [path,content] of [
    ['results/decision.json',JSON.stringify(raw)+'\n'],
    ['docs/runs/decision.json',JSON.stringify(report)+'\n'],
    ['results/decision.csv',csv]
  ])await writeFile(path,content,{flag:'wx'})
} else if(!local)await checkProjection('decision',report,csv)
if(compare) {
  const released=await load('results/decision.json')
  await validate(released)
  const observations=obj=>obj.trials.map(({seed,verified,eventStep,fixed,event})=>({seed,verified,eventStep,fixed,event}))
  const metrics=verifyNumbers(observations(raw),observations(released),'decision')
  const sameArchives=sum(trials.map((t,k)=>Number(t.archive===released.trials[k].archive)))
  console.log('::notice::Decision comparison '+JSON.stringify({...metrics,seeds:trials.length,verifiedForks:costs.verifiedForks,sameArchives}))
}
const concise=({rows,byPosition,...summary})=>summary
console.log(JSON.stringify({primary:concise(primary),selected:concise(selected),
  reversals:primary.byPosition.map(r=>r.reversals),last,costs},null,2))
