// Fixed protocol. Collect all seeds, including the ones without a split.
import assert from 'node:assert/strict'
import {readFile,writeFile,mkdir} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import {cpus,arch,platform,totalmem} from 'node:os'
import {Laboratory} from '../docs/engine/branches.js'
import {save} from '../docs/engine/archive.js'
import {lastState,comparison,fingerprint} from '../docs/engine/experiment.js'
import {decisionScan,keepDecision} from '../docs/engine/decision.js'
import {copying} from '../docs/lab/lessons.js'

const protocol='325c493adae76b342805c58f242a64ae98a4d9ba'
const folder='work/decision'
const hash=data=>createHash('sha256').update(data).digest('hex')
const read=path=>readFile(path,'utf8')
const inputs=['research/decision-plan.md','research/decision.mjs','docs/lab/lessons.js',
  ...['cpu','graph','data','model','branches','experiment','decision','archive','verification'].map(f=>'docs/engine/'+f+'.js')]
const sources={}
for(const path of inputs) sources[path]=hash(await readFile(path))
const device={cpu:cpus()[0]?.model,node:process.version,GiB:Math.round(totalmem()/2**30),arch:arch(),os:platform()}
const key=hash(JSON.stringify({protocol,sources,device}))
const now=()=>performance.now()
const start=now()
const point=p=>({step:p.step,hash:p.hash,top:p.top,probs:p.probs})
const report=scan=>({baseline:point(scan.result),updates:scan.updates,
  rows:scan.rows.slice(-9).map(row=>({step:row.step,prior:row.prior,firstChange:row.firstChange,
    flipped:row.flipped,delta:row.delta,end:point(row.end)}))})

async function collect(seed) {
  const times={}
  const t0=now()
  const config={...copying(seed),updates:32}
  const e=new Laboratory(config)
  while(!e.done) await e.advance()
  const first=comparison(e.pair).first
  const eventStep=first==null?null:config.warmup+first
  const initial=await save(e)
  const opts=step=>({side:'B',step})
  const t1=now()
  times.trainingAndSave=t1-t0
  const scan=await decisionScan(e,opts(137))
  const t2=now()
  times.primary=t2-t1
  const event=eventStep==null?null:eventStep===137?scan:await decisionScan(e,opts(eventStep))
  const t3=now()
  times.additionalEvent=eventStep===137?0:t3-t2
  assert.ok(initial===await save(e),'Inspection changed state')
  const verified=[]
  // Stage each alternative as a real archive-capable child. Keep the original
  // comparison selected for the next intervention. All nine children coexist.
  for(const {step,end} of scan.rows){
    const child=await keepDecision(e,{...opts(137),change:step,expected:end.hash})
    const repaired=lastState(child.B)
    const answer=e.engine.probe(repaired,child.prompt)
    assert.equal(fingerprint(repaired),end.hash)
    assert.deepEqual(answer.probs,end.probs)
    assert.equal(answer.top,end.top)
    assert.deepEqual(lastState(child.A),await e.seek('B',9,0))
    verified.push(fingerprint(repaired))
    e.active=0
  }
  times.forkChecks=now()-t3
  return {seed,key,eventStep,archive:hash(initial),verified,fixed:report(scan),event:event&&report(event),times}
}

await mkdir(folder,{recursive:true})
const trials=[]
for(let seed=73001;seed<=73016;seed++){
  const file=folder+'/'+seed+'.json'
  let trial
  if(!process.argv.includes('--fresh')){
    try{trial=JSON.parse(await read(file))}
    catch(err){if(err.code!=='ENOENT') throw err}
    if(trial) assert.ok(trial.key===key && trial.seed===seed,'A different build created this trial. Run --fresh to rerun all seeds.')
  }
  if(!trial){
    trial=await collect(seed)
    await writeFile(file,JSON.stringify(trial)+'\n')
  }
  trials.push(trial)
  console.log('Checked',seed,'first disagreement',trial.eventStep??'none')
}
const record={protocol,sources,device,key,trials,wallMs:now()-start}
await writeFile(folder+'/trials.json',JSON.stringify(record)+'\n')
console.log('Retained',trials.length,'seeds and',trials.reduce((n,t)=>n+t.verified.length,0),'matched forks.')
