// Run the prespecified upstream mute and downstream factor restorations.
// Each seed is an independent, restartable unit. Use --fresh to bypass caches.
import assert from 'node:assert/strict'
import { mkdir,readFile,writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import os from 'node:os'
import { Engine,copyState } from '../docs/engine/model.js'
import { stream } from '../docs/engine/data.js'
import { fingerprint } from '../docs/engine/experiment.js'
import { routingTest } from '../docs/engine/routing.js'
import { alphabet,copyBanks,copying } from '../docs/lab/lessons.js'

const protocol='c65ed0479d93e222cf30a7ac77e52b997169cdf1'
const hash=raw=>createHash('sha256').update(raw).digest('hex')
const read=async path=>JSON.parse(await readFile(path,'utf8'))
const sources={}
for(const path of ['research/routing-plan.md','research/routing.mjs','docs/lab/lessons.js',
    'results/controls.json','results/transfer.json',
    ...['cpu','data','experiment','graph','model','microscope','routing'].map(key=>'docs/engine/'+key+'.js')]){
  sources[path]=hash(await readFile(path))
}

const exclude=new Set(['BEACHBE','BECAHBE','BEAHCBE'])
for(const r of Object.values(copyBanks()).flat()){
  exclude.add(r.prompt)
  if (r.alternate) exclude.add(r.alternate)
}
for(const r of (await read('results/controls.json')).tests)
  for(const x of [r.prompt,r.changed,r.control]) exclude.add(x)
for(const r of (await read('results/transfer.json')).bank) exclude.add(r.prompt)

const cfg=copying()
const rng=stream(760031)
const draw=bound=>Math.floor(rng.next()*bound)
const bank=Array.from({length:32},(_,i)=>{
  const size=5+Math.floor(i/8)%2,answer=alphabet[i%8]
  for(let tries=0;tries<10000;tries++){
    const available=[...alphabet]
    const word=Array.from({length:size},()=>available.splice(draw(available.length),1)[0]).join('')
    const source=1+draw(size-1)
    const prompt=word+word.slice(0,source)
    if(word[source]!==answer || exclude.has(prompt) || Object.values(cfg.texts).some(x=>x.includes(prompt))) continue
    exclude.add(prompt)
    return {prompt,source,answer}
  }
  throw Error('Could not complete the new question bank.')
})

function calibrate(engine,state) {
  const raw=copyBanks().calibration.map(({prompt,source,key})=>{
    const {plan,a}=engine.forward(state,engine.data.encode(prompt))
    const score=(layer,head,q,k)=>a[plan.attention[layer].scores+(head*plan.time+q)*plan.time+k]
    return {prompt,source,first:[0,1].map(h=>score(0,h,source,key)),second:[0,1].map(h=>score(1,h,prompt.length-1,source))}
  })
  const pick=layer=>Number(raw.reduce((n,r)=>n+r[layer][1],0)>raw.reduce((n,r)=>n+r[layer][0],0))
  return {upstream:pick('first'),downstream:pick('second'),raw}
}

function snapshot(engine,state,upstream) {
  const before=copyState(state)
  const rows=bank.map(({prompt,source,answer})=>{
    const target=engine.vocab.indexOf(answer)
    const {clean,muted,choices}=routingTest(engine,state,prompt,source,upstream,target)
    return {target,clean,muted,heads:choices.map(head=>{
      const h={cleanAttention:head.originalRow[source],mutedAttention:head.mutedRow[source]}
      for (const key of ['neither','row','value','both']) {
        const {p,top,confidence}=head[key]
        h[key]={p,top,confidence}
      }
      assert.deepEqual(h.neither,muted)
      return h
    })}
  })
  assert.deepEqual(state,before)
  return {step:state.step,hash:fingerprint(state),rows}
}

async function train(seed) {
  const begin=performance.now()
  const {spec,texts,rateB,initialRate,updates,warmup}=copying(seed)
  assert.equal(rateB,initialRate)
  const engine=new Engine(spec,texts)
  let state=engine.start()
  const saved=[]
  for(let step=1;step<=warmup+updates;step++){
    state=(await engine.step(state,rateB)).state
    if (step===160 || step===640) saved.push(copyState(state))
  }
  const trained=performance.now()
  const {upstream,downstream,raw}=calibrate(engine,state)
  const measured=performance.now()
  const checkpoints=saved.map(s=>snapshot(engine,s,upstream))
  return {seed,upstream,downstream,calibration:raw,checkpoints,
    timings:{trainingMs:trained-begin,selectionMs:measured-trained,testMs:performance.now()-measured}}
}

const key=hash(JSON.stringify({protocol,sources,bank}))
const fresh=process.argv.includes('--fresh')
const base='work/routing', cache=base+'/'+key.slice(0,16)
await mkdir(cache,{recursive:true})
const runs=[]
const device={cpu:os.cpus()[0]?.model,arch:os.arch(),os:os.platform(),node:process.version}
for(let seed=72001;seed<=72012;seed++){
  const dest=cache+'/'+seed+'.json'
  let row=null
  if(!fresh) {
    try {
      const check=await read(dest)
      assert.equal(check.key,key)
      assert.equal(check.run.seed,seed)
      if (check.device.arch===device.arch && check.device.node===device.node && check.device.cpu===device.cpu) row=check.run
    } catch(err){if(err.code!=='ENOENT') throw err}
  }
  const run=row??await train(seed)
  if(!row) await writeFile(dest,JSON.stringify({key,run,device})+'\n')
  runs.push(run)
  console.log(row?'Reused':'Measured',seed,runs.length,'/ 12',Math.round(run.timings.trainingMs)+' ms training')
}
const result=JSON.stringify({protocol,key,sources,device,bank,runs})+'\n'
await writeFile(base+'/trials.json',result)
if (process.argv.includes('--record')) await writeFile('results/routing.json',result)
