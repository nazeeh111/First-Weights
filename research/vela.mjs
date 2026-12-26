import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFile,writeFile,mkdir} from 'node:fs/promises'
import {arch,cpus,platform,totalmem} from 'node:os'
import {guardPlans,guardTrial,methods} from '../docs/engine/guards.js'
import {recipeFor} from '../docs/engine/readout.js'
import {verifyPublic} from '../docs/engine/readout-run.js'

const lessons=[[6,7,3,5],[2,5,8,3],[7,1,6,0],[8,3,0,2]]
const settings={rank:8,rate:.3,momentum:.8},steps=64
const time=performance.now()
const read=path=>readFile(path,'utf8')
const hash=async path=>createHash('sha256').update(await read(path)).digest('hex')
const plan='research/vela-protocol.md'
const base='docs/runs/vela.json', other='docs/runs/velaextra.json'
const pack=await verifyPublic(await read(base))
const extra=JSON.parse(await read(other))
const description=await read(plan)
const frames=description.split('\n').filter(s=>s.startsWith('- ')&&s.includes('SUBJECT')).map(s=>s.slice(2))
assert.equal(frames.length,4)
assert.deepEqual(extra.rows.map(r=>r.prompt),pack.subjects.flatMap(({name})=>['Vela','Earth'].flatMap(planet=>
  frames.map(f=>f.replace('WORLD',planet).replace('SUBJECT',name)))))
const links=[plan,base,other,'docs/engine/guards.js','docs/engine/readout.js']
const sources=Object.fromEntries(await Promise.all(links.map(async key=>[key,await hash(key)])))
const device={cpu:cpus()[0]?.model,node:process.version,arch:arch(),os:platform(),GiB:Math.round(totalmem()/2**30)}
const plans=guardPlans(pack,extra), trials=[]
const inputs={settings,steps,lessons,methods,sources}
const root='work/vela-study'
await mkdir(root,{recursive:true})
const fingerprint=createHash('sha256').update(JSON.stringify(inputs)).digest('hex')
const fresh=process.argv.includes('--fresh')
let reused=0
for(let seed=31001;seed<=31016;seed++){
  const path=root+'/'+seed+'.json'
  let record
  if(!fresh){
    try{record=JSON.parse(await read(path))}catch(err){if(err.code!=='ENOENT')throw err}
  }
  if(record){
    assert.equal(record.fingerprint,fingerprint,'A study input changed. Recompute with --fresh.')
    assert.equal(record.seed,seed)
    reused++
  }else{
    const observations=[]
    for(const [lesson,targets] of lessons.entries()){
      const config=recipeFor(pack,{...settings,seed,targets})
      for(const method of methods){
        const start=performance.now(), cpu=process.cpuUsage()
        const trial={lesson,method}
        try{
          trial.answers=guardTrial(plans[method],config,steps)
          assert.ok(trial.answers.every(row=>row.every(Number.isFinite)),'Non-finite measurement')
        }catch(error){
          delete trial.answers
          trial.failure=error.message
        }
        const usage=process.cpuUsage(cpu)
        trial.cpuMs=(usage.user+usage.system)/1000
        trial.wallMs=performance.now()-start
        observations.push(trial)
      }
    }
    record={fingerprint,device,seed,observations}
    await writeFile(path,JSON.stringify(record)+'\n')
  }
  trials.push(record)
  console.log(seed,record.observations.length,'trials')
}
const rows=plans.free.model.pack.rows
const original=guardTrial(plans.free,recipeFor(pack),0).map(r=>r.slice(0,2))
const prompts=rows.map(({subject,role,prompt},i)=>({subject,role,prompt,fresh:i>=pack.rows.length,original:original[i]}))
const raw={...inputs,device,reused,wallMs:performance.now()-time,prompts,
  fields:['topTokenId','topProbability','targetProbability','targetLoss','totalVariation'],trials}
await writeFile(root+'/results.json',JSON.stringify(raw)+'\n')
console.log('Vela transfer',trials.length,'paired seeds,',raw.wallMs,'ms')
