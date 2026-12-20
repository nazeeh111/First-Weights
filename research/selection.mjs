// See the prespecified dates, off-diagonal comparator and exclusions.
import assert from 'node:assert/strict'
import {mkdir,writeFile} from 'node:fs/promises'
import {arch,cpus,platform,totalmem} from 'node:os'
import {protocol,hash,read,seeds,bank,inputs} from './selection-bank.mjs'
import {copying} from '../docs/lab/lessons.js'
import {dateStudy} from '../docs/engine/selection.js'

const start=performance.now()
const dir='work/selection'
const device={cpu:cpus()[0]?.model,node:process.version,arch:arch(),os:platform(),GiB:Math.round(totalmem()/2**30)}
const prompts=await bank(), sources=await inputs()
const key=hash(JSON.stringify({protocol,sources,prompts,device}))
const trials=[]
await mkdir(dir,{recursive:true})
for(const seed of seeds){
  const path=dir+'/'+seed+'.json'
  let row
  if(!process.argv.includes('--fresh')) {
    try{row=await read(path)}
    catch(err){if(err.code!=='ENOENT')throw err}
    if(row)assert.ok(row.key===key && row.seed===seed,'Incompatible saved trial. Recompute with --fresh.')
  }
  if(!row) {
    const t=performance.now()
    const cpu=process.cpuUsage()
    const result=await dateStudy({...copying(seed),updates:32},prompts)
    const usage=process.cpuUsage(cpu)
    row={...result,key,wallMs:performance.now()-t,cpuMs:(usage.user+usage.system)/1000}
    await writeFile(path,JSON.stringify(row)+'\n')
  }
  trials.push(row)
  console.log('Verified',seed,row.steps.length,'dates on',prompts.length,'prompts')
}
const raw={protocol,sources,prompts,device,key,trials,wallMs:performance.now()-start}
await writeFile(dir+'/trials.json',JSON.stringify(raw)+'\n')
console.log('Finished all',trials.length,'seeds.')
