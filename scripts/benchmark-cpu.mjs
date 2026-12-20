// Matched timing of two complete CPU training loops. Run from the project
// root with a separate, clean checkout of v3.0.0 (see research/cpu.md).
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFile, writeFile, mkdir, mkdtemp } from 'node:fs/promises'
import { cpus, arch, platform, totalmem } from 'node:os'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { graph } from '../docs/engine/graph.js'
import { initialize } from '../docs/engine/model.js'
import { ignoredLabel } from '../docs/engine/data.js'
import { copying } from '../docs/lab/lessons.js'

const dir = resolve(process.argv[2] ?? 'work/v3.0.0')
const baseline = '546e35d08a59b460d236eb713152fcb68843b171'
const hash = data => createHash('sha256').update(data).digest('hex')
const pins = JSON.parse(await readFile('research/source-versions.json'))
const git = (...args) => execFileSync('git',['-C',dir,...args],{encoding:'utf8'}).trim()
assert.equal(git('rev-parse','HEAD'),baseline,'Use the v3.0.0 checkout for the baseline')
assert.equal(git('status','--porcelain'),'','Use an unmodified v3.0.0 checkout')
const kernel = 'docs/engine/cpu.js'
const current = hash(await readFile(kernel))
assert.equal(current,pins.files[kernel].current)
// Later releases added new fork rules. Build the comparison in an isolated
// directory so that CPU.js is still the only change in either timed model.
await mkdir('work',{recursive:true})
const build=await mkdtemp(resolve('work/cpu-variant-'))
await mkdir(resolve(build,'docs/engine'),{recursive:true})
for (const file of git('ls-files','docs/engine').split('\n')) {
  assert.match(file,/^docs\/engine\/[a-z0-9-]+\.js$/)
  const released = await readFile(resolve(dir,file))
  assert.ok(released.equals(execFileSync('git',['-C',dir,'show',baseline+':'+file])),file)
  if(file===kernel)assert.equal(hash(released),pins.v3.cpu)
  await writeFile(resolve(build,file),file===kernel?await readFile(kernel):released,{flag:'wx'})
}
const variant=file=>import(pathToFileURL(resolve(build,'docs/engine',file)))
const { Laboratory }=await variant('branches.js')
const { workspace }=await variant('cpu.js')
const { save }=await variant('archive.js')
const prior = file => import(pathToFileURL(resolve(dir,'docs/engine',file)))
const { Laboratory: OldLab } = await prior('branches.js')
const { workspace: oldWorkspace } = await prior('cpu.js')
const { save: oldSave } = await prior('archive.js')

const usage = typeof process.threadCpuUsage === 'function' ? 'threadCpuUsage' : 'cpuUsage'
function cpuMs() {
  const {user,system} = process[usage]()
  return (user+system)/1000
}
async function block(lab,steps) {
  const start=performance.now(), cpu=cpuMs()
  for (let i=0; i<steps; i++) await lab.advance()
  return {cpuMs:cpuMs()-cpu, elapsedMs:performance.now()-start}
}
function median(values) {
  const sorted = values.toSorted((a,b)=>a-b), i=sorted.length/2
  assert.equal(sorted.length,8)
  return (sorted[i-1]+sorted[i])/2
}

const trials=[]
for (const [name,overrides,steps] of [
  ['copy',{},8],
  ['wider',{width:32,heads:4,layers:3,context:16,batch:2},4],
  ['odd',{width:7,heads:1,context:11,batch:3},10]
]) {
  const config=copying()
  Object.assign(config.spec,overrides)
  config.warmup=10
  config.updates=8*steps
  const old=new OldLab(config), lab=new Laboratory(config)
  await block(old,config.warmup)
  await block(lab,config.warmup)
  const pairs=[]
  // Counterbalance which version goes first, including within each half.
  for (const first of ['old','new','new','old','new','old','old','new']) {
    const pair={first}
    for (const k of first==='old'?['old','new']:['new','old']) {
      pair[k]=await block(k==='old'?old:lab,steps)
      assert.ok(pair[k].cpuMs>0)
    }
    pairs.push(pair)
  }
  const archive=await oldSave(old)
  assert.ok(archive===await save(lab),name + ' did not preserve the full archive')
  const ratios=pairs.map(p=>p.old.cpuMs/p.new.cpuMs)
  const total=key=>pairs.reduce((s,p)=>s+p[key].cpuMs,0)
  const summary={medianCPU:median(ratios),totalCPU:total('old')/total('new'),
    medianElapsed:median(pairs.map(p=>p.old.elapsedMs/p.new.elapsedMs)),lowerCPU:ratios.filter(r=>r>1).length}
  trials.push({name,spec:config.spec,warmup:config.warmup,steps,archive:hash(archive),pairs,summary})
  console.log(name,JSON.stringify(summary))
}

// Check reuse of the buffers, one masked target, and a head mute. Run
// double precision last, outside the timed work, to avoid mixed JIT feedback.
const bytes = v => Buffer.from(v.buffer,v.byteOffset,v.byteLength)
const shapes=[[4,1,3,1,2,1],[5,1,5,1,5,1],[6,2,6,2,3,2],[7,1,7,2,5,2],
  [16,2,9,8,12,2],[19,1,12,1,9,2],[64,4,255,1,8,4]]
let checks=0
for (const Type of [Float32Array, Float64Array]) {
  for (const [width,heads,vocab,batch,context,layers] of shapes) {
    const plan=graph({width,heads,context,batch,layers,seed:41},vocab)
    const x=Uint16Array.from({length:plan.n},(_,i)=>(i*13+1)%vocab)
    const y=Uint16Array.from(x,i=>(i+1)%vocab)
    y[Math.floor(x.length/3)]=ignoredLabel
    const w=new Type(initialize(plan).w)
    const before=oldWorkspace(plan,Type), after=workspace(plan,Type)
    for (const args of [[w,x,y,true],[w,x,null,false,{head:0,layer:0}],[w,x,y,false],[w,x,y,true]]) {
      const a=before(...args), b=after(...args)
      assert.equal(a.loss,b.loss)
      assert.ok(bytes(a.a).equals(bytes(b.a)),'Forward values differ')
      if (a.gradient) assert.ok(bytes(a.gradient).equals(bytes(b.gradient)),'Gradient differs')
      checks++
    }
  }
}
const device={cpu:cpus()[0]?.model,arch:arch(),os:platform(),GiB:Math.round(totalmem()/2**30),node:process.version}
const report={baseline,oldCPU:pins.v3.cpu,currentCPU:current,device,usage,trials,shapes,checks}
await mkdir('work',{recursive:true})
const target=process.argv.includes('--record')?'results/cpu-3.0.1.json':'work/cpu-comparison.json'
await writeFile(target,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
console.log(checks,'bitwise workspace comparisons passed. Wrote',target)
