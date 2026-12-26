// Post-pilot calibration. No novel facts enter this two-badge exercise.
// Pair the feature measurements from two implementations on the same seed.
import assert from 'node:assert/strict'
import {readFile,writeFile,mkdir} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import {features,prepareReadout,initialReadout,updateReadout,scoreReadout,recipeFor} from '../docs/engine/readout.js'

const file=await readFile('results/lunar-features.json')
const digest=createHash('sha256').update(file).digest('hex')
assert.equal(digest,'00d6bb0c39a7038287267391a4b898d187d36a8a31cef59eed4a6c488b462769')
const fixtures=JSON.parse(file)
const profiles=[[.3,.8],[.05,.8],[.125,.8],[.15,.8],[.25,.65]]
const seeds=[42,...Array.from({length:8},(_,i)=>33001+i)]
const output=[]
function calibrate(name,seed,rate,momentum,plans){
  const cfg=recipeFor(plans[0][0].pack,{rank:8,seed,rate,momentum})
  const pair={name,seed,rate,momentum,matched:0,topChecks:0,peak:0,stages:[]}
  const checks=[32,48,64,96,128]
  for(let branch=0;branch<2;branch++){
    const [a,b]=plans.map(list=>list[branch])
    let x=initialReadout(a,cfg),y=initialReadout(b,cfg)
    for(let step=0;step<=128;step++){
      if(step>0){
        x=updateReadout(a,x,cfg)
        y=updateReadout(b,y,cfg)
      }
      const stamp={step,side:branch?'B':'A',practice:0,test:0,p:0}
      for(let i=0;i<8;i++){
        const r=scoreReadout(a,x,i),s=scoreReadout(b,y,i)
        const row=a.pack.rows[i]
        const target=cfg.targets[row.subject]
        pair.matched+=Number(r.top===s.top)
        pair.topChecks++
        pair.peak=Math.max(pair.peak,Math.abs(r.p-s.p),...r.probs.map((v,j)=>Math.abs(v-s.probs[j])))
        if(row.role==='teach'){
          stamp.practice+=Number(s.best===target)
          stamp.p+=s.probs[target]/2
        }
        if(row.role==='test')stamp.test+=Number(s.best===target)
      }
      if(checks.includes(step))pair.stages.push(stamp)
      if(step===64)pair.early={matches:pair.matched,checks:pair.topChecks,peak:pair.peak}
    }
    if(!branch){pair.earlyA=pair.early;pair.atA=pair.matched;pair.peakA=pair.peak;pair.peak=0}
  }
  pair.early={matches:pair.early.matches-pair.atA+pair.earlyA.matches,checks:1040,peak:Math.max(pair.earlyA.peak,pair.early.peak)}
  pair.peak=Math.max(pair.peakA,pair.peak)
  delete pair.earlyA
  delete pair.atA
  delete pair.peakA
  return pair
}
for(const [name,{expected,measured}] of Object.entries(fixtures)){
  const plans=[expected,measured].map(p=>[false,true].map(protect=>prepareReadout(features(p),protect)))
  for(const seed of seeds)for(const [rate,momentum] of profiles)output.push(calibrate(name,seed,rate,momentum,plans))
}
for(const [rate,momentum] of profiles){
  const models=output.filter(r=>r.rate===rate&&r.momentum===momentum&&r.seed!==42)
  const series=stage=>models.flatMap(r=>r.stages.filter(s=>s.step===stage))
  const byStage=[32,48,64,96,128].map(stage=>[stage,...['practice','test'].map(key=>series(stage).reduce((a,v)=>a+v[key],0))])
  console.log(rate,momentum,'step / practice / test',byStage.map(a=>a.join('/')).join(' '),'largest 64-step discrepancy',
    Math.max(...models.map(v=>v.early.peak)).toExponential(2),'top differences',models.reduce((s,v)=>s+v.early.checks-v.early.matches,0))
}
const dir='work/calibration'
if(process.argv.includes('--write')){
  await mkdir(dir,{recursive:true})
  await writeFile(dir+'/profiles.json',JSON.stringify({digest,profiles,seeds,output})+'\n')
}else{
  const summary=JSON.parse(await readFile('results/lunar-profiles.json','utf8'))
  assert.deepEqual(summary.profiles,profiles)
  assert.deepEqual(summary.seeds,seeds)
  assert.equal(summary.digest,digest)
  assert.equal(summary.output.length,output.length)
  for(const [i,item] of output.entries()){
    const original=summary.output[i]
    assert.deepEqual([item.name,item.seed,item.momentum,item.rate],[original.name,original.seed,original.momentum,original.rate])
    // The high-rate control is deliberately sensitive to the math library.
    if(item.rate===.3)continue
    assert.equal(item.early.matches,original.early.matches)
    assert.ok(Math.abs(item.early.peak-original.early.peak)<1e-6)
    for(const [j,s] of item.stages.entries()){
      const t=original.stages[j]
      assert.deepEqual([s.step,s.side,s.practice,s.test],[t.step,t.side,t.practice,t.test])
      assert.ok(Math.abs(s.p-t.p)<1e-6)
    }
  }
}
