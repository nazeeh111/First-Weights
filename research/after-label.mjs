// Recreate both sides from the frozen public recipe. No private projects
// and no validation-based stopping, including on the pilot.
import assert from 'node:assert/strict'
import {readFile,writeFile} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import {TextTrainer} from '../docs/engine/text-trainer.js'
import {followLabel,distance} from '../docs/engine/after-label.js'
import {inboxCSV,inboxProbe} from '../docs/lab/text-sample.js'

const path=process.argv[2]
const sources={}
const previous=JSON.parse(await readFile('results/label-signal.json','utf8'))
for(const file of ['research/after-label.md','research/after-label.mjs','docs/engine/after-label.js','results/label-signal.json',
  ...Object.keys(previous.sources).filter(p=>p.startsWith('docs/'))]){
  sources[file]=createHash('sha256').update(await readFile(file)).digest('hex')
}
assert.deepEqual(previous.trials.map(t=>t.seed),[42,17,151,411,727,1601])
const result={format:'first-weights/after-label-study-1',sources,step:10,end:192,pilot:42,trials:[]}
const compact=p=>[p.top,...p.probabilities]
function equal(left,right,tol=1e-7){
  if(typeof left==='number')assert.ok(Number.isFinite(left)&&Number.isFinite(right)&&Math.abs(left-right)<=tol)
  else if(left&&typeof left==='object'){
    assert.deepEqual(Object.keys(left),Object.keys(right))
    for(const key of Object.keys(left))equal(left[key],right[key],tol)
  }else assert.equal(left,right)
}

for(const {seed,fixed} of previous.trials){
  const run=new TextTrainer(inboxCSV,{seed})
  try{
    while(!run.done)await run.advance()
    assert.equal(run.state.step,192)
    const state=structuredClone(run.state)
    const omissions=[]
    let original
    for(const item of fixed.results){
      const report=await followLabel(run,{text:inboxProbe,step:10,row:item.row})
      assert.deepEqual(run.state,state)
      assert.equal(report.end,192)
      assert.deepEqual(report.checked,Array.from({length:16},(_,i)=>12*(i+1)))
      assert.ok(report.nextExposure>=13&&report.nextExposure<=24)
      assert.equal(report.points.length,184)
      const control=report.points.map(p=>compact(p.original))
      if(!original)original=control
      assert.deepEqual(control,original)
      equal(original[0],compact(fixed.before))
      equal(original[1],compact(fixed.after))
      equal(compact(report.points[1].altered),compact(item))
      const altered=report.points.slice(1).map(p=>compact(p.altered))
      const tv=[10,60,192].map(step=>{
        const p=report.points[step-9]
        assert.equal(p.step,step)
        return distance(p.original,p.altered)
      })
      omissions.push({row:item.row,nextExposure:report.nextExposure,immediate:item.flip,later:report.later,tv,altered})
      console.log(seed,item.row,item.flip,report.later.count,report.later.first,report.later.last)
    }
    assert.equal(omissions.length,8)
    result.trials.push({seed,original,omissions})
    if(path)await writeFile(path+'.'+seed,JSON.stringify(result.trials.at(-1))+'\n',{flag:'wx'})
  }finally{run.close()}
}
if(path)await writeFile(path,JSON.stringify(result)+'\n',{flag:'wx'})
else equal(JSON.parse(await readFile('results/after-label.json','utf8')),result)
console.log('Matched 48 single-update omissions through step 192 across six seeds.')
