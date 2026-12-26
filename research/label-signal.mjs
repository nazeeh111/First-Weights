import {readFile,writeFile} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {TextTrainer} from '../docs/engine/text-trainer.js'
import {traceEpoch} from '../docs/engine/text-trace.js'
import {inboxCSV,inboxProbe} from '../docs/lab/text-sample.js'
const sources={}
for(const file of ['research/label-signal.md','research/label-signal.mjs','docs/lab/text-sample.js',
  ...['cpu','graph','model','data','text-runtime','text-trainer','text-trace','text-data'].map(n=>'docs/engine/'+n+'.js')])
  sources[file]=createHash('sha256').update(await readFile(file)).digest('hex')
const report={sources,pilot:42,fixed:10,trials:[]}
for(const seed of [42,17,151,411,727,1601]){
  const run=new TextTrainer(inboxCSV,{seed})
  while(!run.done)await run.advance()
  assert.equal(run.recipe.batches,12)
  const one=await traceEpoch(run,{text:inboxProbe,epoch:1})
  const fixed=one.step===10?one:await traceEpoch(run,{text:inboxProbe,epoch:1,step:10})
  assert.deepEqual(one.history,fixed.history)
  const select=({before,after,update,results,matched,step})=>({before,after,update,results,matched,step})
  const first=one.first==null?null:select(one)
  const trial={seed,history:one.history,first,fixed:select(fixed)}
  if(seed===42){
    assert.equal(one.first,10)
    assert.deepEqual(one.results.filter(r=>r.flip).map(r=>r.row).sort(),[113,114])
  }
  console.log(seed,'first',one.first,first?.results.filter(r=>r.flip).length??'-',
    'fixed',fixed.results.filter(r=>r.flip).length)
  report.trials.push(trial)
  run.close()
}
if(process.argv[2])await writeFile(process.argv[2],JSON.stringify(report)+'\n',{flag:'wx'})
else{
  const original=await readFile('results/label-signal.json','utf8')
  const compare=(a,b)=>{
    if(typeof a==='number')assert.ok(Number.isFinite(b)&&Math.abs(a-b)<1e-7,'A recorded number differs.')
    else if(a&&typeof a==='object'){
      assert.deepEqual(Object.keys(a),Object.keys(b))
      for(const key of Object.keys(a))compare(a[key],b[key])
    }else assert.equal(a,b)
  }
  compare(report,JSON.parse(original))
}
