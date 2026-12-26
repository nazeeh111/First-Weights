// Same fixed examples as Build and the native LoRA fixture. No external data.
import assert from 'node:assert/strict'
import {readFile,writeFile} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import {inboxCSV,inboxProbe} from '../docs/lab/text-sample.js'
import {TextSession} from '../docs/engine/text-session.js'
import {readModel} from '../docs/engine/text-export.js'
import {messageEvents} from '../docs/lab/classifier-view.js'

const hash=s=>createHash('sha256').update(s).digest('hex')
const session=await TextSession.load({rows:inboxCSV})
const {run}=session
let observations=0
while(!run.done){
  const r=await session.advance()
  session.snapshot({text:inboxProbe,live:!r.done})
  observations++
}
const epoch=run.best
// Python's json.dumps defaults to a space after each array separator.
const canonical=run.data.rows.map(({text,label,split})=>'['+[text,label,split].map(v=>JSON.stringify(v)).join(', ')+']\n').join('')
const report={dataset:hash(inboxCSV),nativeExamples:hash(canonical),
  config:run.settings,params:run.recipe.params,labels:run.labels,epoch,history:run.history,algorithms:{}}
for(const algorithm of ['transformer','bayes']){
  const view=session.snapshot({epoch,algorithm,text:inboxProbe,explain:true})
  const validation=session.review({split:'validation'})
  const test=session.review({split:'test'})
  const model=await readModel(await session.artifact({kind:'model'}))
  const {top,score,probabilities}=view.answer
  const probe=model.predict(inboxProbe)
  assert.deepEqual(probe.probabilities,probabilities)
  assert.equal(probe.label,run.labels[top])
  const events=messageEvents(view.probes)
  const trials=test.rows.map(({text,expected,top})=>{
    const p=model.predict(text)
    assert.equal(run.labels[top],p.label)
    return {expected,top,p:p.probabilities,review:p.review}
  })
  report.algorithms[algorithm]={validation:validation.metrics,test:test.metrics,trials,
    message:{top,score,probabilities,review:probe.review},
    ...(algorithm==='transformer'?{epochs:view.probes,first:events.first?.after.epoch,biggest:events.largest?.after.epoch}:{})}
}
assert.equal(report.params,run.state.w.length)
assert.equal(report.history.length,17)
const path=process.argv[2]
if(path)await writeFile(path,JSON.stringify(report)+'\n',{flag:'wx'})
else{
  const published=JSON.parse(await readFile('results/inbox.json'))
  const near=(v,w)=>{
    if(typeof v==='number')assert.ok(Math.abs(v-w)<1e-8,String([v,w]))
    else if(v&&typeof v==='object'){
      assert.deepEqual(Object.keys(v),Object.keys(w))
      for(const k in v)near(v[k],w[k])
    }else assert.equal(v,w)
  }
  near(report,published)
}
console.log({dataset:report.nativeExamples,epoch,steps:run.state.step,params:report.params,observations})
for(const [algorithm,v] of Object.entries(report.algorithms))console.log(algorithm,v.validation.correct,v.test.correct,v.test.loss,v.message.score,v.first,v.biggest)
session.close()
