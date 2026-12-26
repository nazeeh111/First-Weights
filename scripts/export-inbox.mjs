// Release inputs are the immutable, authored fixture and its published
// predictions. No filesystem enumeration or user-selected project is read.
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {inboxCSV,inboxProbe} from '../docs/lab/text-sample.js'
import {TextSession} from '../docs/engine/text-session.js'
import {readModel} from '../docs/engine/text-export.js'
import {prepareDataset} from '../docs/engine/text-data.js'

const report=JSON.parse(readFileSync(0,'utf8'))
assert.equal(createHash('sha256').update(inboxCSV).digest('hex'),report.dataset)
const source=prepareDataset(inboxCSV)
assert.deepEqual(Object.values(source.sets).map(a=>a.length),[96,24,24])
const session=await TextSession.load({rows:inboxCSV})
const {run}=session
while(!run.done)await run.advance()
assert.equal(run.best,report.epoch)
assert.equal(run.recipe.params,report.params)
assert.deepEqual(run.data.rows,source.rows)
const output={'support-inbox.csv':inboxCSV}
for(const algorithm of ['transformer','bayes']){
  const choice=session.snapshot({text:inboxProbe,epoch:run.best,algorithm})
  const name='inbox-'+algorithm
  const recorded=report.algorithms[algorithm].message
  assert.equal(choice.answer.top,recorded.top)
  assert.ok(Math.abs(choice.answer.score-recorded.score)<1e-8)
  for(const [kind,ext] of [['app','html'],['module','predict.mjs'],['model','fwmodel.json']]){
    const asset=await session.artifact({kind})
    for(const {text} of source.rows)assert(!asset.includes(text))
    output[name+'.'+ext]=asset
    if(kind==='model'){
      const predictor=await readModel(asset)
      assert.deepEqual(predictor.predict(inboxProbe).probabilities,choice.answer.probabilities)
    }
  }
}
session.choose(run.best,'transformer')
output['inbox.fwproject.json']=await session.artifact({kind:'project'})
output['inbox-metrics.csv']=await session.artifact({kind:'metrics'})
const copy=await TextSession.load({project:output['inbox.fwproject.json']})
assert.equal(copy.view.testUsed,false)
assert.equal(copy.view.epoch,run.best)
assert.deepEqual(copy.run.state,run.state)
assert.deepEqual(copy.run.data.rows,source.rows)
assert.deepEqual(output['inbox-transformer.fwmodel.json'],await copy.artifact({kind:'model'}))
copy.close()
session.close()
process.stdout.write(JSON.stringify(output))
