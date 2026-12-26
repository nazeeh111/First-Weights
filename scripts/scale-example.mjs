// Materialize a minimal, dependency-free view of the published inbox run.
import {readFile,writeFile} from 'node:fs/promises'
import assert from 'node:assert/strict'
import {inboxProbe} from '../docs/lab/text-sample.js'
const read=async n=>JSON.parse(await readFile('results/'+n+'.json'))
const inbox=await read('inbox'), proof=await read('inbox-native')
const names=['SmolLM2-135M','SmolLM2-1.7B']
const rows=[['Transformer',inbox.params,inbox.algorithms.transformer.validation.correct],
  ['Naive Bayes',null,inbox.algorithms.bayes.validation.correct]]
const models=proof.pairs.map((item,i)=>{
  const src=proof.native[i]
  assert.equal(src.dataSHA,inbox.nativeExamples)
  assert.equal(src.best,item.epoch)
  assert.equal(src.trainable,[33024,139264][i])
  rows.push([names[i],src.trainable,src.bestValidation.correct])
  return {name:names[i],epoch:item.epoch,rows:item.rows.map(({on,off})=>({on:{top:on.top,probabilities:on.probabilities},
    off:{top:off.top,probabilities:off.probabilities}}))}
})
const view={url:proof.job,labels:inbox.labels,rows,models,messages:[inboxProbe,'The reset link expired']}
const code='// Generated from results/inbox*.json by scripts/scale-example.mjs\nexport const scaleExample='+JSON.stringify(view)+'\n'
const path='docs/runs/inbox.js'
if(process.argv.includes('--write'))await writeFile(path,code)
else assert.equal(await readFile(path,'utf8'),code)
