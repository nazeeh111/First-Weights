// Isolated Chrome instance with only the public checkpoint selected. Exercise
// actual file input, worker, training, download, replay and adapter export.
import {readFile,writeFile} from 'node:fs/promises'
import assert from 'node:assert/strict'
import {resolve} from 'node:path'
import {setTimeout as delay} from 'node:timers/promises'
import {openLesson} from '../docs/engine/readout-run.js'

export async function testModelFile(name,directory,ui){
  const {wait,tap,setFiles,text,phase}=ui
  const read=async file=>{
    for(let i=0;i<80;i++){
      try{return await readFile(resolve(directory,file))}
      catch(error){if(error.code!=='ENOENT')throw error}
      await delay(150)
    }
    throw Error('No completed '+file+' download')
  }
  const started=performance.now()
  phase('opening Studio in the offline file')
  await wait('#v-progress','0 / 64')
  await tap('[data-studio="own"]')
  await wait('#decoder-title','local checkpoint')
  phase('selecting the pinned '+name+' checkpoint')
  await setFiles('#decoder-files',['config.json','model.safetensors','tokenizer.json'].map(f=>
    resolve('work/'+name+'-base',f)))
  await wait('#decoder-selected','3 files selected')
  await tap('#decoder-check')
  await wait('#decoder-ready','8 prompts')
  phase('running the '+name+' forward pass')
  const start=performance.now()
  await tap('[data-decoder="run"]')
  await wait('#decoder-finish','Measurements ready',300000)
  const done=performance.now()
  const scalar=await text('#decoder-value')
  assert.ok(scalar.length>0&&Number.isFinite(Number(scalar)))
  await tap('[data-decoder="download"]')
  const features=JSON.parse(await read('local-features.json'))
  const proof=JSON.parse(await readFile('work/decoder-'+name+'-verified.json'))
  assert.equal(features.model.identity,proof.modelIdentity)
  assert.equal(features.rows.length,8)
  phase('training the two '+name+' output adapters')
  await tap('[data-decoder="use"]')
  await wait('h1','Lunar badges')
  await wait('#v-progress','0 / 96')
  const training=performance.now()
  await tap('[data-studio="end"]')
  await wait('#v-progress','96 / 96')
  const trained=performance.now()
  phase('downloading and independently reopening the browser lesson')
  await tap('[data-studio="save"]')
  const {run,view}=await openLesson(String(await read('first-weights-96.lesson.json')))
  assert.equal(view.pass,96)
  assert.deepEqual(run.pack,features)
  assert.equal(run.config.rate,.125)
  for(const side of ['A','B'])assert.equal(run.trajectory[96][side].metrics.teach.hits,2)
  const report={name,parameters:features.model.parameters,chrome:ui.chrome,standalone:true,
    totalToReadyMs:done-started,measureMs:done-start,trainAndPaintMs:trained-training,layerSample:Number(scalar),
    steps:view.pass,rate:run.config.rate,matchedRestoration:true,artifacts:[]}
  const expected={}
  for(const side of ['B','A']){
    await tap('.v-side.'+side)
    await wait('#v-view',side+' · ')
    await tap('[data-studio="download"]')
    const zip=await read('first-weights-'+side+'-96.zip')
    assert.deepEqual(zip,Buffer.from(run.export(side,96)))
    report.artifacts.push({side,bytes:zip.length})
    expected[side]=features.rows.map((_,i)=>{
      const {logits,probs}=run.explain(side,view.pass,i)
      const {p,top}=run.trajectory[96][side].answers[i]
      return {logits,probs,p,top}
    })
  }
  report.throughChecksMs=performance.now()-started
  await writeFile(resolve(directory,'expected.json'),JSON.stringify(expected),{flag:'wx'})
  console.log('::notice::Model file passed '+JSON.stringify(report))
  phase('opening a native sequence classifier with the original base')
  await tap('[data-action="build"]')
  await wait('#model-result','Random weights')
  await tap('[data-build="native"]')
  await wait('#model-dialog-title','Larger classifiers')
  await tap('[data-scale][data-part=test]')
  await setFiles('#scale-files',['config.json','model.safetensors','tokenizer.json'].map(f=>resolve('work/'+name+'-base',f)))
  const sequence='work/sequence-'+name+'/'
  const known=JSON.parse(await readFile(sequence+'verified.json'))
  const reference=JSON.parse(await readFile(sequence+'reference.json'))
  await setFiles('#scale-adapter',[resolve(sequence+'adapter.fwsequence.json')])
  await ui.type('#scale-input',reference.messages.join('\n'))
  await tap('[data-scale=check]')
  const ready=await wait('#scale-state','token positions')
  assert.ok(ready.includes('4 labels'))
  phase('checking the '+name+' classifier in offline Chrome with and without Q/V adapters')
  const startTime=performance.now()
  await tap('[data-scale=run]')
  await wait('#scale-state','Comparison ready',300000)
  for(const [i,pair] of known.rows.entries()){
    for(const [side,kind] of ['off','on'].entries()){
      const label=known.labels[pair[kind].top]
      const expected=label+' '+(100*pair[kind].probabilities[pair[kind].top]).toFixed(1)+'%'
      const selector='.scale-outcome:nth-child('+(i+1)+') .scale-pair>div:nth-child('+(side+1)+') strong'
      assert.equal((await text(selector)).replace(/\s+/g,' '),expected)
    }
  }
  await tap('[data-scale=csv]')
  const csv=String(await read('predictions.csv'))
  assert.equal(csv.trim().split('\n').length,3)
  assert.ok(csv.includes(reference.messages[0]))
  console.log('::notice::Sequence file passed '+JSON.stringify({name,epoch:known.epoch,chrome:ui.chrome,
    messages:2,correctDisplays:4,adapterCompareMs:performance.now()-startTime,csv:true}))
}
