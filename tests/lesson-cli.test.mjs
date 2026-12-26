import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFile,writeFile,mkdir,stat} from 'node:fs/promises'
import {randomUUID,createHash} from 'node:crypto'
import {runLab} from '../scripts/lab.mjs'
import {smallFiles,smallLesson} from './decoder-fixture.js'
import {openLesson} from '../docs/engine/readout-run.js'
import {planetPixels} from '../docs/lab/planet.js'

test('Terminal and browser agree on coordinates, signed effects, challenges and adapter bytes',async()=>{
  const dir='work/cli-'+randomUUID()
  await mkdir(dir,{recursive:true})
  const path=dir+'/sample.lesson.json'
  const report=await runLab(['teach','vela','--question','7','--test','eight','--out',path])
  assert.equal(report.lesson.firstSplit,9)
  assert.ok(report.url.endsWith('#studio/1/6735/42/8/0.3/0.8/64/64/B/6/-1'))
  assert.equal(report.transfer.free.velaCorrect,16)
  assert.equal(report.transfer.eight.earthChanged,9)
  assert.equal(report.transfer.protected.earthChanged,15)
  assert.ok(report.B.targetProbability>.97)
  const skipped=await runLab(['teach',report.url,'--omit','3'])
  assert.ok(skipped.B.targetProbability<.16)
  assert.ok(Math.abs(skipped.B.terms[2].value)===0)
  const {run,view}=await openLesson(await readFile(path,'utf8'))
  assert.equal(view.id,6)
  const input=await runLab(['teach',path,'--to','7','--question','1'])
  assert.equal(input.lesson.step,7)
  assert.equal(input.url,undefined)
  const zip=dir+'/B.zip'
  const result=await runLab(['adapter',path,'--out',zip])
  const bytes=await readFile(zip)
  assert.equal(result.output.sha256,createHash('sha256').update(bytes).digest('hex'))
  assert.deepEqual(bytes,Buffer.from(run.export('B',64,true)))
  if(process.platform!=='win32')assert.equal((await stat(zip)).mode&0o777,0o600)
  await assert.rejects(()=>runLab(['adapter',path,'--out',zip]),/exists/)
  assert.deepEqual(await readFile(zip),bytes)
  await assert.rejects(()=>runLab(['teach',path,'--omit','13']),/Masked/)
  await assert.rejects(()=>runLab(['teach','vela','--targets','1,0,2,5']),/indices/)
})

test('Stream a checkpoint, train a fresh lesson, reproduce it and keep its text off the console',async()=>{
  const dir='work/files-'+randomUUID()
  await mkdir(dir,{recursive:true})
  const files=smallFiles()
  for(const [key,file] of [['config','config.json'],['tokenizer','tokenizer.json'],['weights','model.safetensors']])
    await writeFile(dir+'/'+file,new Uint8Array(await files[key].arrayBuffer()))
  const plan=smallLesson()
  plan.lessons[0].teach=['private transcript']
  const design=dir+'/design.json', measured=dir+'/sample.features.json', result=dir+'/fit.lesson.json'
  await writeFile(design,JSON.stringify(plan))
  const features=await runLab(['features',design,'--base',dir,'--out',measured])
  assert.equal(features.prompts,8)
  assert.equal(features.parameters,3272)
  const trained=await runLab(['teach',measured,'--out',result])
  assert.equal(trained.lesson.step,96)
  const check=await runLab(['teach',result])
  assert.deepEqual(trained.B,check.B)
  assert.doesNotMatch(JSON.stringify([features,trained,check]),/private transcript|A cat|A dog|\.json/)
  assert.match(await readFile(result,'utf8'),/private transcript/)
  await assert.rejects(()=>runLab(['teach',result,'--test','fixed']),/public/)
})

test('World rendering is deterministic and every answer changes the display',()=>{
  const colors=[0,0,1,4], a=planetPixels(colors)
  assert.equal(a.pixels.length,432*176)
  assert.deepEqual(a,planetPixels(colors))
  for(let j=0;j<4;j++){
    const changed=planetPixels(colors.with(j,6))
    assert.ok(changed.pixels.reduce((s,n,i)=>s+Number(n!==a.pixels[i]),0)>2000)
  }
})
