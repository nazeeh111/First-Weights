// A standalone workflow fixture. ChromeDriver supplies an isolated browser
// and temporary profile. Keep default file-origin and web security rules.
// Waiting for rendered elements uses a real clock, including worker time.
import { spawn } from 'node:child_process'
import { createServer } from 'node:net'
import { once } from 'node:events'
import { inboxProbe } from '../docs/lab/text-sample.js'
import { stat,mkdir,readFile,writeFile,mkdtemp } from 'node:fs/promises'
import { testModelFile } from './model-file.mjs'
import { pathToFileURL } from 'node:url'
import { resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import assert from 'node:assert/strict'

const path = resolve('work/first-weights.html')
await stat(path)
const location = pathToFileURL(path)
const size=process.argv[2]
if(size)assert.ok(['compact','pretrained'].includes(size))
const directory=size?resolve('work/tested-'+size):await mkdtemp(resolve('work/exports-'))
if(size)await mkdir(directory)
location.hash = size?'studio':'copy/640/B/2/1/swap'
const probe = createServer().listen(0,'127.0.0.1')
await once(probe,'listening')
const port = probe.address().port
await new Promise(done => probe.close(done))
const driver = spawn(process.env.CHROMEDRIVER || 'chromedriver',['--port=' + port],{stdio:['ignore','pipe','pipe']})
let log = '', startup, id, phase = 'driver startup'
function cleanup() {
  driver.stdout.destroy()
  driver.stderr.destroy()
  driver.kill('SIGTERM')
}
const watchdog = setTimeout(() => {
  console.error('::error::Offline driver timed out during ' + phase)
  cleanup()
  process.exit(1)
},420000)
watchdog.unref()
driver.stdout.on('data',chunk => { log = (log + chunk).slice(-600) })
driver.stderr.on('data',chunk => { log = (log + chunk).slice(-600) })
driver.once('error',e => { startup = e })
const started = performance.now()
const key = 'element-6066-11e4-a52e-4f735466cecf'

async function request(method, suffix, body) {
  const r = await fetch('http://127.0.0.1:' + port + (id ? '/session/' + id : '') + suffix, {
    method, headers: { 'Content-Type':'application/json' },
    signal: AbortSignal.timeout(35000), body:body == null ? undefined : JSON.stringify(body)
  })
  const { value } = await r.json()
  if (value?.error === 'no such element' || value?.error === 'stale element reference') return null
  if (!r.ok) throw Error(value?.message || 'Test driver error ' + r.status)
  return value
}
const find = selector => request('POST','/element',{ using:'css selector', value:selector })
async function text(selector) {
  const node = await find(selector)
  return node ? await request('GET','/element/' + node[key] + '/text') || '' : ''
}
async function wait(selector, expected, timeout = 60000) {
  const end = performance.now() + timeout
  while (performance.now() < end) {
    const v = await text(selector)
    if (v.includes(expected)) return v
    const problem = await text('#alert') || await text('#model-alert') || (size&&(await text('#decoder-alert') || await text('#v-warning')))
    if (problem) throw Error(problem)
    await delay(120)
  }
  throw Error('Missing ' + selector + ' = ' + expected + '. ' + await text('h1') + ' ' + await text('#step'))
}
async function click(action) {
  const el = await find('[data-action="' + action + '"]')
  assert.ok(el,'Missing ' + action)
  await request('POST','/element/' + el[key] + '/click',{})
}
async function tap(selector){
  const node=await find(selector)
  assert.ok(node,selector)
  await request('POST','/element/'+node[key]+'/click',{})
}
async function type(selector,text){
  const el=await find(selector)
  assert.ok(el,selector)
  await request('POST','/element/'+el[key]+'/value',{text})
}
async function setFiles(selector,files){
  const node=await find(selector)
  assert.ok(node,selector)
  await request('POST','/element/'+node[key]+'/value',{text:files.join('\n')})
}
// Keep only screenshots of the built-in public dataset, never an imported file.
async function testClassifier(){
  const screenshot=async name=>{
    const data=await request('GET','/screenshot')
    await writeFile('work/classifier-'+name+'.png',Buffer.from(data,'base64'))
  }
  const action=name=>tap('[data-build="'+name+'"]')
  const read=async name=>{
    const path=resolve(directory,name)
    for(let i=0;i<120;i++){
      const data=await readFile(path,'utf8').catch(()=>null)
      if(data)return {path,data}
      await delay(120)
    }
    throw Error('No export '+name)
  }
  phase='opening the offline classifier'
  await click('build')
  await wait('#model-result','Random weights')
  await screenshot('start')
  phase='testing a delayed split in the offline file'
  await action('recorded')
  await wait('#model-dialog-title','Can one label')
  await tap('[data-skip-row="16"]')
  await wait('#skip-result','stayed the same')
  await tap('[data-follow]')
  await wait('.after-status','Recorded')
  await wait('.after-label .gap-title','Step 20')
  assert.ok((await text('.after-label .scale-pair')).includes('Delivery'))
  const startPair=performance.now()
  await tap('[data-confirm]')
  await wait('.after-status','Both histories reproduced',120000)
  const oneLabelMs=performance.now()-startPair
  await wait('.after-label .gap-title','Step 20')
  await tap('[data-moment="21"]')
  await wait('.after-label .gap-title','Step 21')
  const winners=await text('.after-label .scale-pair')
  assert.equal(winners.match(/Billing/g)?.length,2)
  await tap('.after-label [data-return]')
  await action('close')
  await wait('#model-result','Random weights')
  phase='training the offline classifier'
  await action('train')
  await wait('#model-notice','Training complete.')
  await wait('.model-top','97.4%')
  await screenshot('trained')
  await action('why')
  await wait('.word-impact','charged')
  await screenshot('why')
  await action('close')
  await request('POST','/window/rect',{width:390,height:940})
  await delay(180)
  await screenshot('phone')
  await request('POST','/window/rect',{width:1280,height:960})
  phase='exporting the working classifier'
  await action('export')
  await wait('#model-dialog-title','Export model')
  await tap('[data-kind="app"]')
  const app=await read('text-classifier.html')
  assert.ok(!app.data.includes('I forgot my password'))
  phase='running the exported app as a separate file'
  await request('POST','/url',{url:pathToFileURL(app.path).href})
  await wait('#model','Transformer')
  const input=await find('#messages')
  await request('POST','/element/'+input[key]+'/value',{text:inboxProbe+'\nzzzzqyxxxx'})
  await tap('#go')
  await wait('#status','2 scored · 1 for review')
  await wait('#results','Billing')
  await wait('#results','97.4%')
  await wait('#results','No known words')
  await screenshot('app')
  await tap('#review')
  assert.ok(!(await text('#results')).includes(inboxProbe))
  await tap('#download')
  const predictions=await read('predictions.csv')
  assert.equal(predictions.data.trim().split('\n').length,3)
  assert.ok(predictions.data.includes('Billing')&&predictions.data.includes('No known words'))
  return {oneLabelMs,labels:4,prediction:'Billing',confidence:'97.4%',unknownReview:true,standaloneBytes:Buffer.byteLength(app.data)}
}
async function testApplication(session){
  phase = 'restoring the public intervention'
  await wait('#causality','Does this head carry')
  await wait('#step','640')
  await wait('.prediction-line','90.5%')
  await click('undo')
  await wait('.prediction-line','84.2%')
  const ready = performance.now()
  phase = 'reproducing on CPU'
  await click('reproduce')
  const end = ready + 300000
  while (!await find('.stage-meta .pass')) {
    if (performance.now() > end || (await text('#alert'))) {
      throw Error('Offline reproduction failed at step ' + await text('#step') + '. ' + await text('#alert'))
    }
    if (performance.now()-ready > 15000 && await find('[data-action="reproduce"]')) {
      throw Error('Reproduction click did not leave the recording.')
    }
    await delay(150)
  }
  await wait('#step','640')
  await wait('.prediction-line','84.2%')
  const reproduced = performance.now()
  phase = 'comparing the offline attention and value restorations'
  await click('routing')
  await wait('#repair','Restore attention')
  await tap('[data-path=row]')
  await wait('.repair-output.restored','76.5%')
  await tap('.routing-study summary')
  await wait('.repair-row','Seed 72001')
  await tap('[data-path=return]')
  phase='replay at the first disagreement'
  await click('first')
  await wait('.time-note','137')
  await click('decide')
  await wait('#decision .impact-readout h3','The top pick changes from H to B')
  await wait('#decision .trial-answer','Target A · Both miss')
  await wait('#decision .trial-result .trial-foot','Branch B uses branch A’s rate at step 136 only')
  phase='opening the matched prompt and date study'
  await tap('#decision [data-action=selection]')
  await wait('.selection-intro','81.5%')
  await wait('.date-focus','DBAHEDB')
  await tap('.selection-intro [data-action=lab]')
  // The time cursor is available before the worker finishes reconstructing
  // this checkpoint. The findings button lives in the completed inspector.
  await wait('#step','137')
  await wait('#causality','Does this head carry')
  await wait('[data-action="researchResults"]','Check other seeds')
  phase = 'reading the research data'
  await click('researchResults')
  await wait('.seed-card','The other head moved the margin more')
  await wait('#answer-study','Seed 70004')
  phase='opening the offline pretrained recording'
  await click('lora')
  await wait('.native-questions','B 1/4')
  await wait('.adapter-spec','1,711,376,384')
  phase = 'training the offline Vela adapters'
  await click('studio')
  await wait('#v-progress','0 / 64')
  await tap('[data-studio="end"]')
  await wait('#v-progress','64 / 64')
  await wait('#v-picks','pink')
  await wait('.v-side.B','5/8')
  await tap('[data-studio="challenge"]')
  await wait('#v-scores','9/16')
  await tap('[data-studio="return"]')
  await tap('[data-studio="why"]')
  await wait('#v-delta','Where did the change')
  phase = 'comparing the same badge lesson on two checkpoints'
  await tap('#v-delta [data-studio="hide"]')
  await tap('[data-studio="badge"]')
  await wait('#v-progress','0 / 96')
  await tap('[data-studio="end"]')
  await wait('#v-progress','96 / 96')
  await wait('[data-studio="split"]','11')
  await tap('[data-size="1700"]')
  await wait('[data-studio="split"]','22')
  await wait('#v-channel-title','96')
  phase = 'reading the workshop from the offline guide'
  await click('guide')
  await wait('.field-guide h1','Field guide')
  const link=await find('.field-guide a[download]')
  assert.ok(link)
  const href=await request('GET','/element/'+link[key]+'/attribute/href')
  assert.equal(href,'data:application/pdf;base64,'+await readFile('docs/assets/workshop.pdf','base64'))
  const classifier=await testClassifier()
  const report = { classifier, worksheet:true, studio:true, modelSwitch:true, selection:true, decision:true, routing:true, pretrained:true, answerStudy:true, chrome: session.capabilities.browserVersion, file:location.protocol, timing:'driver start through undo, then live match',
    openAndUndoMs:ready-started, liveMs:reproduced-ready }
  console.log('::notice::Offline file passed ' + JSON.stringify(report))
}

try {
  for (let i = 0; i < 100; i++) {
    if (startup) throw startup
    if (driver.exitCode != null) throw Error('Test driver exited ' + log)
    try { if ((await request('GET','/status'))?.ready) break } catch { /* still starting */ }
    await delay(100)
  }
  const session = await request('POST','/session',{ capabilities: { alwaysMatch: {
    browserName:'chrome', 'goog:chromeOptions': {prefs:{'download.default_directory':directory,'download.prompt_for_download':false}, args:['--headless=new','--window-size=1280,960',
      '--no-first-run','--disable-extensions','--disable-background-networking']}
  } } })
  id = session.sessionId
  phase = 'file navigation'
  await request('POST','/url',{url:location.href})
  if(size)await testModelFile(size,directory,{wait,tap,setFiles,text,type,chrome:session.capabilities.browserVersion,phase:value=>{phase=value}})
  else await testApplication(session)
} catch (error) {
  console.error('::error::Standalone file failed during ' + phase + '. ' + String(error).replace(/[\r\n]/g,' ').slice(0,900))
  process.exitCode = 1
} finally {
  phase = 'closing the temporary browser'
  if (id) await request('DELETE','').catch(()=>{})
  cleanup()
  clearTimeout(watchdog)
}
