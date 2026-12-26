// Browser-native integration tests on a disposable origin. Interact through
// the same controls a reader uses. There is no test mode in the shipped app.
import {smallFiles,smallLesson} from './decoder-fixture.js'
import { checkDevice } from './engine/diagnostics.js'
import { recover, save } from './engine/archive.js'
import { lastState } from './engine/experiment.js'

const frame = document.querySelector('iframe')
const doc = () => frame.contentDocument
const find = s => doc().querySelector(s)
const control = key => find('[data-action="' + key + '"]')
const now = () => performance.now()
const report = { browser: navigator.userAgent, checks: [], timings: {}, status: 'running' }
const result = state => fetch('/workflow-report', { method: 'POST', body: JSON.stringify(state) })
const delay = ms => new Promise(resolve => setTimeout(resolve, ms))
const paint = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
function check(value, label) {
  if (!value) throw Error(label)
  report.checks.push(label)
}
async function until(predicate, label, ms = 60000) {
  const deadline = now() + ms
  while (now() < deadline) {
    if (predicate()) return
    await delay(20)
  }
  throw Error('Timed out at ' + label + '. ' + (find('#alert')?.textContent || '') + ' ' + (find('h1')?.textContent || '') + ' ' +
    (find('#dialog-error')?.textContent || '') + ' ' + (find('#model-alert')?.textContent||'') + ' ' +
    (find('#dialog-problem')?.textContent||'') + ' ' + (find('#model-notice')?.textContent||'') + ' ' + (find('#verification')?.textContent || ''))
}
const click = key => {
  const el = control(key)
  if (!el || el.disabled) throw Error('Unavailable button ' + key)
  el.click()
}
const ready = () => !!find('#screen:not([inert]) #inspector:not([aria-busy]) .analysis')
function set(selector, value) {
  const field = find(selector)
  if (!field) throw Error('Missing ' + selector)
  field.value = value
  field.dispatchEvent(new Event('input', { bubbles: true }))
  field.dispatchEvent(new Event('change', { bubbles: true }))
}
const choose = (k, v) => set('[name="' + k + '"]', String(v))

// Capture the actual browser download blob without writing private fixtures
// into a real user's download directory. The test runs in a fresh profile.
async function download(trigger) {
  const win = frame.contentWindow
  const create = win.URL.createObjectURL, press = win.HTMLAnchorElement.prototype.click
  let blob, name
  win.URL.createObjectURL = file => {
    blob = file
    return create.call(win.URL, file)
  }
  win.HTMLAnchorElement.prototype.click = function () { name = this.download }
  try {
    trigger()
    await until(() => !!name, 'browser download')
    return { name, text: await blob.text() }
  } finally {
    win.URL.createObjectURL = create
    win.HTMLAnchorElement.prototype.click = press
  }
}
function upload(id, name, text) {
  const transfer = new DataTransfer()
  transfer.items.add(new File([text], name, { type: 'application/json' }))
  const field = find(id)
  field.files = transfer.files
  field.dispatchEvent(new Event('change', { bubbles: true }))
}

async function testGpu() {
  if (!navigator.gpu || !(await navigator.gpu.requestAdapter())) {
    report.webgpu = { status: 'unavailable' }
    return
  }
  const result = await checkDevice()
  report.webgpu = { status: result.passed ? 'passed' : 'failed', cases: result.samples, archive:result.archive }
  check(result.passed, 'WebGPU numerical parity')
}

async function stress() {
  // Gate the next recording response. There must be no path for a late
  // recording to replace an experiment started during the fetch.
  await fetch('/workflow-delay')
  const old = doc()
  frame.src = '/?slow#sky'
  await until(() => doc() !== old && control('new'), 'opening gate')
  check(control('new').disabled && !control('guessA'), 'recording fetch cannot overwrite a new experiment')
  await until(() => control('guessA') && !control('new').disabled, 'opening unblocked')
  click('new')
  choose('warmup', 0)
  choose('updates', 4)
  find('#new-form button[value="prepare"]').click()
  await until(() => ready() && control('step'), 'prepared for delayed save')

  // Keep a real IndexedDB write in flight by issuing reads within that same
  // transaction. The app should flag updates made after it took its snapshot.
  const prototype = frame.contentWindow.IDBObjectStore.prototype
  const original = prototype.add
  let writing = false, release = false
  prototype.add = function (value) {
    const request = original.call(this, value)
    writing = true
    const hold = () => {
      if (!release) this.get(value.id).onsuccess = hold
    }
    hold()
    return request
  }
  try {
    click('save')
    await until(() => writing, 'local save starts')
    click('step')
    await until(() => ready() && find('#step').textContent === '1', 'advance during local save')
  } finally {
    release = true
    prototype.add = original
  }
  await until(() => find('#notice').textContent.includes('earlier checkpoint'), 'earlier save notice')
  click('files')
  click('recorded')
  check(!!control('replace') && find('dialog').open, 'newer step remains unsaved')
  click('close')
  click('lab')
  await until(ready, 'return from Files')
  // A failed write must leave the model accessible for portable export.
  prototype.add = function () { throw new DOMException('Simulated full disk', 'QuotaExceededError') }
  try {
    click('save')
    await until(() => !find('#alert').hidden && find('#alert').textContent.includes('Download'), 'storage failure')
    check(!!control('export') && !!control('train'), 'storage failure preserves controls')
  } finally { prototype.add = original }
  click('new')
  set('#source', 'private')
  const boundary = String.fromCodePoint(...Array.from({ length: 255 }, (_, i) => 1000 + i)) + 'abc'.repeat(15)
  set('#corpus', boundary)
  for (const [key, value] of Object.entries({ width: 32, layers: 2, context: 2, batch: 1, seed: 42, warmup: 0, updates: 314 })) {
    choose(key, value)
  }
  check(find('#estimate').textContent.includes('limit'), 'checkpoint reserve included in estimate')
  find('#new-form button[value="start"]').click()
  click('replace')
  await until(() => ready() && !find('#alert').hidden && find('#alert').textContent.includes('budget'), 'budget recovery', 180000)
  const partial = Number(find('#step').textContent)
  check(partial > 0 && partial < 314 && !!control('export'), 'last complete pair remains available at resource limit')
  click('files')
  click('recorded')
  check(!!control('replace') && find('dialog').open, 'partial run protected from replacement')
  click('close')
  click('lab')
  await until(ready, 'open partial run')
  click('save')
  click('saveConfirmed')
  await until(() => !find('dialog').open, 'save near-limit checkpoint', 90000)
  click('files')
  await until(() => find('main').textContent.includes('step ' + partial + ' ·'), 'large saved run in list')
  click('open')
  await until(() => ready() && find('#bar').textContent.includes('Restored'), 'restore near-limit run', 180000)
  check(Number(find('#step').textContent) === partial, 'resource-limited partial run restores')
}

async function studyReplay() {
  const previous=doc()
  frame.src='/?evidence#answers'
  const report=()=>find('#answer-study')
  await until(()=>doc()!==previous && report() && control('replaySeed'),'open answer study')
  check(report().textContent.includes('Seed 70004') && report().textContent.includes('Surprise moved more'),
    'study surfaces the exception before the successful seeds')
  set('#replication-step','512')
  await until(()=>report().textContent.includes('0.008619'),'late replication')
  check(report().textContent.includes('0.005902'),'read the later effect on 32 new probes')
  for (const width of [320,390,768,1366]){
    frame.style.width=width+'px'
    await paint()
    check(doc().documentElement.scrollWidth<=width+1,'answer study fits '+width)
  }
  find('[data-action=omissionSeed][data-seed="70005"]').click()
  await until(()=>control('replaySeed').textContent.includes('70005'),'inspect another seed')
  find('[data-action=omissionSeed][data-seed="70004"]').click()
  await until(()=>control('replaySeed').textContent.includes('70004'),'return to negative seed')
  click('replaySeed')
  await until(()=>find('#teaching .loss-map') && find('#step')?.textContent==='160','reproduce negative comparison',90000)
  const values=JSON.parse((await download(()=>find('[data-teach=download]').click())).text)
  check(values.view.aligned===0 && values.view.surprise===74 &&
    Math.abs(Math.abs(values.selection.masked.probe.loss-values.view.actual.loss)-.003078386987310555)<1e-8,
    'trial fingerprint, trained selector and prediction displacement reproduce')
  click('close')
  frame.style.width='390px'
  await paint()
  check(find('#quick-scrub') && find('#quick-scrub').getBoundingClientRect().bottom<350,
    'model and step controls share the first phone viewport')
  set('#quick-scrub','137')
  await until(()=>ready() && find('#step').textContent==='137','scrub on phone')
  check(find('#scrub').value==='137' && find('#quick-scrub').value==='137',
    'phone and full chart agree on exact checkpoint')
  click('quickNext')
  await until(()=>ready() && find('#step').textContent==='138','step forward on phone')
  click('quickBack')
  await until(()=>ready() && find('#step').textContent==='137','step back on phone')
  check(find('#quick-scrub').value==='137','mobile controls step both ways')
  find('.pick-row-history.A [data-step="136"]').click()
  await until(()=>ready() && find('#step').textContent==='136','seek branch A from history')
  check(find('#spotlight .signal').classList.contains('A'),'history tiles select their own branch')
  const old=doc()
  frame.src='/?direct#answers'
  await until(()=>doc()!==old && !!find('#answer-study'),'open study without a run')
  click('study')
  await until(()=>!!find('#study-form'),'open local search with the built-in copying run')
  check(find('#alert').hidden,'direct study link can start local search')
}

async function teachingWalk() {
  let previous=doc()
  frame.style.width='1366px'
  frame.src='/?one-answer'
  await until(()=>doc()!==previous && control('single'),'start one real training step')
  click('single')
  await until(()=>ready() && find('#step')?.textContent==='1' && !!find('.training-view'),'live update from zero')
  check(!!control('train') && !!control('step') && !!control('teach') &&
    doc().querySelectorAll('.balance i').length===32,'step one shows a real training row and readout gradients')
  click('teach')
  const panel=()=>find('#teaching:not([aria-busy])')
  const option=k=>find('[data-teach="'+k+'"]')
  await until(()=>panel() && !!option('cell'),'trace shared step')
  check(!option('fork') && !!find('#teaching .impact-result.B'),'preview before the first fork')
  click('close')
  click('step')
  await until(()=>ready() && find('#step')?.textContent==='2','second teaching step')
  check(!!find('.training-view') && !!find('.train-change'),'update view follows individual steps')
  previous=doc()
  frame.src='/?trace#sky/76/B/1/1/answer/6'
  await until(()=>doc()!==previous && panel() && !!option('cell'),'linked sky control',90000)
  const current=()=>find('.loss-map button[aria-pressed=true]')
  const result=()=>find('.impact-result.B bdi')?.textContent
  check(current().dataset.slot==='5' && result()==='a' && find('.impact-result.A bdi').textContent==='d',
    'one skipped loss flips d to a on the sky prompt')
  for (const width of [1366,1024,768,390,320]){
    frame.style.width=width+'px'
    await paint()
    const dialog=find('#dialog')
    check(dialog.scrollWidth<=dialog.clientWidth+1 && doc().documentElement.scrollWidth<=width+1,
      'readable training grid and update at '+width)
  }
  frame.style.width='1366px'
  const cursor=now()
  option('scan').click()
  await until(()=>panel() && find('.flip-key'),'all sky targets measured',120000)
  report.timings.skyOmissions=now()-cursor
  const changed=Array.from(doc().querySelectorAll('.loss-map .flip'),el=>Number(el.dataset.slot))
  check(changed.join(',')==='5,12,63','exactly three of 64 omissions change the winner')
  current().dispatchEvent(new frame.contentWindow.KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true}))
  await until(()=>panel() && current()?.dataset.slot==='6','keyboard selects adjacent target')
  check(result()==='d' && !find('.finding').textContent.includes('flips'),'adjacent target leaves pick alone')
  option('cell').click()
  await until(()=>panel() && current()?.dataset.slot==='0','first loss')
  find('.loss-map [data-slot="5"]').click()
  await until(()=>panel() && current()?.dataset.slot==='5','choose loss for fork')
  find('#teach-numbers summary').click()
  set('#weight-channel','3')
  check(find('#channel-values').textContent.includes('Channel 3 feeds') &&
    find('.math-bands').textContent.includes('Without this loss'),'synchronized gradient and masked weight worksheet')
  const raw=await download(()=>option('download').click())
  const sweep=JSON.parse(raw.text)
  check(sweep.effects.length===64 && sweep.selection.masked.hash===sweep.effects[5].hash &&
    sweep.view.originalHash===sweep.view.controlHash,'sweep export binds effects to the reproduced parent')
  option('fork').click()
  set('#omit-steps','3')
  option('run').click()
  await until(()=>ready() && !!find('#pair') && find('#step')?.textContent==='76','follow both alternative histories')
  check(find('#pair').value==='1' && find('.manual-picks .A bdi').textContent==='d' &&
    find('.manual-picks .B bdi').textContent==='a','first step of omission fork matches preview')
  const file=await download(()=>{click('export');click('download')})
  const tree=JSON.parse(file.text)
  check(tree.body.pairs[1].B.rows[1].hash===sweep.effects[5].hash &&
    tree.body.pairs[1].A.rows[1].hash===sweep.view.originalHash,'portable intervention contains matched control and skipped target')
  click('files')
  upload('#import',file.name,file.text)
  if(control('replace')) click('replace')
  await until(()=>ready() && find('#bar').textContent.includes('Restored') && find('#pair')?.value==='1','reopen loss intervention',120000)
  click('settings')
  click('verify')
  await until(()=>find('#verification')?.textContent.includes('states from the seed'),'replay omission fork',120000)
  check(find('#verification').textContent.includes('179 states'),'identical replay of original and alternative histories')
  click('close')
  set('#pair','0')
  await until(()=>ready() && find('#step')?.textContent==='76' && find('#pair')?.value==='0','revisit parent')
  check(find('.manual-picks .B bdi').textContent==='d','restored parent still picks d')
  previous=doc()
  frame.contentWindow.location.hash='#copy/137/B/2/1/answer/96'
  await until(()=>panel() && !!option('scan') && current()?.dataset.slot==='95' && find('#step')?.textContent==='137','load copy control')
  check(doc()===previous && find('#dialog').open,'answer links switch lessons in the same document')
  option('scan').click()
  await until(()=>panel() && find('.flip-key'),'copy scan',120000)
  check(!find('.loss-map .flip') && find('.scan-note').textContent.includes('0 of 96'),'negative result on copying is visible')
  option('weight').click()
  await until(()=>ready() && !!find('.weight-map'),'open measured weight')
  check(find('.details-panel').textContent.includes('readout['),'linked readout and optimizer follow the same channel')
  click('teach')
  await until(()=>panel() && !!option('fork'),'reopen counterfactual from weight')
  option('fork').click()
  set('#omit-steps','4')
  const address=frame.contentWindow.location.hash
  frame.contentWindow.location.hash='#badges'
  await until(()=>frame.contentWindow.location.hash===address,'protect unfinished fork')
  check(find('dialog').open && find('#omit-steps').value==='4','unfinished fork retains its address and proposed steps')
  option('back').click()
  frame.contentWindow.location.hash='#badges'
  await until(()=>!!find('.native-questions'),'open native link over a read-only inspection')
  check(!find('dialog').open && frame.contentWindow.location.hash==='#badges','native link and visible lesson agree')
}

async function networkWalk() {
  const old = doc()
  frame.style.width='1366px'
  frame.style.height='768px'
  frame.src='/?network'
  await until(() => doc()!==old && find('.network .weave') && control('breakpoint'), 'step-zero room')
  check(find('#step').textContent==='0' && find('.prediction-line bdi').textContent==='E',
    'first visit opens on the random prediction')
  const layers = () => doc().querySelectorAll('.stream-layer')
  const pixels = () => find('.token-node canvas').getAttribute('data-map')
  const firstPixels = pixels()
  check(layers().length===2 && doc().querySelectorAll('.stream-input .token-node').length===7 &&
    doc().querySelectorAll('.stream-layer canvas').length===14, 'seven inputs and two measured activation rows')
  check([...doc().querySelectorAll('.network canvas')].every(c=>c.getContext('2d').getImageData(0,0,1,1).data[3]===255),
    'channel strips are painted on first load')
  check(control('reproduce').getBoundingClientRect().bottom < 768 && control('guessB').getBoundingClientRect().bottom<768,
    'start and both predictions on laptop opening')
  const view = kind => find('[data-view="'+kind+'"]').click()
  view('atlas')
  check(doc().querySelectorAll('.tensor-spot canvas').length===15,'all 15 parameter matrices exposed')
  view('arcs')
  check(!!find('.arches') && !!find('.letter'),'single-head focus available from opening')
  view('network')
  click('readModel')
  check(find('#dialog').open && find('#dialog').textContent.includes('logit lens'),'intermediate estimates explained')
  click('close')
  click('breakpoint')
  click('guessA')
  await until(() => ready() && find('#step')?.textContent==='137', 'recording pauses at first difference',95000)
  check(!!control('exchange') && find('.prediction-line bdi').textContent==='H' && pixels()!==firstPixels,
    'recording stops on the actual transition between sampled frames')
  click('reproduce')
  await until(() => ready() && find('#step')?.textContent==='137' && control('train') && !control('train').disabled,
    'live breakpoint before continuation',180000)
  check(find('.prediction-line bdi').textContent==='H' && !!control('exchange'),'live breakpoint agrees with the recorded transition')
  check(!!find('.probability-curve') && doc().querySelectorAll('.pick-tile').length===18 &&
    find('.pick-row-history.B .pick-tile:last-child').textContent.trim()==='H','every-step prediction history reaches exactly 137')
  find('.pick-row-history.B [data-step="136"]').click()
  await until(()=>ready() && find('#step')?.textContent==='136','rewind through the last nine predictions')
  check(find('.prediction-line bdi').textContent==='B','prediction tiles seek the original prompt at the exact step')
  find('[data-field=main]').click()
  check(!find('.pick-tile') && find('.reel .spark').getAttribute('aria-label').includes('sampled every 16'),'chart can return to sampled accuracy')
  find('[data-field=prompt]').click()
  click('first')
  await until(()=>ready() && find('#step')?.textContent==='137','return from prediction history')
  const clipped = () => {
    const box = find('.network-scroll').getBoundingClientRect()
    return [...doc().querySelectorAll('.network .strand-end, .network .layer-name button, .network .peek')]
      .some(el => el.getBoundingClientRect().bottom>box.bottom+1)
  }
  for(const width of [1366,1024,768,390,320]){
    frame.style.width=width+'px'
    await paint()
    check(!clipped() && doc().documentElement.scrollWidth<=width+1, 'complete last layer after pause at '+width)
  }
  frame.style.width='1366px'
  await paint()
  view('atlas')
  click('matrix')
  await until(() => ready() && find('.weight-map'),'jump from live matrix to exact weight')
  check(find('.details-panel').textContent.includes('token['),'tensor selection opens its first coordinate')
  view('network')
  click('step')
  await until(() => ready() && find('#step')?.textContent==='138','single update from the split')
  click('train')
  await until(() => control('tempo') && !control('tempo').disabled && !!find('.stream-stats'),'live transport')
  click('tempo')
  await until(() => control('tempo')?.textContent.includes('12'),'slow the worker')
  const original=control('pause')
  const step=Number(find('#step').textContent)
  await until(() => Number(find('#step').textContent) > step && control('tempo')?.textContent.includes('12'), 'training with live chart')
  check(!!find('.probability-curve') && !!find('.contenders em'),'live probability and previous-step ticks update during training')
  check(original===control('pause') && !!find('.weave') && !!find('.stream-stats'), 'live updates preserve pause target and model view')

  const resumeAt=Number(find('#step').textContent)
  find('[data-field="heads"]').click()
  await until(()=>find('.head-grid .head-sample') && Number(find('#step').textContent)>resumeAt,'watch one-head mutes during training')
  check(!control('headPeak') && find('.head-readout').textContent.includes('Pause to test'),
    'live head analysis only observes and leaves all edits disabled')
  click('pause')
  await until(() => ready() && control('train'),'paused after speed control')
  await until(()=>ready() && find('.head-sites'), 'pause keeps the head measurements and enables a one-position test')
  check(Number(find('#step').textContent)>138 && Number(find('#step').textContent)<640,'paused comparison remains inspectable')
}

async function studioWalk() {
  const old = doc()
  frame.src='/?map#copy/640/B/2/1/view'
  await until(()=>doc()!==old && ready() && find('.sample-field'), 'per-prompt learning map')
  const map = () => find('.sample-field[data-side="B"]')
  check(find('.learning-map').textContent.includes('41 samples') && find('.map-unit.B b').textContent==='28/32',
    'each history contains every measured challenge at the final score')
  const rect = map().getBoundingClientRect()
  map().dispatchEvent(new MouseEvent('click',{bubbles:true,detail:1,clientX:rect.left+rect.width*8.5/41,clientY:rect.top+rect.height*.1}))
  await until(()=>ready() && control('mapReset') && find('#step').textContent==='128','jump to challenge checkpoint')
  const field = find('.map-detail')
  check(field.textContent.includes('Test 4 · step 128') && find('.network .token-node').textContent.trim()===field.querySelector('bdi').textContent[0],
    'map cell opens its measured prompt at the exact checkpoint')
  map().dispatchEvent(new KeyboardEvent('keydown',{bubbles:true,key:'ArrowRight'}))
  await until(()=>ready() && find('#step').textContent==='144','navigate samples with keyboard')
  check(find('.map-detail').textContent.includes('Test 4 · step 144'),'next column follows the actual sampling interval')
  click('mapReset')
  await until(()=>ready() && !control('mapReset') && control('swap'),'return to original input')
  click('new')
  await until(()=>find('#new-form') && control('profile'),'model builder')
  find('[data-profile="deep"]').click()
  check(doc().querySelectorAll('.plan-block').length===4 && find('[name="width"]').value==='64','new profile previews four layers and width 64')
  choose('updates',512)
  check(!control('fitSteps').hidden && find('#estimate').textContent.includes('limit'),'builder warns on an over-budget shape')
  click('fitSteps')
  check(!find('#estimate').textContent.includes('limit') && Number(find('[name=updates]').value)<512,'one-click fit changes training horizon')
  for(const width of [1366,768,390,320]){
    frame.style.width=width+'px'
    frame.style.height='844px'
    await paint()
    const start=find('#new-form button[value=start]').getBoundingClientRect()
    const limit=width<=820?find('#rail').getBoundingClientRect().top:844
    check(start.bottom<=limit+1 && start.top>0 && doc().documentElement.scrollWidth<=width+1,
      'visible launch action on builder at '+width)
  }
  frame.style.width='1240px'
  choose('warmup',0)
  choose('updates',3)
  choose('context',6)
  choose('batch',1)
  find('#optimizer').open=true
  choose('schedule','cosine')
  choose('decay',.01)
  choose('clip',.5)
  choose('ramp',1)
  check(find('#schedule-preview').textContent.includes('0.001600'),'cosine schedule preview uses effective end rates')
  find('#new-form button[value=start]').click()
  await until(()=>ready() && find('#step')?.textContent==='3' && control('fork'),'train wide comparison',150000)
  check(doc().querySelectorAll('.stream-layer').length===4 && !!find('#labScope .prediction-line'), 'custom transformer has the live network view')
  click('update')
  await until(()=>ready() && find('.weight-map'), 'trace AdamW update')
  check(find('.details-panel').textContent.includes('Decay contribution'), 'inspector includes the decoupled decay term')
  const run=await download(()=>{click('export');click('download')})
  const body=JSON.parse(run.text)
  check(body.format==='first-weights/3' && body.body.config.spec.tuning.clip===.5, 'v3 exports explicit optimizer state and schedule')
  click('files')
  await until(()=>find('#import'),'import scheduled training')
  upload('#import','wide.fw.json',run.text)
  await until(()=>control('replace'),'check before replacing wide run')
  click('replace')
  await until(()=>ready() && find('#bar').textContent.includes('Restored'),'scheduled restore',160000)
  click('settings')
  check(find('#dialog').textContent.includes('AdamW') && find('#dialog').textContent.includes('Cosine'),'recovered optimizer settings are visible')
  click('verify')
  await until(()=>find('#verification').textContent.includes('Matched 9 states'), 'scheduled replay')
  click('close')
}

async function adapterWalk() {
  const old=doc()
  frame.src='/?native#lora'
  frame.style.width='1280px'
  const action=k=>find('[data-adapter="'+k+'"]')
  const press=k=>action(k).click()
  await until(()=>doc()!==old && action('play'),'load native example')
  check(find('#adapter-step').textContent==='24' && find('.probe-values').textContent.includes('red'),
    'trained example loads actual adapter measurements')
  press('first')
  check(find('#adapter-step').textContent==='6','first sampled LoRA disagreement')
  press('disable')
  check(find('.probe-values').textContent.includes('white') && find('.adapter-switch').textContent.includes('Adapter off'),
    'frozen probe is the actual adapter-disabled reading')
  press('B')
  press('targetP')
  check(find('.adapter-chart h2').textContent.includes('Probability'),'toggle native metric')
  press('scale')
  await until(()=>find('.adapter-spec')?.textContent.includes('1,009,408,000'),'billion parameter scale example')
  check(find('.adapter-spec').textContent.includes('53,248') && find('#adapter-step').textContent==='8',
    'scale trace distinguishes base weights and trainable parameters')
  set('#adapter-cursor',2)
  check(find('#adapter-step').textContent==='2','scrub observed native steps')
  press('play')
  await until(()=>find('#adapter-step').textContent==='3','advance the recorded adapter run')
  press('play')
  for(const width of [1280,768,390,320]){
    frame.style.width=width+'px'
    await paint()
    check(doc().documentElement.scrollWidth<=width+1,'adapter player fits '+width)
  }
  press('badges')
  await until(()=>find('.native-questions') && !!action('lapse'),'pretrained questions')
  check(find('.adapter-spec').textContent.includes('1,711,376,384') &&
    find('.adapter-spec').textContent.includes('786,432') &&
    find('.native-questions').textContent.includes('B 1/4'),'pretrained result uses the recorded four-question endpoint')
  press('lapse')
  check(find('.native-question').textContent.includes('sun') &&
    find('.probe-values div:first-child bdi').textContent.trim()==='blue' &&
    find('#adapter-step').textContent==='12','one-click rewind to an answer that was later lost')
  find('[data-adapter=lapse][data-sample="5"]').click()
  check(find('.probe-values div:first-child bdi').textContent.trim()==='white' &&
    find('#adapter-step').textContent==='16','loses the sun answer while validation loss falls')
  find('[data-question="3"]').click()
  check(find('.native-question').textContent.includes('leaf') && find('.adapter-chart h2').textContent.includes('Probability'),
    'question drives next token and target probability curve')
  press('disable')
  check(find('.probe-values div:first-child bdi').textContent.trim()==='the','question-specific frozen output')
  for (const width of [320,390,768,1366]){
    frame.style.width=width+'px'
    await paint()
    check(doc().documentElement.scrollWidth<=width+1,'pretrained questions fit '+width)
  }
  const recipe=JSON.parse((await download(()=>press('recipe'))).text)
  check(recipe.rank===8 && recipe.layers===6 && recipe.targets==='qkvo' && !recipe.questions,
    'public LoRA recipe excludes all prompts')
  press('setup')
  check(find('.adapter-memory').textContent.includes('53,248'),'initial rank estimate')
  choose('rank',8)
  check(find('.adapter-memory').textContent.includes('106,496'),'estimator responds to rank')
  const config={model_type:'llama',hidden_size:64,intermediate_size:128,num_attention_heads:4,
    num_hidden_layers:2,num_key_value_heads:2,vocab_size:12,max_position_embeddings:128}
  upload('#native-shape','config.json',JSON.stringify(config))
  await until(()=>find('#native-estimate').textContent.includes('75,584'),'import local dimensions')
  check(find('#native-estimate').textContent.includes('3,584'),'GQA-adjusted trainable weights')
  const payload=await download(()=>find('#native-recipe button.primary').click())
  const cfg=JSON.parse(payload.text)
  check(cfg.rank===8 && cfg.format==='first-weights/lora-1' && !payload.text.includes('llama'),
    'export settings without the local model configuration or file paths')
  for (const width of [320,390,768,1280]){
    frame.style.width=width+'px'
    await paint()
    check(doc().documentElement.scrollWidth<=width+1,'LoRA form fits '+width)
  }
  find('.native-probe-file').open=true
  press('add')
  set('.q-prompt','My custom string')
  set('.q-answer',' green')
  const savedProbes=JSON.parse((await download(()=>press('saveQuestions'))).text)
  check(savedProbes[0].prompt==='My custom string' && savedProbes[0].answer===' green',
    'separate probe export preserves the leading space')
  const settings=await download(()=>find('#native-recipe button.primary').click())
  check(!settings.text.includes('custom string'),'exporting a recipe keeps the private probe file separate')
  press('removeQuestion')
  const content=await (await fetch('./runs/adapters.json')).json()
  content.tokens[9]='<i id="unsafe">word</i>'
  upload('#native-file','trace.json',JSON.stringify(content))
  await until(()=>find('#adapter-status').textContent.includes('Opened a local trace'),'open an actual exported trace')
  check(!find('#unsafe') && find('.probe-values').textContent.includes('<i id="unsafe">'),
    'imported labels remain text')
  content.rows[1].B.targetP=2
  upload('#native-file','bad.json',JSON.stringify(content))
  await until(()=>find('#adapter-status').classList.contains('problem'),'reject invalid score')
  check(find('#adapter-step').textContent==='24','failed trace import preserves working trace')
  press('badges')
  await until(()=>action('reuse'),'load editable pretrained recipe')
  press('reuse')
  check(find('#native-recipe [name=rank]').value==='8' && find('#native-estimate').textContent.includes('786,432'),
    'pretrained recipe and model dimensions populate the builder')
  if(action('follow')){
    const win=frame.contentWindow,previous=win.showOpenFilePicker
    const original=await (await fetch('./runs/badges.json')).json()
    const partial=structuredClone(original)
    partial.rows=partial.rows.slice(0,3)
    delete partial.controlStep
    delete partial.control
    let file=new File([JSON.stringify(partial)],'trace.json',{lastModified:1})
    win.showOpenFilePicker=async()=>[{getFile:async()=>file}]
    try {
      press('follow')
      await until(()=>find('#adapter-status')?.textContent.includes('Following local') && find('#adapter-step')?.textContent==='4','watch synthetic handle')
      file=new File([JSON.stringify(original)],'trace.json',{lastModified:2})
      await until(()=>find('#adapter-status')?.textContent.includes('Training complete'),'finish followed trace')
      check(find('#adapter-step').textContent==='24' && action('follow').textContent.includes('Follow file'),
        'local trace polling follows real observations and stops on completion via a stand-in file handle')
    } finally { win.showOpenFilePicker=previous }
  }
  press('setup')
  find('.native-probe-file').open=true
  press('add')
  set('.q-prompt','in-memory only')
  set('.q-answer',' test')
  choose('rank',7)
  click('new')
  await until(()=>find('#new-form'),'return to builder')
  set('#source','private')
  set('#corpus','private draft for the new run '.repeat(7))
  click('lora')
  await until(()=>action('play'),'visit adapter from draft')
  press('setup')
  check(find('#native-recipe [name=rank]').value==='7' && find('.q-prompt').value==='in-memory only' &&
    find('.q-answer').value===' test' && !frame.contentWindow.location.href.includes('memory'),
    'LoRA draft and private questions survive switching views without entering the address')
  click('new')
  check(find('#corpus').value.startsWith('private draft') && find('#source').value==='private',
    'model builder draft survives switching tools within the tab')
}

async function firstVisit() {
  for (const [i,fragment] of ['#path','#sky/76/B/1/1/answer/6','#badges'].entries()){
    const old=doc()
    frame.style.width=[1366,390,320][i]+'px'
    frame.src='/?visit='+i
    await until(()=>doc()!==old && find('.experiments a'),'first-time experiment shortcuts')
    check(doc().querySelectorAll('.experiments a').length===4 && !find('main').textContent.includes('learned faster') &&
      doc().documentElement.scrollWidth<=parseInt(frame.style.width)+1,'questions fit before playback at '+frame.style.width)
    find('.experiments a[href="'+fragment+'"]').click()
    if(i===0){
      await until(()=>find('#repair .restored strong')?.textContent==='45.9%','start signal test on first visit')
      check(!!find('#repair') && find('#step').textContent==='640','the opening link reaches a measured patch')
    } else if(i===1){
      await until(()=>find('#teaching .impact-result.B'),'start omission on first visit')
      check(find('.impact-result.B bdi').textContent==='a','the opening link skips the specified answer')
    } else {
      await until(()=>find('.native-questions'),'open the recorded language model from a phone')
      check(!!find('.adapter-spec') && find('.adapter-spec').textContent.includes('1,711,376,384'),'the quick link opens the frozen pretrained checkpoint')
    }
  }
  frame.style.width='1366px'
}


// Run the published UI first. Inject the version-pinned checker only into
// these disposable documents, after their real controls and data are ready.
const auditRequested=new URLSearchParams(location.search).has('axe')
const issues=[]
async function audit(state) {
  if(!auditRequested)return
  const win=frame.contentWindow
  if(!win.axe){
    const script=doc().createElement('script')
    const load=new Promise((ok,fail)=>{script.onload=ok;script.onerror=()=>fail(Error('Cannot load accessibility checker'))})
    script.src='/workflow-axe.js'
    doc().head.append(script)
    await load
  }
  await doc().fonts.ready
  await paint()
  const results=await win.axe.run(doc(),{
    runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22a','wcag22aa']},
    resultTypes:['violations']
  })
  report.axe=win.axe.version
  report.accessibility??=[]
  report.accessibility.push({state,passed:results.passes.length,manual:results.incomplete.map(r=>r.id),
    violations:results.violations.map(r=>r.id)})
  for(const v of results.violations)issues.push(state+' '+v.id+' '+v.nodes.length+' × '+
    v.nodes.slice(0,3).map(n=>n.target.join(' ')).join(', ')+' '+v.nodes[0].failureSummary.slice(0,180))
}


async function startupRecovery(){
  await fetch('/workflow-fail-startup')
  const previous=doc()
  frame.src='/?interrupted-start#build'
  await until(()=>doc()!==previous&&find('#startup [role=status]')?.textContent.includes('could not finish'),'startup error message')
  check(!find('#startup-retry').hidden,'a missing module has an explicit reload action')
  const failed=doc()
  find('#startup-retry').click()
  await until(()=>doc()!==failed&&find('.model-top'),'recover the same route after a failure')
  const frames=()=>frame.contentWindow.performance.getEntriesByType('resource').filter(e=>e.name.endsWith('/runs/frames.js'))
  check(frame.contentWindow.location.hash==='#build'&&frames().length===0,'direct Build skips the character training previews')
  click('lab')
  await until(()=>find('.v-preview')&&control('guessA'),'open the recording from direct Build')
  check(frames().length===1,'opening the lab loads the deferred training preview once')
}

async function classifierWalk(){
  const old=doc()
  frame.style.cssText='width:1366px;height:900px'
  frame.src='/?inbox#build'
  const action=k=>find('[data-build="'+k+'"]')
  const status=()=>find('#model-notice')?.textContent||''
  const score=()=>find('.model-top')?.textContent||''
  const press=async k=>{
    const el=action(k)
    if(!el||el.disabled||el.hidden)throw Error('Unavailable builder action '+k+' '+status()+' '+(find('#model-alert')?.textContent||''))
    el.click()
    await paint()
  }
  const complete=()=>status().includes('Training complete')&&!action('export')?.disabled
  const bounds=(w)=>doc().documentElement.scrollWidth<=w+1&&
    find('#rail [aria-current]')?.getBoundingClientRect().width>0&&
    find('#rail').scrollWidth<=find('#rail').clientWidth+1
  await until(()=>doc()!==old&&find('.model-top'),'initial classifier')
  check(find('#model-dataset').textContent.includes('144 messages') && find('#model-result').textContent.includes('Random weights')&&
    action('test').disabled&&action('export').disabled,'build starts with the inbox, untrained weights and sealed test results')
  await doc().fonts.ready
  for(const w of [1366,1191,1051,981,920,851,821,768,610,390,320]){
    frame.style.width=w+'px'
    await paint()
    check(bounds(w),'classifier fits '+w+'px, actual '+doc().documentElement.scrollWidth+'px')
    if(w===390||w===320){
      const bottom=find('.model-top').getBoundingClientRect().bottom
      check(bottom>0&&bottom<640&&action('train').getBoundingClientRect().bottom<350,
        'train action and live label fit on phone '+w+'px, label bottom '+Math.ceil(bottom))
      await press('setup')
      check(action('rows').getBoundingClientRect().height>0&&action('edit').getBoundingClientRect().height>0&&bounds(w),'phone training details expand without clipping at '+w)
      await press('setup')
    }
    if([1366,390].includes(w))await audit('new classifier '+w)
  }
  frame.style.width='1366px'
  await press('step')
  await until(()=>status().includes('Paused at epoch 1.')&&!action('save').disabled,'one complete epoch')
  const saved=await download(()=>action('save').click())
  check(JSON.parse(saved.text).body.runs[0].epoch===1&&saved.name.endsWith('.fwproject.json'),'paused training project contains the first epoch')
  await press('train')
  await until(()=>find('progress').value>12,'resume classifier')
  await press('train')
  await until(()=>!action('save').disabled,'pause classifier')
  check(!complete()&&action('train').textContent.includes('Resume'),'an in-flight group stops before the end')
  upload('#model-file','broken.json','{"format":"broken"}')
  await until(()=>!find('#model-alert').hidden,'invalid project warning')
  check(find('progress').value>12&&!action('save').disabled,'invalid file preserves the active classifier')
  upload('#model-file',saved.name,saved.text)
  await until(()=>status().includes('Paused at epoch 1.')&&!action('train').disabled,'recover classifier')
  set('#model-message','My card was charged twice for a single order')
  const start=now()
  await press('train')
  await until(complete,'inbox training')
  report.timings.classifierResumeMs=now()-start
  check(status().includes('epoch 5.')&&score().includes('Billing')&&score().includes('97.4%')&&find('#model-table').textContent.includes('20/24'),
    'validation selects epoch five and the probe gets Billing')
  const learned=score()
  check(find('.message-legend')?.textContent.includes('97.4%')&&find('.model-lines svg').querySelectorAll('circle').length===17,
    'message history shows the measured probability at all saved epochs')
  await press('replay')
  await until(()=>find('#model-epoch').textContent.includes('Epoch 0 /'),'learning replay begins at initialization')
  check(score().includes('Account')&&status().includes('Replay'),'playback restores the actual untrained classifier')
  await until(()=>find('#model-epoch').textContent.includes('Epoch 1 /'),'advance to first saved epoch')
  await press('replay')
  const at=find('#model-epoch').textContent
  await delay(620)
  check(find('#model-epoch').textContent===at&&action('replay').dataset.playing==='false'&&
    find('progress').value===192,'pause playback leaves the full trained history available')
  const jump=Number(action('event').dataset.epoch)
  await press('event')
  await until(()=>find('#model-epoch').textContent==='Epoch '+jump+' / 16'&&!action('best').disabled,'jump to measured label change')
  await press('best')
  await until(()=>score()===learned&&!action('why').disabled,'return from message event')
  check(doc().querySelectorAll('.prefix-labels button').length===9,'nine measured prefix predictions')
  await press('prefix')
  check(score()!==learned&&action('prefix').getAttribute('aria-pressed')==='true','the selected prefix controls the legend')
  await press('why')
  await until(()=>find('.word-impact'),'word deletion')
  check(find('.word-impact').textContent.includes('charged')&&score()===learned,'the original message is scored and ablated one word at a time')
  await audit('remove a word')
  await press('close')
  set('#model-time','0')
  await until(()=>find('#model-result').textContent.includes('Random weights'),'rewind classifier')
  check(score()!==learned&&action('export').disabled,'rewind to initialization changes the distribution')
  await press('best')
  await until(()=>score()===learned&&!action('export').disabled,'return to best')
  await press('loss')
  check(find('.curve-legend').textContent.includes('Training'),'training and validation loss share the epoch cursor')
  await press('trace')
  await until(()=>find('#trace-select'),'inbox step scan')
  check(find('[name="trace-step"]').value==='10'&&find('.label-trace').textContent.includes('2 of 8')&&
    find('.label-trace .scale-pair').textContent.includes('Returns'),'epoch one changes to Returns on step 10 and two labels individually reverse that winner')
  await audit('training label intervention')
  set('[name=skip-row]','114')
  check(find('#skip-result').textContent.includes('Without row 114')&&find('#skip-result').textContent.includes('Account'),
    'switching off row 114 shows the matched prediction')
  const previousRun=score()
  find('[data-follow]').click()
  await until(()=>find('.after-label [data-return]'),'start paired label histories')
  find('.after-label [data-return]').click()
  check(!find('.after-label')&&find('[name=skip-row]').value==='114','cancelling preserves the selection and working model')
  find('[data-follow]').click()
  await until(()=>find('[data-moment="17"]'),'row 114 later disagrees',120000)
  find('[data-moment="17"]').click()
  const following=()=>find('.after-label input[type=range]')
  check(following().value==='17'&&following().getAttribute('aria-valuetext').includes('Delivery')&&
    find('.after-label .scale-pair').textContent.includes('Returns'),'the delayed split restores the correct pair of predictions')
  await audit('one label across later updates')
  check(find('[data-link]').hidden&&frame.contentWindow.location.hash==='#build','a private project cannot create a public history link')
  find('.after-label details summary').click()
  const pairFile=await download(()=>find('[data-after-save]').click())
  const savedPath=JSON.parse(pairFile.text)
  check(savedPath.later.count===1&&savedPath.later.first===17&&savedPath.checked.length===16&&
    savedPath.points.length===184&&savedPath.nextExposure===22&&!pairFile.text.includes('My card')&&!pairFile.text.includes('Returns'),
    'paired history checks every control epoch and its export excludes text and names')
  find('[data-return]').click()
  check(doc().activeElement===find('[data-follow]')&&score()===previousRun,'returning to labels restores focus and the original score')
  find('[data-skip=undo]').click()
  check(find('#skip-result').textContent.includes('Step 9'),'undo returns to the unmodified transition')
  const traceFile=await download(()=>action('trace-json').click())
  const trace=JSON.parse(traceFile.text)
  check(!traceFile.text.includes('My card')&&trace.results.filter(row=>row.flip).map(r=>r.row).sort().join(',')==='113,114',
    'numerical label trace omits message text and identifies both reversing labels')
  set('[name=trace-step]','6')
  find('#trace-select button').click()
  await until(()=>find('.label-trace .scale-pair')?.textContent.includes('Step 6'),'inspect another batch')
  await press('trace-fork')
  check(find('#model-fork-form [name=epoch]').value==='0','intervention carries the correct replay start into fork setup')
  await press('close')
  check(score()===learned&&find('progress').value===192,'analysis leaves the original training intact')
  await press('validation')
  await until(()=>action('cell'),'per-label scores and confusion matrix')
  await press('wrong')
  await until(()=>doc().querySelectorAll('[data-build=read]').length===4,'the four validation errors')
  await press('close')
  await press('batch')
  set('#batch-messages','My card was charged twice for a single order\nzzzzqyxxxx')
  find('#model-batch button.primary').click()
  await until(()=>!action('predictions').disabled,'batch scored')
  const csv=await download(()=>action('predictions').click())
  check(csv.text.includes('Billing')&&csv.text.includes('No known words')&&csv.text.trim().split('\n').length===3,'batch CSV includes the unknown message review reason')
  await press('close')
  await press('export')
  await audit('export a classifier')
  set('#review-label','Billing')
  const module=await download(()=>find('[data-kind=module]').click())
  check(module.name.endsWith('.mjs')&&module.text.includes('export default predict')&&module.text.includes('"reviewLabel":"Billing"')&&!module.text.includes('I forgot my password'),'exported predictor has no original training messages')
  find('[data-algorithm=bayes]').click()
  await until(()=>find('[data-algorithm=bayes][aria-pressed=true]:enabled'),'select Bayes')
  check(find('#model-table').textContent.includes('24/24')&&find('#model-time').disabled,'the word model uses all training rows and has no epoch cursor')
  await press('test')
  check(!find('.model-row-list')&&!!action('confirm-test'),'test inspection requires a separate decision')
  await press('confirm-test')
  await until(()=>find('.model-row-list'),'inbox test')
  check(doc().querySelectorAll('[data-build=read]').length===24,'final evaluation includes exactly the 24 reserved messages')
  await press('close')
  find('[data-algorithm=transformer]').click()
  await until(()=>!action('fork').disabled&&score()===learned,'transformer after test')
  await press('rows')
  await until(()=>action('omit'),'training examples')
  await press('omit')
  set('#model-fork-form [name=epoch]','15')
  find('#model-fork-form button.primary').click()
  await until(()=>complete()&&!action('original').hidden,'trained fork')
  const fork=JSON.parse((await download(()=>action('save').click())).text)
  check(fork.body.runs.length===2&&fork.body.runs[1].treatment.kind==='omit'&&fork.body.view.testUsed&&fork.body.view.reviewLabel==='Billing','matched omission keeps both histories and test disclosure')
  await press('original')
  await press('confirm-original')
  await until(()=>action('original').hidden&&!action('best').disabled,'restore the original model')
  await until(()=>score()===learned&&find('#model-epoch').textContent.includes('Epoch 5 /'),'restored original prediction and selected epoch')
  click('guide')
  await until(()=>find('.field-guide'),'leave classifier')
  click('build')
  await until(()=>score()===learned,'resident model')
  check(complete()&&action('test').textContent==='Review test','model survives navigation without losing the test disclosure')
  frame.style.width='390px'
  await paint()
  await audit('trained classifier phone')
  await press('settings')
  await audit('configure classifier phone')
  check(find('#model-settings-form [name=seed]').value==='42','training settings reflect the opened project')
  await press('close')
  await press('native')
  check(find('#scale-compare')?.textContent.includes('SmolLM2-1.7B')&&find('#scale-comparison')?.textContent.includes('Adapters off'),'public adapter intervention compares with the same label head')
  await audit('pretrained comparison phone')
  for(const w of [320,390,768,1366]){
    frame.style.width=w+'px'
    await paint()
    const modal=find('#model-dialog')
    const boxes=[...doc().querySelectorAll('#scale .scale-tabs button')].map(b=>b.getBoundingClientRect())
    const prediction=find('#scale-comparison .scale-pair').getBoundingClientRect()
    check(modal.scrollWidth<=modal.clientWidth+1&&Math.max(...boxes.map(b=>b.top))-Math.min(...boxes.map(b=>b.top))<3&&
      prediction.bottom<modal.getBoundingClientRect().bottom,'adapter comparison fits at '+w+'px with all actions in view')
  }
  frame.style.width='390px'
  const priorEpoch=find('#scale-comparison').textContent
  check(priorEpoch.includes('Returns')&&priorEpoch.includes('Billing'),'recorded joint intervention reproduces a changed label')
  find('#scale [data-size="1"]').click()
  check(find('#scale-comparison').textContent!==priorEpoch,'size switch updates the measured control')
  find('#scale [data-part=train]').click()
  set('#scale [name=scale-rank]','4')
  check(find('#scale-command').textContent.includes('--rank 4')&&find('#scale-command').textContent.includes('native.classify export'),'configured commands use the selected training capacity')
  await audit('pretrained configuration phone')
  check(!!find('#model-dialog [data-kind=data]')&&find('#model-dialog').textContent.includes('python -m native.classify'),'a real export and command connect to the native trainer')
  const examples=await download(()=>find('#model-dialog [data-kind=data]').click())
  check(examples.name==='training.examples.jsonl'&&examples.text.trim().split('\n').length===144&&find('#model-dialog').open,'a local training download leaves setup instructions in view')
  find('#scale [data-part=test]').click()
  await audit('local adapter files phone')
  find('#scale [data-scale=check]').click()
  check(find('#scale-state').textContent.includes('Select all three')&&!find('#scale-input').disabled,'missing base files keep the input usable')
  await press('close')
  await press('data')
  await audit('import messages phone')
  set('#model-input','text,label\nrepeat,positive\nrepeat,negative')
  find('#model-input-form button.primary').click()
  await until(()=>!find('#dialog-problem')?.hidden,'reject two different labels for the same message')
  check(!!find('#dialog-problem')&&score()===learned,'bad CSV leaves a working classifier open')
  set('#model-input','text,label\napple red,fruit\napple crisp,fruit\nbook blue,object\nbook cover,object')
  find('#model-input-form button.primary').click()
  await until(()=>!find('#model-dialog').open&&find('#model-dataset').textContent.includes('4 messages'),'custom CSV prepared')
  check(!find('.model-top')&&!find('#model-message').value&&!find('#model-message').placeholder.includes('apple'),
    'a fresh dataset clears the stale prediction and keeps training text out of the placeholder')
  set('#model-message','apple book')
  await until(()=>find('.model-top')&&find('.model-bars')?.textContent.includes('fruit'),'probe new dataset')
  check(doc().querySelectorAll('.model-bars li').length===2&&action('test').disabled,'custom labels replace the inbox and small splits omit the test')
  const buildDocument=doc()
  frame.src='/?recorded-inbox#build/scale'
  await until(()=>doc()!==buildDocument&&find('#model-dialog[open] #scale-comparison'),'direct larger classifier link')
  check(find('#scale-comparison').textContent.includes('Billing'),'shared model comparison opens at the measured intervention')
  await press('close')
  check(frame.contentWindow.location.hash==='#build','dismiss comparison without leaving the builder')
  const comparisonDocument=doc()
  frame.src='/?shared-replay#build/trace'
  await until(()=>doc()!==comparisonDocument&&find('#model-dialog[open] #inbox-replay'),'direct recording link')
  check(find('#skip-result').textContent.includes('Step 10')&&find('#skip-result').textContent.includes('Returns')&&
    !frame.contentWindow.performance.getEntriesByType('resource').some(e=>e.name.endsWith('/runs/frames.js')),
    'a first visit to the label experiment opens the right update without character previews')
  await press('close')
  check(frame.contentWindow.location.hash==='#build','closing the direct replay returns to Build')
  await press('recorded')
  await audit('public label replay phone')
  find('[data-skip-row="114"]').click()
  check(find('#skip-result').textContent.includes('Without row 114')&&find('#skip-result').textContent.includes('changed'),
    'the recorded experiment offers the same intervention before fitting a model')
  find('[data-skip-row="16"]').click()
  check(find('#skip-result').textContent.includes('stayed the same'),'row 16 has no immediate winner change')
  find('[data-follow]').click()
  await until(()=>find('[data-moment="20"]'),'recorded later split')
  check(find('.after-status').textContent.includes('Recorded')&&find('.after-label input[type=range]').value==='20',
    'the public comparison lands on the later disagreement without training')
  const pairedStart=now()
  find('.after-label [data-confirm]').click()
  await until(()=>find('.after-status')?.textContent.includes('Both histories reproduced'),'live follow-up from recorded label',120000)
  report.timings.afterLabelMs=now()-pairedStart
  const cursor=()=>find('.after-label input[type=range]')
  check(find('.after-status').textContent.includes('Only step 20 differs')&&find('[data-moment="16"]'),
    'one delayed disagreement after the row returns at step 16')
  find('[data-moment="20"]').click()
  check(cursor().value==='20'&&cursor().getAttribute('aria-valuetext').includes('Original Billing')&&
    cursor().getAttribute('aria-valuetext').includes('Skipped once Delivery')&&
    find('.gap-title span').textContent.includes('1.54%'),'row 16 separates Billing and Delivery at step 20')
  find('.gap-title button').click()
  check(cursor().max==='192'&&cursor().value==='20','zoom out to all steps without changing the selected decision')
  find('.gap-title button').click()
  check(+cursor().max<192&&cursor().value==='20','zoom in on a narrow disagreement')
  set('.after-label input[type=range]','21')
  check(find('.gap-title span').textContent.includes('Step 21')&&!cursor().getAttribute('aria-valuetext').includes('Delivery'),
    'one more identical update brings the labels back together')
  find('.after-label details summary').click()
  for(const width of [390,320]){
    frame.style.width=width+'px'
    await paint()
    check(find('#model-dialog').scrollWidth<=find('#model-dialog').clientWidth+1&&bounds(width),
      'single-label replay and complete score table fit '+width+'px')
  }
  await audit('later disagreement on a narrow screen')
  frame.style.width='390px'
  find('.after-label [data-return]').click()
  check(find('[name=skip-row]').value==='16','return to the selected training label')
  find('[data-rerun]').click()
  await until(()=>find('#inbox-status')?.textContent.includes('Matched 84 probabilities'),'rebuild all 192 steps and local omissions')
  const reproduced=await download(()=>find('[data-save-replay]').click())
  check(JSON.parse(reproduced.text).body.view.epoch===5&&JSON.parse(reproduced.text).body.rows.length===144,
    'public reproduction saves the selected checkpoint and original dataset')
  await press('close')
  check(find('progress').value===0&&action('train').textContent.includes('Train model'),'public replay never overwrites the current project')
  const linkDocument=doc()
  frame.src='/?paired#build/trace/16/20'
  await until(()=>doc()!==linkDocument&&find('.after-label [data-moment="20"][aria-pressed=true]'),'share the exact later disagreement')
  check(cursor().getAttribute('aria-valuetext').includes('Original Billing')&&
    cursor().getAttribute('aria-valuetext').includes('Skipped once Delivery')&&find('[name=skip-row]').value==='16',
    'a public step link reopens the correct omitted answer and both labels')
  check(find('.after-case').textContent.includes('password is incorrect')&&find('.after-case').textContent.includes('charged twice')&&
    find('#model-dialog-title').textContent.includes('row 16'),'a shared history explains which label was skipped and which message is tested')
  find('[data-moment="21"]').click()
  await until(()=>frame.contentWindow.location.hash==='#build/trace/16/21','follow selected step in public URL')
  await press('close')
  check(frame.contentWindow.location.hash==='#build'&&find('progress').value===0,
    'close a linked comparison without changing the training project')
  frame.style.width='1366px'
}

async function worldWalk(){
  const old=doc()
  frame.style.width='1280px'
  frame.style.height='900px'
  frame.src='/?vela'
  await until(()=>doc()!==old&&find('.v-preview'),'Vela from first visit')
  find('.v-preview').click()
  const s=k=>find('[data-studio="'+k+'"]')
  const value=()=>Number(find('#v-scrub')?.value)
  const words=()=>[...doc().querySelectorAll('#v-picks bdi')].map(el=>el.textContent).join(',')
  const press=async key=>{
    const b=s(key)
    if(!b||b.disabled||b.hidden)throw Error('Unavailable Studio command '+key)
    b.click()
    await paint()
  }
  await until(()=>find('#v-progress')?.textContent.includes('0 / 64'),'1.7B training panel')
  check(words()==='a,a,a,a'&&find('#v-now').dataset.colors==='-1,-1,-1,-1',
    'all initial winning tokens come from the full vocabulary')
  await audit('Vela start')
  for(const w of [1440,1130,1024,900,821,768,600,430,390,360,320]){
    frame.style.width=w+'px'
    await paint()
    check(doc().documentElement.scrollWidth<=w+1 && s('go').getBoundingClientRect().right<=w+1,
      'world editor fits '+w)
    if(w===390)check(s('go').getBoundingClientRect().bottom<find('#rail').getBoundingClientRect().top,
      'train action stays visible on the first phone screen')
  }
  frame.style.width='390px'
  await audit('Vela phone')
  await press('go')
  await until(()=>value()>1,'adapter training underway')
  await press('go')
  const at=value()
  await delay(280)
  check(value()===at&&at<64,'local adapter training pauses')
  await press('end')
  await until(()=>value()===64,'full adapter train')
  check(words()==='pink,purple,yellow,black'&&find('#v-want').dataset.colors===find('#v-now').dataset.colors,
    'the image reflects the four learned next tokens')
  check(find('.v-side.B').textContent.includes('5/8')&&find('.v-side.A').textContent.includes('8/8'),
    'novel Vela prompts reveal a transfer cost')
  const drawer=find('#v-channels')
  drawer.open=true
  await until(()=>find('#v-component code'),'2,048-channel decomposition')
  const beforeMute=find('#v-muted').textContent
  const mute=find('[data-channel="mute"]')
  mute.click()
  await until(()=>mute.getAttribute('aria-pressed')==='true','temporary channel mute')
  check(find('#v-muted').textContent.includes('points')&&value()===64,'channel test reports a local effect')
  mute.click()
  check(find('#v-muted').textContent===beforeMute,'restoring a channel returns the original readout')
  set('#v-channel-range',2048)
  await until(()=>find('#v-channel').value==='2048','last channel by keyboard')
  check(doc().documentElement.scrollWidth<=391&&drawer.scrollWidth<=drawer.clientWidth+1&&
    find('#v-channels canvas').clientWidth>=drawer.clientWidth*.94&&mute.getBoundingClientRect().height<60,
    'channel grids fit the phone without hidden horizontal overflow or stretched controls')
  set('#v-channel',2049)
  check(!find('#v-channel-error').hidden&&find('#v-channel').getAttribute('aria-invalid')==='true'&&mute.disabled,
    'an impossible coordinate cannot mute the previous selection')
  set('#v-channel-range',2047)
  await until(()=>find('#v-channel').value==='2047'&&!mute.disabled,'pick a channel after a range error')
  check(find('#v-channel-error').hidden&&!find('#v-channel').hasAttribute('aria-invalid'),'slider fixes a mistyped channel')
  mute.click()
  check(find('#v-channel-status').textContent.includes('Channel 2047 muted.'),'announces the selected channel and local effect')
  mute.click()
  set('#v-channel','')
  check(mute.disabled&&!find('#v-channel-error').hidden,'blank coordinates cannot reuse a previous channel')
  find('[data-channel="peak"]').click()
  await until(()=>find('#v-channel').value!==''&&!mute.disabled&&find('#v-channel-error').hidden,'recover with the largest contribution')
  await audit('channel inspector')
  drawer.open=false
  await press('challenge')
  await until(()=>find('#v-matched .v-match'),'32 extra questions')
  check(find('#v-scores').textContent.includes('15/16')&&find('#v-scores').textContent.includes('9/16'),
    'eight-prompt intervention changes held-out predictions')
  set('#v-rule','parallel')
  await until(()=>find('#v-scores').textContent.includes('Skip everyone'),'third model from same seed')
  set('#v-question',15)
  await paint()
  check(find('#v-matched').textContent.includes('snow'),'switch between paired transfer questions')
  await audit('phone transfer')
  await press('return')
  await press('test')
  await press('test')
  check(words()==='blue,blue,green,white','B keeps the four protected predictions')
  await press('side')
  check(words()!=='blue,blue,green,white','A changes the Earth prompts')
  await press('test')
  find('.v-side.B').click()
  await paint()
  check(find('#v-progress-note').textContent.includes('4 unseen'),'new Earth prompts expose failure')
  set('#v-prompt',0)
  await paint()
  await press('why')
  await until(()=>s('omit'),'explain adapter margin')
  await press('omit')
  await until(()=>s('adopt'),'matched adapter omission')
  check(find('#v-replay').textContent.includes('percentage points'),'quantified leave-one-out response')
  await audit('Vela replay')
  await press('adopt')
  await until(()=>find('.v-mask'),'keep omission')
  await press('undo')
  await until(()=>!find('.v-mask'),'undo omission')
  await press('split')
  await until(()=>value()>0&&value()<64,'visit first different guesses')
  const split=value()
  const current=words()
  await press('share')
  const url=find('#v-address').value
  check(url.includes('#studio/1/6735/')&&url.endsWith('/'+split+'/B/0/-1'),'bounded replay coordinates')
  const file=await download(()=>s('save').click())
  const zip=await download(()=>s('download').click())
  check(zip.name.endsWith('.zip')&&zip.text.startsWith('PK')&&zip.text.includes('adapter_model.safetensors')
    &&!zip.text.includes('On Vela,'),'standard adapter ZIP with no raw prompt text')
  set('[data-lesson="0"]',1)
  await until(()=>value()===0,'reconfigure Vela')
  check(find('#v-want').dataset.colors.startsWith('1,'),'changing sky resets training')
  upload('#v-file','damaged.json',file.text.replace('On Vela','On Earth'))
  await until(()=>find('#v-warning')?.textContent.includes('damaged'),'reject modified lesson')
  check(value()===0&&find('[data-lesson="0"]').value==='1','failed lesson opening leaves current session intact')
  upload('#v-file',file.name,file.text)
  await until(()=>value()===split&&!s('share'),'restore saved adapter lesson')
  check(words()===current&&!frame.contentWindow.location.href.includes('On Vela'),'file restores without exposing prompt text')
  await press('end')
  await until(()=>value()===64,'resume trained adapter')
  click('guide')
  await paint()
  const worksheet=find('.field-guide a[download]')
  check(worksheet?.getAttribute('href')==='assets/workshop.pdf'&&find('#guide-world').dataset.colors==='6,7,3,5',
    'guide connects two hands-on experiments with the print worksheet')
  check([...doc().querySelectorAll('.guide-start')].map(a=>a.hash).join(',')==='#copy,#studio',
    'guide starts at the public lessons without including local settings')
  const topics=[...doc().querySelectorAll('.guide-reference details')]
  for(const topic of topics)topic.open=true
  for(const w of [320,390,768,1024,1366]){
    frame.style.width=w+'px'
    await paint()
    check(doc().documentElement.scrollWidth<=w+1&&find('.guide-split').scrollWidth<=find('.guide-split').clientWidth+1,
      'guide fits at '+w+' with all explanations open')
    if(w===390||w===1366)await audit('field guide '+w)
  }
  frame.style.width='390px'
  await paint()
  click('studio')
  await until(()=>value()===64,'restore in-tab adapter after navigation')
  check(words()==='pink,purple,yellow,black','continued adapter matches before and after navigation')
  frame.contentWindow.location.hash=new URL(url).hash
  await until(()=>value()===split&&s('share'),'open public link while retaining previous local work')
  check(words()===current,'public coordinates reproduce the same predictions')
  find('.v-options').open=true
  set('#v-config [name="steps"]',14)
  set('#v-config [name="rank"]',3)
  find('#v-config button').click()
  await until(()=>find('#v-scrub')?.max==='14','rank and step controls')
  await press('end')
  await until(()=>value()===14,'custom 1.7B lesson')
  await press('previous')
  await until(()=>value()===64&&!s('share'),'return to private lesson')
  check(find('#v-now')&&!find('#v-address'),'verified Vela import recovers its artwork without opening sharing')
  await press('own')
  const tool=k=>find('[data-decoder="'+k+'"]')
  await until(()=>find('#decoder-form'),'open local checkpoint panel')
  await audit('local model')
  const loadLocal=(fixture)=>{
    const selection=new DataTransfer()
    for(const [id,name] of [['weights','model.safetensors'],['config','config.json'],['tokenizer','tokenizer.json']])
      selection.items.add(new File([fixture[id]],name))
    const files=find('#decoder-files')
    files.files=selection.files
    files.dispatchEvent(new Event('change',{bubbles:true}))
  }
  set('#decoder-mode','file')
  upload('#decoder-lesson','lesson.json',JSON.stringify(smallLesson()))
  loadLocal(smallFiles({hidden:64}))
  find('#decoder-check').click()
  await until(()=>!find('#decoder-alert').hidden,'reject incompatible checkpoint')
  check(!find('#decoder-form').inert,'rejected upload unlocks model inputs')
  loadLocal(smallFiles({dtype:'BF16'}))
  find('#decoder-check').click()
  await until(()=>!tool('run').hidden&&!find('#decoder-review').hidden,'local checkpoint preflight')
  check(find('#decoder-ready').textContent.includes('3,272'),'file inspection counts actual tensors')
  tool('cancel').click()
  check(find('#decoder-review').hidden&&!find('#decoder-form').inert,'cancel loading before inference')
  find('#decoder-check').click()
  await until(()=>!tool('run').hidden&&!find('#decoder-review').hidden,'repeat preflight')
  tool('run').click()
  await until(()=>!find('#decoder-finish').hidden,'local inference through worker')
  check(find('#decoder-layer').max==='2'&&Number.isFinite(Number(find('#decoder-value').textContent)),
    'read per-layer last-token activations')
  const measured=await download(()=>tool('download').click())
  check(JSON.parse(measured.text).rows.length===8,'save portable private measurements')
  await audit('measured model')
  tool('use').click()
  await until(()=>find('h1').textContent==='Tiny'&&s('go'),'load local prompts into same trainer')
  check(find('#v-config [name=rate]').value==='0.125'&&!s('share'),'smaller rate and no link for private lesson')
  await press('end')
  await until(()=>value()===96,'local dual training after forward pass')
  check(!frame.contentWindow.location.href.includes('cat')&&!find('#v-now')&&!s('share'),
    'local prompts never appear in the URL or public illustration')
  await press('previous')
  await until(()=>find('#v-now')&&value()===64&&!s('share'),'retained earlier local lesson')
  frame.contentWindow.location.hash='#studio/lunar/135'
  await until(()=>find('[data-size="135"][aria-pressed="true"]')&&value()===0,'open 135M badge model')
  await press('end')
  await until(()=>value()===96&&find('#v-component code'),'train smaller badge model')
  check(s('split').textContent.includes('11'),'135M first split')
  const beforeSize=words()
  find('[data-size="1700"]').click()
  await until(()=>find('[data-size="1700"][aria-pressed="true"]')&&value()===96,'switch to 1.7B at same step')
  check(words()===beforeSize&&s('split').textContent.includes('22'),'same badge answers and different first split')
  await press('share')
  check(find('#v-address').value.endsWith('#studio/lunar/1700/20/42/8/0.125/0.8/96/96/B/0/-1'),
    'model size is pinned in the public link')
  frame.style.width='1280px'
  await paint()
  const channels=find('#v-channels')
  check(channels.scrollWidth<=channels.clientWidth+1&&find('.v-grids').clientWidth>=channels.clientWidth*.96&&
    find('[data-channel="peak"]').getBoundingClientRect().height<60,'the two channel maps span the desktop inspector')
  await audit('badge comparison')
  frame.style.width='320px'
  await paint()
  check(doc().documentElement.scrollWidth<=321,'badge comparison and live matrices fit a narrow screen')
  frame.style.width='1280px'
}

async function recipeWalk() {
  const old=doc()
  frame.style.width='1280px'
  frame.src='/?recipes'
  await until(()=>doc()!==old && control('new') && control('guessA'),'opening builder for portable recipes')
  click('new')
  await until(()=>control('recipeFile'),'open a training recipe')
  set('#source','separate')
  set('#corpus','abcdaßa🦀'.repeat(9))
  set('#validation','abcaßΔ🦀'.repeat(4))
  choose('prompt','a')
  choose('tests','ab\nabz')
  choose('width','9')
  choose('heads','3')
  choose('context','4')
  choose('warmup','1')
  choose('updates','3')
  find('#optimizer').open=true
  choose('duration','27')
  choose('schedule','cosine')
  check(find('#data-evidence').textContent.includes('Row 2') && find('#split').textContent.includes('unseen'),
    'preview checks challenge alphabet and reports a novel validation character')
  choose('tests','ab\nac')
  check(find('#data-evidence').textContent.includes('1 of 2') && find('#data-evidence').textContent.includes('27 completed'),
    'builder counts real continuations and flags direct test overlap')
  click('recipeFile')
  const item=k=>find('#dialog[open] [data-recipe="'+k+'"]')
  await audit('recipe export')
  const file=await download(()=>item('export').click())
  const options=JSON.parse(file.text)
  check(file.name==='first-weights.recipe.json' && options.texts.validation==='abcaßΔ🦀'.repeat(4) &&
    options.spec.tuning.end===27 && options.privateText && !options.stem,'portable recipe preserves the explicit split and omits checkpoints')
  choose('title','Preserve this draft')
  click('recipeFile')
  upload('#recipe-file','broken.recipe.json','{"bad": not JSON}')
  await until(()=>!find('#dialog-error').hidden,'invalid recipe rejected')
  check(!item('apply') && find('[name=title]').value==='Preserve this draft','malformed recipe leaves the builder untouched')
  upload('#recipe-file',file.name,file.text)
  await until(()=>item('apply'),'stage a checked local recipe')
  check(find('[name=title]').value==='Preserve this draft','loading a valid recipe waits for use before replacing the draft')
  item('apply').click()
  check(find('#source').value==='separate' && find('#validation').value===options.texts.validation &&
    find('[name=width]').value==='9' && find('[name=heads]').value==='3' && find('[name=duration]').value==='27',
    'browser recipe round trip preserves an odd width, three heads and an independent schedule')
  frame.style.width='320px'
  await paint()
  check(doc().documentElement.scrollWidth<=321,'a separate validation split fits the narrow builder')
  frame.style.width='1280px'
  await paint()
  find('#new-form button[value=start]').click()
  await until(()=>ready() && find('#step')?.textContent==='4','run the imported recipe')
  const run=JSON.parse((await download(()=>{click('export');click('download')})).text)
  check(JSON.stringify(run.body.config)===JSON.stringify(options),'the imported recipe is the actual trained configuration')
  click('decide')
  await until(()=>find('#dialog[open] .trial-column'),'inspect one local step')
  check(!find('#decision .trial-url') && !find('#decision [data-decision=copy]') && !find('#decision [data-action=selection]'),
    'private decisions offer no public recording link')
  click('close')
}

async function decisionWalk() {
  const timing=report.timings.decision={}
  const old=doc()
  frame.style.width='1366px'
  frame.style.height='850px'
  frame.src='/?decision'
  await until(()=>doc()!==old && control('inspectSplit'),'first disagreement shortcut')
  const all=s=>[...doc().querySelectorAll(s)]
  const key=(el,k)=>el.dispatchEvent(new frame.contentWindow.KeyboardEvent('keydown',{key:k,bubbles:true,cancelable:true}))
  const sheet=()=>find('#dialog[open] #decision')
  const btn=k=>sheet()?.querySelector('[data-decision="'+k+'"]')
  const current=()=>sheet()?.querySelector('.trial-column[aria-pressed=true]')
  const press=k=>btn(k).click()
  const focus=()=>doc().activeElement
  const viewport=async width=>{
    frame.style.width=width+'px'
    await paint()
    const d=find('#dialog')
    return doc().documentElement.scrollWidth<=width+1 && (!d?.open || d.scrollWidth<=d.clientWidth+1)
  }
  check(find('#wager-rule').textContent.includes('loss') && !find('#step').textContent.includes('137') &&
    !control('decide') && !find('.winner-lanes'),'scoring rule is visible before revealing a result')
  const total=all('.contenders.all-tokens .now i').reduce((a,part)=>a+parseFloat(part.style.width),0)
  check(Math.abs(total-100)<.001 && all('.starting-race .sample-pair').length===9,'nine warm-up samples and a full probability unit on open')
  await audit('opening')
  const tabs=all('.lens-tabs button')
  tabs[0].focus()
  key(tabs[0],'ArrowRight')
  check(focus()===tabs[1] && tabs.filter(b=>b.tabIndex===0).length===1,'model toolbar uses a single tab stop and arrow navigation')
  key(tabs[1],'End')
  check(focus()===tabs.at(-1),'model toolbar supports End')
  control('numbers').focus()
  click('numbers')
  check(find('#numbers').textContent.includes('17.6%') && all('#numbers table')[1].rows.length===8 &&
    all('#numbers table')[2].rows.length===4,'numerical view exposes seven positions and all three readouts')
  await audit('numbers')
  click('close')
  check(focus()===control('numbers'),'close returns to the control that opened the numeric table')
  check(await viewport(390),'new opening on a phone')
  await audit('phone opening')
  control('inspectSplit').focus()
  click('inspectSplit')
  await until(()=>ready() && control('decide') && find('#step').textContent==='137','go straight to the first difference')
  await until(()=>find('#checkpoint-status').textContent.includes('Branch B predicts'),'announce both winners')
  check(focus()===control('decide') && find('#checkpoint-status').textContent.includes('First disagreement') &&
    find('#checkpoint-status').textContent.includes('“H”'),'focus and status land at the split')
  check(control('decide').getBoundingClientRect().bottom < find('#rail').getBoundingClientRect().top &&
    !!find('.time-note') && find('.time-note').getBoundingClientRect().bottom<find('.deck').getBoundingClientRect().top+1,
    'the first phone screen explains the disagreement and offers an intervention')
  check(find('.winner-row.B bdi').textContent==='H' && find('#scrub').getAttribute('aria-valuetext').includes('predicts H'),
    'winner bands and slider describe the same exact checkpoint')
  await audit('phone split')
  await viewport(1366)
  await audit('split')
  click('changeStep')
  await until(()=>ready() && find('#step').textContent==='136','go to prior winner')
  check(find('.winner-row.B bdi').textContent==='B','last different answer was B at 136')
  find('.winner-guide button:last-child').click()
  await until(()=>ready() && find('#step').textContent==='137','go to next winner')
  click('numbers')
  check(all('#numbers table')[0].rows[0].textContent.includes('Step 136') &&
    find('#numbers').textContent.includes('17.917%'),'numeric table distinguishes the two histories and previous step')
  click('close')
  const modelAction=key=>find('.model-tools [data-action="'+key+'"]')
  modelAction('swap').focus()
  modelAction('swap').click()
  await until(()=>ready() && modelAction('undo'),'keyboard swap beside model')
  check(focus()===modelAction('undo') && find('.score-label').textContent.includes('Before'),
    'a keyboard swap lands on Restore next to the model and labels the unedited predictions')
  control('numbers').focus()
  click('numbers')
  check(!!find('#numbers .edit-summary') && all('#numbers table')[0].rows[0].textContent.includes('Δ pp') &&
    all('#numbers table')[1].rows[0].textContent.includes('Edited') && all('#numbers details').length===2,
    'numbers compare both predictions, attention and activation values after a head edit')
  check(await viewport(320),'edited numbers fit a narrow phone')
  await audit('edited numbers')
  await viewport(1366)
  click('close')
  modelAction('undo').focus()
  modelAction('undo').click()
  await until(()=>ready() && modelAction('swap'),'restore from the model toolbar')
  check(focus()===modelAction('swap') && find('.prediction-line bdi').textContent==='H',
    'Restore returns to Swap and the intact output without jumping to the inspector')
  const start=now()
  control('decide').focus()
  click('decide')
  await until(()=>current() || !sheet() || btn('retry'),'first replay of individual rate changes',15000)
  check(!!current(),'close events from an older dialog cannot abort a new replay')
  await paint()
  timing.scanThroughPaintMs=now()-start
  check(current().textContent.includes('136') && all('.trial-column').length===9 && all('.trial-column.flipped').length===2,
    'only changes to 136 and 137 reverse the recorded endpoint')
  check(focus()===current() && all('.trial-column[tabindex="0"]').length===1,'intervention plot has one selected keyboard target')
  key(current(),'Home')
  check(current().textContent.includes('129') && find('.impact-readout h3').textContent.includes('stays H'),
    'keyboard rewind to a negative intervention')
  key(current(),'End')
  key(current(),'ArrowLeft')
  check(current().textContent.includes('136') && find('.impact-readout h3').textContent.includes('H to B') &&
    find('.trial-url').value.endsWith('#copy/137/B/decision/136'),'choice, prediction and shared address stay synchronized')
  const replayText=()=>find('.trial-result .trial-foot').textContent
  check(replayText().includes('Branch B uses branch A’s rate at step 136 only') &&
    find('.trial-answer').textContent==='Target A · Both miss' &&
    all('.impact-probs tbody th').map(t=>t.textContent).join('')==='HBA',
    'a changed guess can miss the target and the description identifies the recipient of the rate')
  const probabilities=all('.impact-probs tr td:nth-child(3)').map(c=>c.textContent)
  check(probabilities.length>=2 && probabilities[0]!==probabilities[1],'small probability differences are visible at the decisive update')
  await audit('replay')
  frame.style.height='720px'
  await paint()
  check(btn('keep').getBoundingClientRect().bottom<=find('#dialog').getBoundingClientRect().bottom &&
    find('.impact-probs').getBoundingClientRect().bottom<=find('#dialog').getBoundingClientRect().bottom,
    'the table and keep action fit together at laptop height')
  frame.style.height='850px'
  for(const width of [1440,1024,768,390,320])check(await viewport(width),'replay sheet fits '+width)
  await audit('narrow replay')
  await viewport(1366)
  const detail=JSON.parse((await download(()=>press('download'))).text)
  check(detail.change===136 && detail.result.hash==='62f4c033' && detail.rows[7].end.hash==='fc76f58f',
    'exported replay report contains the checked control and alternative')
  press('side')
  await until(()=>sheet()?.querySelector('.A[aria-pressed=true]') && current(),'scan the other side')
  check(!find('.trial-column.flipped'),'negative result on the smaller-rate branch')
  check(replayText().includes('Branch A uses branch B’s rate at step 136 only'),
    'switching branches reverses the rate labels as well as the intervention')
  click('close')
  await paint()
  check(focus()===control('decide') && find('.prediction-line bdi').textContent==='H','closing a comparison leaves the model and keyboard focus intact')
  frame.contentWindow.location.hash='#copy/137/B/decision/136'
  await until(()=>current()?.textContent.includes('136'),'recover selected intervention from a public link')
  const keeping=now()
  press('keep')
  await until(()=>ready() && !!find('#new-history') && find('#pair')?.value==='1','materialize a one-rate child')
  await paint()
  timing.keepThroughPaintMs=now()-keeping
  check(find('#step').textContent==='137' && find('.prediction-line bdi').textContent==='B' &&
    find('#new-history').textContent.includes('step 136'),'kept fork shows the edited branch at the requested endpoint')
  await audit('saved fork')
  check(await viewport(390) && find('#new-history').getBoundingClientRect().bottom<=find('#labScope').getBoundingClientRect().top+1 &&
    control('parentPair').getBoundingClientRect().top>=0 &&
    control('parentPair').getBoundingClientRect().bottom<find('#rail').getBoundingClientRect().top,
    'the kept intervention and parent action are visible before the model on a phone')
  await audit('phone fork')
  await viewport(1366)
  const file=await download(()=>{click('export');click('download')})
  const child=JSON.parse(file.text).body.pairs[1]
  check(child.treatment.kind==='once' && child.A.rows.at(-1).hash==='62f4c033' && child.B.rows.at(-1).hash==='fc76f58f',
    'saved fork includes both full optimizer histories')
  click('parentPair')
  await until(()=>ready() && find('#pair')?.value==='0' && find('#step').textContent==='137','return to parent at the same step')
  check(find('.prediction-line bdi').textContent==='H' && control('decide'),'parent prediction is intact')
  const at=now()
  click('files')
  await until(()=>find('#import'),'import after new comparison')
  upload('#import',file.name,file.text)
  await until(()=>control('replace') || !!find('#verification'),'select saved experiment')
  if(control('replace'))click('replace')
  await until(()=>ready() && find('#bar').textContent.includes('Restored') && find('#new-history'),'recover the exported intervention',150000)
  await paint()
  timing.restoreThroughPaintMs=now()-at
  check(find('#step').textContent==='137' && find('#pair').value==='1' &&
    find('.prediction-line bdi').textContent==='B','restored child reproduces H to B')
  frame.contentWindow.location.hash='#conflict/128/B/decision/126'
  await until(()=>sheet() && current()?.textContent.includes('126'),'alternative batch on a public recording')
  check(find('.impact-readout').textContent.includes('labels') && all('.trial-column').length===16 &&
    all('.trial-column.flipped').length===6,'six single-batch changes reverse the contradictory-evidence example')
  check(replayText().includes('Branch B uses branch A’s batch at step 126 only') &&
    find('.trial-answer').textContent.includes('Old label') && find('.trial-answer').textContent.includes('New label'),
    'a batch substitution keeps both contradictory labels visible without naming either correct')
  await viewport(390)
  const visibleColumn=()=>{
    const v=find('.trial-viewport').getBoundingClientRect(),s=current().getBoundingClientRect()
    return s.left>=v.left-1 && s.right<=v.right+1
  }
  check(visibleColumn() && current().textContent.includes('126'),'the replay stays on the selected update after rotating to a phone width')
  key(current(),'End')
  await viewport(320)
  check(visibleColumn() && current().textContent.includes('128'),'even the last of 16 replay columns stays in view at 320 pixels')
  click('close')
  await viewport(1366)
  click('new')
  await until(()=>find('#new-form'),'new experiment for accessibility check')
  await audit('setup')
  const previous=doc()
  frame.src='/?selection#selection/74001/1/1'
  await until(()=>doc()!==previous && find('.date-matrix [aria-selected=true]'),'load a single dated intervention')
  check(find('.selection-result').textContent.includes('81.5%') && find('.selection-result').textContent.includes('7.6%') &&
    find('.selection-context').textContent.includes('589'),'case study retains both averages and the eligible sample')
  const selection=()=>find('.date-matrix [aria-selected=true]')
  const read=()=>find('.date-focus').textContent
  const selectKey=k=>key(selection(),k)
  check(read().includes('DBAHEDB') && read().includes('159') && read().includes('Winner changed') &&
    all('.date-matrix td').length===484,'22 by 22 prompt and date comparisons for seed 74001')
  check(read().includes('Error corrected') && all('.answer-choices button strong').map(b=>b.textContent).join(',')==='111,90,280',
    'the study separates corrected answers, lost answers and different errors across the 481 diagonal flips')
  find('[data-outcome="lost"]').click()
  check(read().includes('FGAHDFG') && read().includes('Correct answer lost') && selection().textContent==='−' &&
    frame.contentWindow.location.hash==='#selection/74001/9/9','replayable loss of a correct answer')
  find('[data-outcome="miss"]').click()
  check(read().includes('FGBHDFG') && read().includes('Different error') && selection().textContent==='×',
    'a flip between wrong answers is labeled in text and in the grid')
  find('[data-outcome="corrected"]').click()
  check(read().includes('DBAHEDB') && selection().textContent==='+' && find('#date-source').value==='0',
    'return to the first corrected prompt without training')
  selection().focus()
  selectKey('ArrowRight')
  check(focus()===selection() && find('#date-source').value==='1' && read().includes('155') &&
    frame.contentWindow.location.hash==='#selection/74001/1/2','moving one column holds the test prompt and changes only the date')
  selectKey('ArrowDown')
  check(find('#date-prompt').value==='1' && read().includes('FGBHDFG'),'moving one row changes the prompt')
  set('#date-prompt','2')
  check(read().includes('Same winner') && read().includes('132'),'select a failed intervention')
  click('otherDate')
  check(find('#date-source').value!=='2' && read().includes('HFCDAHF'),'date swap keeps the model and test prompt')
  click('ownDate')
  check(read().includes('Same winner') && find('#date-source').value==='2','return to the first split for a given prompt')
  set('#date-seed','74032')
  check(all('.date-matrix td').length===361,'last seed changes to its own eligible prompts')
  set('#date-seed','74001')
  check((await viewport(1280)) && find('.date-viewport').scrollWidth<=find('.date-viewport').clientWidth+1,
    'all 22 dates fit in the laptop report')
  await audit('timing study')
  for(const width of [1440,1024,768,390,320])check(await viewport(width),'prompt-by-date inspector fits '+width)
  await audit('narrow study')
  await viewport(1440)
  selectKey('End')
  await viewport(320)
  const box=find('.date-viewport').getBoundingClientRect(),pinned=find('.date-matrix th').getBoundingClientRect()
  check(selection().getBoundingClientRect().right<=box.right+1 && selection().getBoundingClientRect().left>=pinned.right-1,
    'the highlighted matrix column stays visible beyond the sticky prompt labels after a resize')
  selectKey('Home')
  await viewport(1366)
  const t=now()
  click('repeatDate')
  await until(()=>find('#decision .case-match') || find('#decision .case-drift'),'train the displayed study seed and replay its own date',120000)
  await paint()
  timing.studyTrainAndVerifyMs=now()-t
  check(!!find('.case-match') && current().textContent.includes('159') && find('#step').textContent==='159' &&
    find('.stage-intro').textContent.includes('DBAHEDB') && find('.impact-readout h3').textContent.includes('C to A'),
    'fresh study weights reproduce both stored winners, probabilities and state fingerprints')
  check(find('.trial-answer').textContent==='Target A · Only the replay is correct',
    'a changed guess can also recover the correct answer on the study prompt')
  check(!btn('copy') && !!control('selection'),'a custom seed never gets a misleading link to the original recording')
  click('close')
  await until(()=>ready() && !find('dialog').open,'return to the live study run')
  check(find('.time-note').textContent.includes('159') && find('.prediction-line bdi').textContent==='C',
    'the live replay leaves the intact winner available')
  click('decide')
  await until(()=>current(),'repeat the rate scan from the new live run')
  check(all('.trial-column').length===16 && !find('.case-match'),'unverified cases never inherit the successful match label')
  click('close')
  if(auditRequested) {
    if(issues.length)throw Error('Accessibility audit. '+issues.join(' | ').slice(0,3450))
    check(report.accessibility.length>=12,'axe-core found no automated WCAG violations on the tested states')
  }
}

async function signature() {
  const timing = report.timings.copy = {}
  const before = doc(), started = now()
  frame.src = '/?copy'
  await until(() => doc() !== before && control('guessB') && find('.network .weave'), 'copy projection')
  await doc().fonts.ready
  await paint()
  timing.openMs = now() - started
  check(!find('#inspector') && !control('onset') && !find('main').textContent.includes('learned faster'),
    'recorded copying experiment conceals the result')
  const fits = async tag => {
    for (const width of [1440, 1024, 768, 390, 320]) {
      frame.style.width = width + 'px'
      await paint()
      check(doc().documentElement.scrollWidth <= width + 1, tag + ' fits ' + width)
      if (tag==='one-position intervention' && width<=768) {
        const tabs=[...doc().querySelectorAll('.analysis .tabs button')]
        check(tabs.length>=6 && tabs.every(el=>el.scrollWidth<=el.clientWidth+1 && el.getBoundingClientRect().right<=width+1),
          'individual inspector labels remain visible at '+width)
      }
    }
    frame.style.width = '1240px'
    await paint()
  }
  await fits('copy recording')
  frame.style.width = '390px'
  frame.style.height = '844px'
  await paint()
  check(['guessA','guessB'].every(key => control(key).getBoundingClientRect().bottom <= find('#rail').getBoundingClientRect().top),
    'both choices visible above phone navigation')
  frame.style.width = '1240px'
  frame.style.height = '900px'
  await paint()
  set('#film-scrub', 0)
  check(find('#step').textContent === '0', 'shared replay reaches random initialization')
  set('#film-scrub', 128)
  click('guessB')
  if (control('skip') && !control('skip').disabled) click('skip')
  await until(() => ready() && find('#step')?.textContent === '640', 'play to last checkpoint')
  const strip = () => find('.prediction-line').textContent
  check(strip().includes('84.2%') && find('.score-panel').textContent.includes('You picked B'), 'recorded copy score and wager')
  await fits('copy inspector')
  click('first')
  await until(() => ready() && find('#step').textContent === '137', 'first disagreement')
  const tokens = () => new Set(Array.from(doc().querySelectorAll('.answer bdi'), e => e.textContent))
  check(tokens().size === 2, 'first different copy predictions')
  click('exchange')
  await until(() => ready() && find('.time-note')?.textContent.includes('rates exchanged'), 'one-step rate contrast')
  check(find('.prediction-line .was').textContent === 'H' && find('.prediction-line bdi').textContent === 'B',
    'rate exchange alone restores B on the first difference')
  click('isolate')
  await until(() => ready() && find('.groups'), 'isolate the decisive update')
  check(Array.from(doc().querySelectorAll('[data-action="mask"]')).map(e => e.dataset.mask).join(',') === '2,4',
    'two distinct sufficient one-group changes')
  click('mask')
  await until(() => ready() && control('allGroups'), 'select one sufficient group')
  click('allGroups')
  await until(() => ready() && !control('allGroups'), 'restore full update')
  click('tokens')
  await until(ready, 'prediction readout')
  click('prev')
  await until(() => ready() && find('#step').textContent === '136', 'previous agreement')
  check(tokens().size === 1, 'predictions agreed before step 137')
  click('hit')
  await until(() => ready() && find('#step').textContent === '146', 'first correct guess')
  check(find('.prediction-line bdi').textContent === 'A', 'single correct guess distinct from stable accuracy')
  click('onset')
  await until(() => ready() && find('#step').textContent === '432', 'sustained accuracy')
  check(find('.criteria').textContent.includes('confirmed at 464'), 'onset includes confirmation step')
  click('last')
  await until(() => ready() && find('#step').textContent === '640', 'last')
  const original = strip()
  find('#score-math').open = true
  set('#math-token',1)
  const neutral = find('#math-rows').textContent
  check(neutral.includes('84.2%'), 'softmax worksheet agrees with trained model')
  set('#temperature',0.2)
  check(neutral !== find('#math-rows').textContent && strip() === original, 'temperature experiment leaves the inspector unchanged')
  click('neutral')
  check(neutral === find('#math-rows').textContent, 'worksheet reset')
  find('#score-math').open = false
  click('mute')
  await until(() => ready() && control('undo'), 'mute head')
  check(original !== strip() && find('.prediction-line bdi').textContent === 'C', 'mute changes the pick')

  check(doc().querySelectorAll('.head-strip').length===4 && doc().querySelectorAll('.head-sample').length===220 &&
    find('.head-readout').textContent.includes('-79.3 pp'), 'four heads measured at each of 55 retained checkpoints')
  const site = mode => find('.head-sites [data-mode="'+mode+'"]')
  check(site('mute/3').textContent.endsWith('0') && site('mute/7').textContent.endsWith('-79'),
    'only the final token can affect this prediction in the last layer')
  click('headPeak')
  await until(()=>ready() && find('#step').textContent==='620','inspect the strongest measured mute')
  check(find('.head-readout').textContent.includes('L1H2') && find('.head-readout').textContent.includes('-91.9 pp'),
    'largest mute on B is an earlier-layer head')
  const track = () => find('.head-strip[data-id="1"]')
  track().querySelector('.head-sample:last-child').click()
  await until(()=>ready() && find('#step').textContent==='640','inspect final cell in first layer')
  site('mute/3').click()
  await until(()=>ready() && site('mute/3')?.getAttribute('aria-pressed')==='true','isolate the earlier A')
  check(find('.head-readout').textContent.includes('-38.3 pp') && strip().includes('84.2% → 45.9%') &&
    find('.edit-line').textContent.includes('position 3'),'position test and headline agree on a single-site intervention')
  const graph=()=>find('.network .peek.final').textContent
  check(!!control('compareFlow') && graph().includes('45.9%') && doc().querySelectorAll('.edit-site').length===1 &&
    find('#effect').value==='current', 'edited diagram agrees with final probability and shows the active site')
  click('compareFlow')
  check(graph().includes('84.2%') && !find('.edit-site') && strip().includes('45.9%'),
    'original layers can be viewed without cancelling the intervention')
  click('compareFlow')
  check(graph().includes('45.9%') && find('.signal-explain').textContent.includes('L2H1 attention'),
    'the downstream attention measurement follows the current edit')
  const pathControl=key=>find('#repair [data-path="'+key+'"]')
  const selectedP=()=>find('#repair .restored strong')?.textContent
  click('routing')
  await until(()=>selectedP()==='45.9%','restore the one-site mute before comparing repairs')
  check(find('#repair .plain strong').textContent==='84.2%' &&
    find('#repair .cut strong').textContent==='45.9%', 'repair starts with matched intact and muted conditions')
  const channels=()=>[...doc().querySelectorAll('.path-point.affected .path-vec i')].map(el=>el.title).join('|')
  const initialChannels=channels()
  pathControl('row').click()
  check(initialChannels.length && initialChannels===channels(),'attention-only repair leaves the muted value vector intact')
  check(selectedP()==='76.5%' && find('.path-point.affected code').textContent==='95.1%',
    'restoring attention alone reproduces the measured partial recovery')
  pathControl('share').click()
  const linkToPath=find('#repair input').value
  check(linkToPath.endsWith('#copy/640/B/1/2/mute/3/path/1/row'),'signal test URL carries only the public coordinates')
  pathControl('value').click()
  check(initialChannels!==channels(),'restoring values changes the visible value channels')
  check(selectedP()==='85.0%','both factors of the first head recombine on the muted background')
  pathControl('row').click()
  check(selectedP()==='49.6%' && find('.path-point.affected code').textContent==='29.7%','value-only repair keeps muted attention')
  find('#repair details').open=true
  find('[data-path=channel][data-n="7"]').click()
  check(find('#repair tfoot').textContent.includes('Channel 8') && find('#repair details').open,
    'expanded weighted sum stays open when changing channels')
  find('[data-path=head][data-head="1"]').click()
  check(selectedP()==='47.5%', 'matched second head has a different value-only effect')
  const pathFile=await download(()=>pathControl('export').click())
  const payload=JSON.parse(pathFile.text)
  check(payload.format==='first-weights/attention-test-1' && payload.view.condition==='value' &&
    payload.report.choices[1].value.vector.length===8 && !pathFile.text.includes('texts'),
    'measurements include head factors and omit the corpus')
  for(const width of [768,390,320]){
    frame.style.width=width+'px'
    await paint()
    check(find('#dialog').scrollWidth<=find('#dialog').clientWidth+1,'recombined attention view fits '+width)
  }
  frame.style.width='1366px'
  frame.contentWindow.location.hash=new URL(linkToPath).hash
  await until(()=>selectedP()==='76.5%' && find('#repair [data-path=row]')?.getAttribute('aria-pressed')==='true',
    'reopen a signal comparison with the exact factors')
  check(!find('#repair details').open && pathControl('value').getAttribute('aria-pressed')==='false',
    'restored comparison is independent from the previous inspection')
  const otherRuns=find('#repair .routing-study')
  check(otherRuns.textContent.includes('12 new seeds split 6 to 6'),'mixed replication is visible before expanding the study')
  otherRuns.open=true
  await until(()=>find('.repair-trials [data-path=seed]'),'fetch the recorded routing comparison')
  check(doc().querySelectorAll('.repair-trials [data-path=seed]').length===12 &&
    find('.routing-study').textContent.includes('95% paired interval'), 'report all paired seeds with their primary uncertainty')
  const later=find('.repair-row').textContent
  find('[data-path="date"][data-n="160"]').click()
  check(find('.routing-study').open && !find('.routing-study').textContent.includes('95% paired interval') &&
    find('.repair-row').textContent!==later,'separate the retrospective early comparison')
  find('[data-path="seed"][data-n="11"]').click()
  check(find('.repair-row').textContent.includes('Seed 72012') && selectedP()==='76.5%',
    'browsing study outcomes leaves the intervention untouched')
  frame.style.width='320px'
  await paint()
  check(find('#dialog').scrollWidth<=find('#dialog').clientWidth+1,'all paired results fit a narrow phone')
  frame.style.width='1366px'
  await paint()
  pathControl('repeat').click()
  await until(()=>Number(find('.rerun-progress progress')?.value)>0,'retraining a seed updates its own progress')
  pathControl('stop').click()
  check(!!pathControl('repeat') && !pathControl('archive') && selectedP()==='76.5%',
    'stopping a verification does not replace the current experiment')
  find('[data-path="seed"][data-n="9"]').click()
  const repeatTime=now()
  pathControl('repeat').click()
  await until(()=>pathControl('archive') || find('.rerun-seed [role=status]'),'reproduce the strongest negative seed',300000)
  report.timings.routeReplication=now()-repeatTime
  check(find('.rerun-complete')?.textContent.includes('Matched both B checkpoints') && selectedP()==='76.5%',
    'recovered seed 72010 with its head choices and all 16 means')
  const replica=await download(()=>pathControl('archive').click())
  const audit=JSON.parse((await download(()=>pathControl('audit').click())).text)
  const {exp:replicaExp}=await recover(replica.text)
  check(replicaExp.config.spec.seed===72010 && replicaExp.config.tests.length===32 && replicaExp.done &&
    replicaExp.pair.B.rows.at(-1).hash===audit.measurements[1].hash && audit.proof.matched,
    'rerun download restores both arms, the same test questions and the verified checkpoint')
  pathControl('return').click()
  await until(()=>ready() && strip().includes('45.9%'),'the primary intervention remains reversible')
  click('share')
  const singleLink = find('#share-link').value
  check(singleLink.endsWith('#copy/640/B/1/2/mute/3'),'portable link includes exactly one muted position')
  click('close')
  await fits('one-position intervention')
  frame.style.width='1366px'
  track().focus()
  track().dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowLeft',bubbles:true}))
  await until(()=>ready() && find('#step').textContent==='632','keyboard selects previous head measurement')
  check(doc().activeElement===track(),'keyboard stays on the selected head')
  frame.contentWindow.location.hash='#copy/640/B/1/2/mute/3'
  await until(()=>ready() && find('#step').textContent==='640' && site('mute/3')?.getAttribute('aria-pressed')==='true',
    'same-tab deep link restores one muted position')
  check(strip().includes('45.9%'),'restored one-position effect matches')
  click('undo')
  await until(()=>ready() && !control('undo') && !find('.testing-heads'),'return from the activation map')
  find('.network [data-action=head][data-layer="1"][data-head="0"]').click()
  await until(()=>ready() && find('.network [data-action=head][data-layer="1"][data-head="0"]').getAttribute('aria-pressed')==='true','restore L2H1')
  find('[data-field="heads"]').click()
  await until(()=>ready() && control('headPeak'),'open the test without an edit')
  check(!control('undo') && strip()===original,'reading the head map leaves the current answer untouched')
  find('.head-modes [data-mode="mute"]').click()
  await until(()=>ready() && control('undo') && strip().includes('4.9%'),'apply whole-head mute directly from map')
  click('generate')
  await until(() => ready() && control('compare'), 'sampling after temporary mute')
  check(!control('undo') && strip() === original && find('.analysis').textContent.includes('unedited checkpoint'), 'generation restores original predictions explicitly')
  click('tokens')
  await until(ready, 'return from generation')
  click('mute')
  await until(() => ready() && control('undo'), 'reapply mute')
  click('undo')
  await until(() => ready() && strip() === original, 'head restored')
  click('swap')
  await until(() => ready() && control('undo'), 'activation donor')
  click('numbers')
  const tableC=[...find('.next-tokens').tBodies[0].rows].find(row=>row.cells[0].textContent==='C')
  const originalC=parseFloat(tableC.cells[1].textContent)
  const editedC=parseFloat(tableC.cells[2].textContent.replace('Top pick ',''))
  const differenceC=parseFloat(tableC.cells[3].textContent)
  check(Math.abs(editedC-90.5)<.05 && Math.abs(editedC-originalC-differenceC)<.002,
    'numeric view reports the swapped probability and signed percentage-point change for C')
  click('close')
  check(graph().includes('90.5%') && find('.strand-end.swapped'),'plotted donor signal reaches the actual output probability')
  check(find('.prediction-line bdi').textContent === 'C' && find('.edit-status').textContent.includes('BECAHBE'), 'donor changes A to C')
  check(find('.prediction-line .was').textContent === 'A' && strip().includes('84.2% → 0.8%'),
    'headline preserves original A and both before and after probabilities')
  click('share')
  const link = find('#share-link').value
  check(link.endsWith('#copy/640/B/2/1/swap'), 'portable link specifies a public intervention')
  click('close')
  click('undo')
  await until(() => ready() && strip() === original, 'donor restored')
  find('[data-mode="control"]').click()
  await until(() => ready() && control('undo'), 'negative control patch')
  check(find('.prediction-line bdi').textContent === 'A' && strip().includes('85.2%'), 'nearby swap preserves A')
  click('undo')
  await until(() => ready() && strip() === original, 'control restored')
  click('researchResults')
  await until(() => control('resultSeed') && control('runSeed'), 'multi-seed research')
  check(find('.seed-card').textContent.includes('Seed 29') && find('.seed-card').textContent.includes('other head'),
    'negative seed is visible')
  find('[data-group="control"]').click()
  await until(() => find('.seed-card').textContent.includes('Seed 79'), 'matched swap results')
  set('#scoring', 'full')
  set('#comparator', 'previous')
  await until(() => find('main').textContent.includes('-0.0341'), 'full context effect')
  check(doc().querySelectorAll('.paired-dots i').length === 72, 'all disjoint transfer pairs')
  await fits('public findings')
  click('lab')
  await until(() => ready() && find('.prediction-line') && strip() === original, 'return from evidence')
  click('attention')
  await until(() => ready() && find('.attn-grid'), 'attention math')
  click('patch')
  set('#patch-site', 'mlp')
  set('#patch-mode', 'value')
  choose('patchChannel', '2')
  find('#patch-form button.primary').click()
  await until(() => ready() && control('undo'), 'single activation')
  check(find('.edit-status').textContent.includes('channel 3'), 'channel intervention visible')
  click('undo')
  await until(() => ready() && strip() === original, 'activation restored')
  click('update')
  await until(() => ready() && find('.weight-map'), 'weight coordinates')
  set('#tensor', 0)
  await until(() => ready() && find('.details-panel').textContent.includes('token['), 'token gradient')
  click('zero')
  await until(() => ready() && control('undo'), 'one weight intervention')
  click('undo')
  await until(() => ready() && strip() === original, 'one weight restored')
  click('changes')
  await until(() => ready() && find('.groups'), 'isolation masks')
  click('group')
  await until(() => ready() && control('group')?.getAttribute('aria-pressed') === 'false', 'group mixture')
  click('tests')
  await until(() => ready() && control('challenge'), 'inspect fixed tests')
  check(doc().querySelectorAll('[data-action="challenge"]').length === 64, '32 new and 32 seen loops')
  click('examples')
  await until(() => ready() && control('editExample'), 'training batch')
  click('editExample')
  const sequence = find('[name="sequence"]').value
  choose('sequence', sequence.slice(0, -1) + (sequence.endsWith('A') ? 'B' : 'A'))
  choose('updates', '2')
  find('#example-form button.primary').click()
  await until(() => ready() && find('#pair')?.value === '1', 'alternative example')
  const edited = await download(() => { click('export'); click('download') })
  const body = JSON.parse(edited.text).body
  const twin = body.pairs[1]
  check(twin.treatment.kind === 'example' && twin.A.rows[1].hash === body.pairs[0].B.rows[512].hash &&
    twin.B.rows[1].hash !== twin.A.rows[1].hash, 'example fork repeats the original on A and changes only B')
  set('#pair', 0)
  await until(() => ready() && find('#step').textContent === '640', 'select parent')
  check(strip() === original, 'parent intact')
  const address = frame.contentWindow.location.href
  frame.contentWindow.location.hash = new URL(link).hash
  await until(() => find('#dialog[open] [data-action="replace"]'), 'protect unsaved fork against a link')
  find('#dialog [data-action="close"]').click()
  check(frame.contentWindow.location.href === address && find('#pair').options.length === 2 && strip() === original,
    'cancelling a link preserves the unsaved fork and address')
  frame.src = '/?share' + new URL(link).hash
  await until(() => ready() && control('undo') && find('.edit-status')?.textContent.includes('BECAHBE'), 'deep link in a new document')
  click('undo')
  await until(() => ready() && strip() === original, 'restore linked signal')
  const linkedDoc = doc()
  frame.contentWindow.location.hash = '#copy/640/B/2/1/control'
  await until(() => ready() && control('undo') && strip().includes('85.2%'), 'same-tab control')
  check(doc() === linkedDoc && find('.edit-status').textContent.includes('BEAHCBE'),
    'a second link in the same tab applies the new donor')
  frame.contentWindow.location.hash = '#copy/137/B/2/1/view'
  await until(() => ready() && find('#step')?.textContent === '137', 'same-tab checkpoint')
  check(!control('undo') && tokens().size === 2, 'a plain step link clears the prior patch')
  // Load real workers with a missing module URL for the selected attempts.
  // Both the automatic and manual retries must keep the requested link.
  const NativeWorker = frame.contentWindow.Worker
  let starts = 0, failures = 1
  frame.contentWindow.Worker = class extends NativeWorker {
    constructor(url, options) {
      starts++
      super(failures-- > 0 ? '/unavailable-worker.js' : url, options)
    }
  }
  try {
    frame.contentWindow.location.hash = '#sky/76/B/1/1/view'
    await until(() => ready() && find('#step')?.textContent === '76', 'same-tab switch to sky')
    check(doc() === linkedDoc && !find('#spotlight'), 'same-tab cross-recording links switch models')
    check(starts === 2 && find('#alert').hidden, 'a transient worker failure retries the public link once')
    failures = 2
    frame.contentWindow.location.hash = '#copy/640/B/2/1/control'
    await until(() => find('#alert:not([hidden]) #retry-recording'), 'retry offered after two failures')
    check(starts === 4 && !control('new').disabled, 'repeated worker failures leave navigation and retry available')
    find('#retry-recording').click()
    await until(() => ready() && control('undo') && strip().includes('85.2%'), 'retry linked donor')
    check(starts === 5 && find('#alert').hidden, 'manual retry restores the requested step and donor')
  } finally { frame.contentWindow.Worker = NativeWorker }
  frame.contentWindow.location.hash = '#copy/640/B/2/1/view'
  await until(() => ready() && find('.prediction-line') && strip() === original, 'return to unedited endpoint')
  const clock = now()
  let last = clock, worst = 0, ticks = 0
  const timer = setInterval(() => {
    worst = Math.max(worst, now() - last)
    last = now()
    ticks++
  }, 16)
  click('reproduce')
  await until(() => ready() && find('.stage-meta .pass'), 'copy live CPU', 300000)
  await paint()
  clearInterval(timer)
  timing.liveThroughPaintMs = now() - clock
  timing.digestResult = find('.stage-meta .pass').textContent.trim()
  timing.timerTicks = ticks
  timing.mainTimerMaxGapMs = worst
  check(timing.liveThroughPaintMs < 300000 && ticks > 0 && strip() === original, 'default 640-step CPU run matches within five minutes')
  click('settings')
  check(!!control('measurements') && find('.match-report').textContent.includes('1,155 training states match'),
    'run details explain what the reproduction matched')
  click('measurements')
  await until(()=>find('#measurement-result table'),'compare recorded and freshly computed metrics')
  const stats=find('#measurement-result')
  check(stats.textContent.includes('within the file recovery tolerance') && stats.querySelectorAll('tbody tr').length===5,
    'all measurements agree with the recording within import tolerances')
  timing.measurements=stats.querySelector('p').textContent
  timing.groups=[...stats.querySelectorAll('tbody tr')].map(tr=>[...tr.cells].map(td=>td.textContent))
  await fits('measurement report')
  check(find('#dialog').scrollWidth<=find('#dialog').clientWidth+1,'measurement report fits the dialog')
  click('close')
  const seek = []
  for (const n of [0, 128, 137, 416, 432, 464, 640]) {
    const at = now()
    set('#scrub', n)
    await until(() => ready() && find('#step').textContent === String(n), 'seek ' + n)
    await paint()
    seek.push({ step: n, ms: now() - at })
  }
  timing.scrubToPaint = seek
  const stamp = now()
  click('save')
  await until(() => find('#notice')?.textContent.includes('Saved on this device'), 'copy saved')
  timing.saveMs = now() - stamp
  const file = await download(() => { click('export'); click('download') })
  check(JSON.parse(file.text).body.pairs[0].B.rows.length === 513, 'copy export complete')
  const time = now()
  frame.src = '/?recover#sky'
  await until(() => control('guessA') && find('.before .matrix'), 'new document before recovery')
  click('files')
  await until(() => control('open'), 'newest recording in library')
  click('open')
  await until(() => ready() && find('#bar')?.textContent.includes('Restored') && find('#step')?.textContent === '640', 'copy restore', 300000)
  timing.reloadAndRestoreMs = now() - time
  check(strip() === original, 'restored seed-to-copy run after reload')
  set('#scrub', 624)
  await until(() => ready() && find('#step').textContent === '624', 'portable view')
  click('swap')
  await until(() => ready() && control('undo'), 'swap at 624')
  const changed = strip()
  const bookmark = await download(() => { click('export'); click('download') })
  click('undo')
  await until(() => ready() && !control('undo'), 'clear swap')
  click('files')
  upload('#import', bookmark.name, bookmark.text)
  await until(() => ready() && control('undo') && find('#step').textContent === '624', 'reopen exact discovery', 300000)
  check(strip() === changed && changed.includes('91.6%'), 'portable view reopens donor at step 624')
  click('undo')
  await until(() => ready() && !control('undo'), 'recovered donor can be undone')
  click('settings')
  const verify = now()
  click('verify')
  await until(() => find('#verification')?.textContent.includes('Matched 1155'), 'copy full replay', 300000)
  timing.replayMs = now() - verify
  click('close')
  for (const key of ['flags', 'conflict']) {
    find('[data-action="lesson"][data-key="' + key + '"]').click()
    await until(() => control('guessA') && control('reveal'), 'open ' + key)
    click('reveal')
    if (!control('skip')?.disabled && control('skip')) click('skip')
    await until(() => ready() && find('.score-panel'), 'reveal ' + key)
    check(find('.score-panel').textContent.includes('0/4'), key + ' measured loss of original rule')
    click('first')
    await until(() => ready() && tokens().size === 2, key + ' earliest disagreement')
  }
  click('new')
  set('#source', 'clock')
  check(find('#new-form [name="tests"]').value.split('\n').length === 10, 'arithmetic challenges loaded')
  choose('updates', 4)
  choose('warmup', 0)
  find('#new-form button[value="start"]').click()
  await until(() => ready() && find('.challenge-curve') && find('#step').textContent === '4', 'arithmetic training')
  const label = find('.challenge-curve .y-top')
  const rect = label.getBoundingClientRect()
  check(rect.width > rect.height && rect.height < 20, 'percentage axis stays horizontal')
  click('other')
  check(control('other').getAttribute('aria-pressed') === 'true' && find('#legend').textContent.includes('/15'), 'practiced equation curve')
  click('tests')
  await until(() => ready() && control('challenge'), 'arithmetic answers')
  check(doc().querySelectorAll('[data-action="challenge"]').length === 25, 'all arithmetic answers can be inspected')
  await fits('arithmetic answers')
  click('examples')
  await until(() => ready() && control('editExample'), 'clock batch')
  click('editExample')
  choose('sequence','2+4=1|0+0')
  choose('updates',1)
  find('#example-form button.primary').click()
  await until(() => ready() && find('.edit-warning') && find('#pair')?.value === '1', 'exposed challenge wording')
  check(control('main').textContent === 'Probe sums' && !find('main').textContent.includes('10 held-out'), 'avoid claims of unseen data after editing training')
  set('#pair',0)
  await until(() => ready() && !control('new').disabled && !find('.edit-warning'), 'unexposed parent')
  check(control('main').textContent === 'Unseen sums', 'original comparison keeps its valid holdout')
  click('fork')
  set('#factor','text')
  const corpusB = find('#alternate').value
  set('#alternate',corpusB.substring(1))
  find('#fork-form button[value="prepare"]').click()
  await until(() => find('#dialog-error')?.textContent.includes('match A'), 'length validation displayed', 6000)
  check(find('#dialog').open && !find('#dialog-error').hidden && find('#pair')?.value === '0',
    'unequal-length evidence rejected without replacing original')
  set('#alternate',(corpusB[0] === '2' ? '4' : '2') + corpusB.substring(1))
  choose('updates',1)
  find('#fork-form button[value="start"]').click()
  await until(() => ready() && find('#pair')?.value === '2', 'matched edit across full text')
  check(find('.edit-warning').textContent.includes('Branch B'), 'active text fork labels only the changed stream')
  const prev = doc()
  frame.src = '/?direct#copy/137/B/2/1/view'
  await until(() => prev !== doc() && ready() && control('exchange'), 'direct disagreement URL')
  click('exchange')
  await until(() => ready() && find('.prediction-line .was')?.textContent === 'H', 'direct URL intervention')
  check(find('.prediction-line bdi').textContent === 'B', 'direct URL reads the correct rate effect')
}

async function run() {
  await until(() => find('.before .matrix') && control('guessB'), 'recorded opening')
  await doc().fonts.ready
  await paint()
  report.timings.openMs = now()
  check(!find('#step') && !doc().body.textContent.includes('learned faster'), 'outcome concealed')
  for (const width of [1440, 768, 390, 320]) {
    frame.style.width = width + 'px'
    await paint()
    check(doc().documentElement.scrollWidth <= width + 1, 'no page overflow at ' + width)
  }
  frame.style.width = '1240px'
  const reveal = now()
  click('guessB')
  await until(ready, 'recorded reveal')
  await paint()
  report.timings.revealMs = now() - reveal
  check(find('#step').textContent === '76' && find('h1').textContent.includes('B learned faster'), 'winner and earliest disagreement')
  check(Array.from(doc().querySelectorAll('.answer bdi'), e => e.textContent).join('') === 'id', 'observed next tokens')
  click('prev')
  await until(() => ready() && find('#step').textContent === '75', 'last agreement')
  check(new Set(Array.from(doc().querySelectorAll('.answer bdi'), e => e.textContent)).size === 1, 'last agreement')
  click('first')
  await until(ready, 'return to disagreement')
  const snapshot = find('.branch').textContent
  set('#effect', '0-0')
  await until(() => ready() && control('undo'), 'head intervention')
  check(find('.branch').textContent !== snapshot, 'head intervention visible')
  click('undo')
  await until(() => ready() && find('.branch').textContent === snapshot, 'undo')
  set('#effect', 'weight')
  await until(() => ready() && control('undo'), 'weight intervention')
  click('undo')
  await until(ready, 'weight undo')
  set('#effect', 'rate')
  await until(() => ready() && control('undo'), 'rate substitution')
  check(find('.analysis').textContent.includes('Only this step'), 'one-step rate substitution')
  click('undo')
  await until(() => ready() && find('.branch').textContent === snapshot, 'restore original after rate substitution')
  click('last')
  await until(() => ready() && find('#step').textContent === '96', 'end')
  check(find('.analysis').textContent.includes('Only branch B picked'), 'last step interpreted')
  click('first')
  await until(() => ready() && find('#step').textContent === '76', 'first again')
  click('update')
  await until(() => find('.analysis .matrix'), 'update matrix')
  click('generate')
  await until(() => control('compare'), 'generate controls')
  click('compare')
  await until(() => find('#generated').textContent.includes('character 1 '), 'greedy disagreement')
  const start = now()
  let maxFrameGapMs = 0, last = start, frames = 0
  const gaps = setInterval(() => {
    const t = now()
    maxFrameGapMs = Math.max(maxFrameGapMs, t - last)
    frames++
    last = t
  }, 16)
  click('reproduce')
  await until(() => ready() && find('h1')?.textContent.includes('B learned faster'), 'live CPU reproduction', 301000)
  await paint()
  clearInterval(gaps)
  report.timings.liveThroughPaintMs = now() - start
  report.timings.mainTimerMaxGapMs = maxFrameGapMs
  report.timings.timerTicks = frames
  check(report.timings.liveThroughPaintMs < 300000, 'CPU reproduction under five minutes')
  check(find('#notice').textContent.includes('matches every recorded state'), 'all live CPU states match the recording · ' +
    find('#notice').textContent + ' ' + find('#alert').textContent)
  const model = await download(() => { click('export'); click('modelB') })
  const json = JSON.parse(model.text)
  check(json.step === 76 && json.weights.length === 3072 && !json.texts && !json.prompt, 'model-only file at cursor')
  const csv = await download(() => { click('export'); click('metrics') })
  check(csv.text.trim().split('\n').length === 172 && !csv.text.includes('sky'), 'numeric trace CSV')
  click('settings')
  const verify = now()
  click('verify')
  await until(() => find('#verification')?.textContent.includes('Matched 171'), 'full replay', 300000)
  report.timings.fullReplayMs = now() - verify
  click('close')
  const saveBegin = now()
  click('save')
  await until(() => find('#notice')?.textContent.includes('Saved on this device'), 'persistent save')
  report.timings.localSaveMs = now() - saveBegin
  const restore = now()
  frame.src = '/index.html#sky'
  await until(() => control('guessA') && find('.before .matrix'), 'true reload')
  check(!frame.contentWindow.performance.getEntriesByType('resource').some(e=>e.name.endsWith('/runs/frames.js')),
    'sky reload recovers the pinned checkpoint without a movie download')
  click('files')
  await until(() => control('open'), 'list local saves')
  click('open')
  await until(ready, 'open saved experiment')
  report.timings.reloadAndRestoreMs = now() - restore
  check(find('#step').textContent === '76' && find('#bar').textContent.includes('Restored'), 'saved experiment restored')
  const viz = []
  for (const step of [0, 24, 40, 75, 76, 96]) {
    const then = now()
    set('#scrub', step)
    await until(ready, 'scrub ' + step)
    await paint()
    viz.push({ step, ms: now() - then })
  }
  report.timings.scrubToPaint = viz
  click('fork')
  choose('side', 'B')
  choose('rateB', 0.002)
  choose('updates', 3)
  find('#fork-form button[value="start"]').click()
  await until(() => ready() && find('h1').textContent.includes('tied'), 'control fork')
  check(find('#step').textContent === '99', 'matched fork continues at the selected step')
  set('#pair', '0')
  check(control('new').disabled && find('#screen').inert && !!control('cancelSwitch'), 'pending selection cannot discard a draft')
  await until(() => ready() && find('#step').textContent === '76' && !control('new').disabled, 'return to untouched parent')
  click('new')
  set('#source', 'private')
  choose('tests', 'αβγ\nblue')
  set('#corpus', 'αβγ blue ocean.\n'.repeat(15))
  choose('prompt', 'αβ')
  choose('warmup', 0)
  choose('updates', 32)
  choose('width', 8)
  choose('context', 8)
  find('#new-form button[value="prepare"]').click()
  if (control('replace')) click('replace')
  await until(() => ready() && control('step') && find('#step').textContent === '0', 'private corpus')
  click('step')
  await until(() => ready() && find('#step').textContent === '1', 'single step')
  click('train')
  await until(() => control('pause'), 'pause appears')
  click('pause')
  await until(() => ready() && control('train'), 'pause takes effect')
  check(Number(find('#step').textContent) < 32, 'paused before completion')
  click('train')
  await until(() => ready() && !control('train'), 'resume to completion')
  click('save')
  click('saveConfirmed')
  await until(() => !find('dialog').open, 'private save')
  click('files')
  await until(() => doc().querySelectorAll('[data-action="open"]').length === 2, 'two files')
  click('open')
  await until(() => ready() && find('#bar').textContent.includes('Restored'), 'private restore')
  check(find('.prompt-line').textContent.includes('αβ'), 'private prompt survives restore')
  const file = await download(() => { click('export'); click('download') })
  check(file.text.includes('αβγ'), 'full export contains declared private text')
  click('files')
  upload('#import', file.name, file.text)
  await until(() => ready() && find('#bar').textContent.includes('Restored'), 'import own JSON')
  check(find('.prompt-line').textContent.includes('αβ'), 'file import recovers private run')
  click('tests')
  await until(() => ready() && control('challenge'), 'authored tests after recovery')
  check(doc().querySelectorAll('[data-action="challenge"]').length === 2, 'all user challenges restored')
  click('study')
  await until(() => find('#study-form'), 'local controller')
  choose('rounds', 2)
  choose('steps', 3)
  find('#study-form button.primary').click()
  await until(() => control('testRate') && !control('testRate').disabled, 'autonomous trials')
  check(doc().querySelectorAll('.forms tbody tr').length === 2, 'two completed controller trials')
  const trials = await download(() => click('downloadStudy'))
  check(!trials.text.includes('αβ'), 'search file omits private text')
  upload('#search-file', trials.name, trials.text)
  await until(() => find('main').textContent.includes('Restored trial observations'), 'search import')
  check(doc().querySelectorAll('.forms tbody tr').length === 2, 'search observations restored')
  await until(() => !!find('#contrast'), 'study evidence')
  set('#contrast', 'fixed')
  check(doc().querySelectorAll('.dots i').length === 40 && find('#comparison-evidence').textContent.includes('0.0249'),
    'all 40 paired contrasts visible')
  click('testRate')
  await until(() => ready() && find('#bar').textContent.includes('Recommendation'), 'recheck controller rate')
  check(!!control('fork'), 'research result opens in the shared viewer')
  const raw = await (await fetch('./runs/sky.json')).text()
  const { exp } = await recover(raw)
  const cloned = await recover(await save(exp))
  check(lastState(exp.pair.A).w.every((v, i) => v === lastState(cloned.exp.pair.A).w[i]), 'portable file round trip')
  await testGpu()
  await stress()
  await signature()
  await networkWalk()
  await studioWalk()
  await adapterWalk()
  await teachingWalk()
  await studyReplay()
}

try {
  await run()
  await firstVisit()
  await recipeWalk()
  await worldWalk()
  await classifierWalk()
  await startupRecovery()
  await decisionWalk()
  report.status = 'passed'
} catch (error) {
  report.status = 'failed'
  report.error = error.message+(issues.length&&!error.message.includes('Accessibility audit.')?' '+issues.join(' | ').slice(0,2600):'')
  report.stack = error.stack?.split('\n').slice(0, 4)
}
await result(report)
