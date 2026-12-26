import { mountBuilder } from './classifier.js'
import { mountStudio } from './teach-model.js'
import { studioRoute } from '../engine/readout-run.js'
import { drawPlanet } from './planet.js'
import { recipeSheet, fillRecipe, treatmentFor, setTreatment } from './recipe-view.js'
import { activityDeadline } from './deadline.js'
import { dateRoute, caseRecipe } from './cases.js'
import { loadDates, mountDates } from './selection-view.js'
import { checkpointText, numericView, keyGuide, focusIdentity, recoverFocus, toolbarMove } from './access.js'
import { openDecision, available } from './decision-view.js'
import { openPath } from './path-view.js'
import { measuredIndex, effectMode } from './head-chart.js'
import { publicMode } from './donor.js'
import { openTeaching } from './teaching.js'
import { mountAdapters } from './adapter-view.js'
import { coordinates, learningMap, paintLearningMap, previewSample, selection } from './learning-map.js'
import { modelHelp, drawMaps } from './network.js'
import { render } from './render.js'
import { pace } from './transport.js'
import {asset,stories,ensureFrames} from './source.js'
import { contrast } from './evidence.js'
import { estimate, applyProfile, fitSteps, dataFor, readShape } from './builder.js'
import { Client } from './client.js'
import { example } from './example.js'
import { limits, requireThat, corpus } from '../engine/data.js'
import { stored, download } from './storage.js'
import { $, esc, button, iconButton, icon, select, field, number, kb, num, pct, fmt, token } from './ui.js'
import { lens as makeLens, copyChapter, guided, playbackBar, stageBody, customStage, isFeature } from './stage.js'
import { freshMovie, filmLayout, stepMovie, stepFrame, nudge, route, publicBase, shareForm, interventionFor, arcsHelp, design } from './guided.js'
import { mathRows } from './softmax.js'
import { findings, findingsView } from './findings.js'
import { patchForm, channels, exampleForm } from './inspectors.js'
import { clockTask } from './clock.js'
import { customTests, expectedFor, recipe } from './lessons.js'
import { header, viewer, inspector, livePanel } from './view.js'
import { curve } from './chart.js'
import { files, newRun, guide, studyView, settings, measurementTable, exportForm, forkForm } from './screens.js'
import { recommend } from '../study/controller.js'
import { journal, observation, restoreJournal, journalLimit } from '../study/journal.js'

const isBuild=hash=>['#build','#build/scale','#build/trace'].includes(hash)
const pageRoot = $('#screen'), dialog = $('#dialog')
let data, client, page = 'lab', pos = 0, hidden = true, playing = false, busy = false, dirty = false
let prompt = '', tab = 'tokens', metric = 'loss', intervention = null, items, loading = false
let chartAt, playback, noticeTimer, readId = 0, reading = false, queued = null, history, report
const results = { answers:{seed:70004,checkpoint:160}, answersFirst:false, group: 'heads', seed: 29, comparator: 'fresh', full: false }
let selectedStudyHead = null, leaveAdapters, draftForm, draftScroll = 0
let selecting = false, traceRequest = null
let pendingPath = null, pendingDecision = null
let dateTarget=null, closeDates, dateSheetId=0
let movie, returnMovie, lens, fieldShown = 'prompt', playTimer, jumpOnLoad, returnTo
let studyClient, importing, revision = 0, saving = false
const study = { local: [], extra: [], prior: [], busy: false, kept: false, options: null, imported: false }
const p = () => data.pairs[data.active]
const fixed = () => p()?.prompt ?? data.config.prompt
const attrNum = (form, key) => Number(form.get(key))
const parentStep = () => data.timeline.base + pos
const clamp = n => Math.max(-data.timeline.base, Math.min(data.timeline.end, n))
const quiet = () => { $('#alert').hidden = true }

// Announce a settled checkpoint. Streaming every frame would drown out
// navigation, especially on the live CPU training path.
function snapshot() {
  if(!lens || busy || page!=='lab')return
  const {side}=lens
  if(movie) {
    const {a,b,step}=movie.frames[movie.index]
    return {step,side,shared:step<=movie.config.warmup,lens,vocab:movie.vocab,
      spec:movie.config.spec,prompt:movie.config.prompt,source:'Recording',
      probe:side==='B'&&b?b:a,other:side==='B'?a:b}
  }
  if(!data || !items || hidden)return
  const step=parentStep()
  const shared=pos<=0
  return {step,side,shared,lens,vocab:data.vocab,spec:data.config.spec,prompt,
    source:({recorded:'Recording',restored:'Recovered experiment',live:'Live run'})[data.source],
    first:!shared && pos===p()?.first && prompt===fixed(),
    probe:items[side].before,other:items[side==='B'?'A':'B'].before,edited:items[side].after}
}

let settleTimer, afterDraw=false
function settled() {
  clearTimeout(settleTimer)
  if(busy || playing || movie?.running || movie?.waiting || dialog.open)return
  settleTimer=setTimeout(()=>{
    if(busy || playing || movie?.running || movie?.waiting || dialog.open || reading)return
    const frame=snapshot()
    if(!frame?.probe)return
    const line=$('#checkpoint-status')
    let summary=checkpointText(frame)
    const edited=!movie && intervention && items?.[frame.side].after
    if(edited)summary+=' After edit, '+checkpointText({...frame,first:false,source:null,probe:edited})
    if(line.textContent!==summary)line.textContent=summary
    const slider=$('#quick-scrub')
    if(slider)slider.setAttribute('aria-valuetext',summary)
  },150)
}

function focusFirst(...targets) {
  for(const key of targets) {
    const target=$(key)
    if(target && target.getClientRects().length && !target.disabled){
      target.focus({preventScroll:true})
      if(target.matches(':focus-visible'))target.scrollIntoView({block:'nearest',inline:'nearest'})
      return
    }
  }
}

function visitControls() {
  if(page==='build')return focusFirst('[data-build=train]','[data-build=restart]','#model-message')
  if(page==='studio')return focusFirst('[data-studio=go]')
  focusFirst('.quick-time button:not(:disabled)','#film-scrub','#scrub','#top')
}

function focusAfterDraw() {
  if(afterDraw && !dialog.open && document.activeElement===document.body)
    focusFirst('.time-note [data-action=decide]', '#new-history', '[data-action=numbers]', '#scrub')
  afterDraw=false
}

function notice(text) {
  clearTimeout(noticeTimer)
  $('#notice').textContent = text
  $('#notice').hidden = false
  noticeTimer = setTimeout(() => { $('#notice').hidden = true }, 5000)
}

function error(text, retry = null) {
  const box = dialog.open ? $('#dialog-error') : $('#alert')
  box.hidden = false
  box.textContent = text
  if (!dialog.open && retry) {
    const again = document.createElement('button')
    again.type = 'button'
    again.id = 'retry-recording'
    again.className = 'secondary'
    again.textContent = 'Retry recording'
    again.onclick = retry
    box.append(again)
  }
  if (!dialog.open) box.insertAdjacentHTML('beforeend', iconButton('dismiss', 'Dismiss', 'close'))
}
const handle = err => error(err?.message || 'This action failed. Reload the recorded run to retry.')
function show(title, html) {
  stopPlayback()
  if (movie) paintMovie()
  dialog.innerHTML = `<div class="spread"><h2 id="dialog-title">${title}</h2>${iconButton('close', 'Close', 'close')}</div>
    <div id="dialog-error" role="alert" hidden></div>${html}`
  if (!dialog.open) dialog.showModal()
}

function progress(event) {
  if(event.type==='decision-progress'){
    const bar=document.getElementById('decision-progress-'+event.key)
    if(bar){bar.max=event.total;bar.value=event.updates}
    return
  }
  if (event.type==='scan') {
    const count=$('#scan-'+event.key)
    if(count) count.textContent=event.count
  }
  if (event.type === 'warning') error(event.message)
  if (event.type === 'fatal') failed()
  if (event.type === 'verified' && $('#verification')) $('#verification').textContent = 'Checked ' + event.checked + ' states…'
  if (event.type === 'progress') {
    data = event.value
    pos = data.timeline.end
    if (page === 'lab') {
      if (!$('#top')) display()
      else if (busy) refreshTop()
    }
  }
}

function resetStudy() {
  studyClient?.close()
  studyClient = null
  Object.assign(study, { local: [], prior: [], options: null, busy: false, kept: false, imported: false })
}

function failed() {
  revision++
  movie = null
  busy = false
  loading = false
  readId++
  dialog.close()
  stopPlayback()
  page = 'lab'
  $('#bar').innerHTML = '<strong>First Weights</strong>'
  pageRoot.innerHTML = `<h1>Training worker stopped</h1>
    <p>Unsaved updates are no longer available. Open a local copy or the recording to restart on CPU.</p>
    <div class="actions">${button('recorded', 'Open recording', 'undo', 'primary')}${button('files', 'Open a save', 'files', 'secondary')}</div>`
  data = null
  dirty = false
  chrome()
}

function chrome() {
  render($('#bar'),header(page, data, busy, hidden, movie))
  if (busy || study.busy || selecting || (loading && !movie)) {
    document.querySelectorAll('#bar button:not([data-action="stop"]):not([data-action="pause"])').forEach(el => { el.disabled = true })
  }
}

function clearLens() {
  pendingPath=pendingDecision=null
  lens = makeLens(data.config.spec)
  fieldShown = 'prompt'
  intervention = null
  tab = 'tokens'
  prompt = fixed()
  metric = data.config.tests && data.readings ? 'main' : 'loss'
  items = null
}

function resetView(value, mode, from = null) {
  stopPlayback()
  data = value
  busy = false
  loading = false
  movie = null
  returnMovie = null
  hidden = mode === 'recorded' && !guided(data)
  const previousLens=lens, previousField=fieldShown
  clearLens()
  if(mode==='trained' && previousLens) {
    fieldShown=previousField
    const {side,layer,head,view}=previousLens
    Object.assign(lens,{side,layer,head,view})
  }
  if (mode === 'restored' && value.view) {
    const view = value.view
    lens = view.lens
    prompt = view.prompt
    tab = view.tab
    intervention = tab === 'generate' ? null : view.intervention
    showHeadTest()
    from = view.at
  }
  if (selectedStudyHead != null && data.lesson === 'copy') lens.head = selectedStudyHead
  selectedStudyHead = null
  pos = clamp(from ?? (hidden ? 0 : data.done && !guided(data) && data.readings?.id !== 'clock' && data.timeline.verdict?.first ? data.timeline.verdict.first : data.timeline.end))
  page = 'lab'
  display()
}

// Verify in a separate worker and switch only on success. Cancellation,
// fetch failures and stale imports cannot overwrite a working experiment.
async function load(read, recorded = false) {
  if (busy || loading || study.busy) return
  loading = true
  stopPlayback()
  const ticket = importing = { cancel: new AbortController(), recorded }
  if (!recorded) show('Checking experiment', '<p id="verification" role="status">Checking text, checkpoints and recorded metrics…</p>' +
    button('cancelCheck', 'Cancel import', 'close', 'secondary'))
  chrome()
  const cancelReadTimeout = activityDeadline(() => ticket.cancel.abort(),60000)
  try {
    let cancelCheck
    const begin=()=>{
      const next = ticket.worker = new Client('./worker.js', event => {
        if (client === next) progress(event)
        else if (event.type === 'verified' && ticket === importing && ticket.worker === next) {
          arm(next)
          progress(event)
        }
      })
      return next
    }
    function arm(next) {
      cancelCheck?.()
      cancelCheck=activityDeadline(()=>next.close('The verification worker stopped responding.'),60000)
    }
    // For a built-in recording, fetch the archive and start the worker in
    // parallel. Never request an extra recording when local text is imported.
    const initial=recorded?begin():null
    const text=await read(ticket.cancel.signal)
    cancelReadTimeout()
    if(ticket!==importing)return
    const film=recorded && isFeature(recorded) && stories[recorded]
    const story=film ? {readings:film.readings,trail:film.trail} : null
    async function verify(next,retry) {
      arm(next)
      try {
        return await next.send('load',{text,recorded,story})
      } catch (err) {
        if (!retry || !next.closed || ticket !== importing) throw err
        notice('Recording interrupted. Retrying once…')
      } finally { cancelCheck() }
      return verify(begin(),false)
    }
    const value = await verify(initial??begin(),!!recorded)
    const next = ticket.worker
    if (ticket !== importing) return
    readId++
    queued = null
    client?.close()
    client = next
    revision++
    resetStudy()
    dirty = false
    if (movie && movie.key === recorded) {
      data = value
      loading = false
      if (movie.waiting || jumpOnLoad?.step != null) finishMovie(jumpOnLoad?.step ?? movie.stopStep)
    } else if (recorded && jumpOnLoad?.step != null) {
      data = value
      loading = false
      enterStep(jumpOnLoad.step)
    } else resetView(value, recorded ? 'recorded' : 'restored')
    if (!recorded)dateTarget=null
    if (!recorded) notice('Recovered and checked · ' + value.digest.slice(0, 12))
  } catch (err) {
    if (ticket === importing) throw err
  } finally {
    cancelReadTimeout()
    if (ticket.worker !== client) ticket.worker?.close()
    if (importing === ticket) {
      importing = null
      loading = false
      if(!ticket.recorded && $('#verification'))dialog.close()
      chrome()
      if(ticket.openStudy && data && !busy && ticket.worker===client && page==='lab') navigate('study').catch(handle)
    }
  }
}

function cancelImport(silent = false) {
  const ticket = importing
  if (!ticket) return
  importing = null
  loading = false
  ticket.cancel.abort()
  ticket.worker?.close()
  dialog.close()
  chrome()
  if (!silent) notice('Import cancelled. The current experiment is unchanged.')
}

function paintMovie(scrub = false) {
  if (movie) {
    const preview=pageRoot.querySelector('#v-preview')
    if(preview)drawPlanet(preview,[6,7,3,5],'The four target colors of Vela')
    const identity=focusIdentity(pageRoot)
    stepMovie(movie, lens, fieldShown, scrub)
    recoverFocus(pageRoot,identity)
    settled()
  }
}

async function openRecording(key = 'copy', link, thenStudy = false) {
  leaveAdapters?.()
  leaveAdapters = null
  closeDates?.()
  closeDates=null
  dateTarget=null
  stopPlayback()
  if (movie && loading) cancelImport(true)
  movie = null
  returnMovie = null
  jumpOnLoad = link
  fieldShown = 'main'
  quiet()
  readId++
  queued = null
  page = 'lab'
  if(isFeature(key)&&!stories[key]){
    loading=true
    chrome()
    pageRoot.innerHTML='<h1>Watch a transformer learn</h1><p role="status">Opening the training recording…</p>'
    let cancel
    try {
      const deadline=new Promise((_,fail)=>{cancel=activityDeadline(()=>fail(Error('Opening the recording timed out.')),45000)})
      await Promise.race([ensureFrames(),deadline])
      requireThat(stories[key],'Recording preview unavailable.')
    } catch {
      loading=false
      chrome()
      pageRoot.innerHTML='<h1>Recording unavailable</h1><p>The recording did not load. You can still start a new model or return to a saved project.</p>'+
        '<div class="actions"><a class="secondary" href="./">Reload lab</a>'+button('build','Build a model','build','primary')+
        button('files','Open a save','files','secondary')+'</div>'
      return
    } finally {cancel?.()}
    loading=false
  }
  if (isFeature(key) && link?.step == null) {
    const fresh = freshMovie(key)
    movie = fresh.movie
    lens = fresh.lens
    hidden = true
    pageRoot.innerHTML = filmLayout(key)
    paintMovie()
  } else {
    if (isFeature(key)) {
      const fresh = freshMovie(key)
      movie = fresh.movie
      lens = fresh.lens
      Object.assign(movie, { hidden: false, waiting: true })
      stepFrame(movie, link.step)
      pageRoot.innerHTML = filmLayout(key)
      paintMovie()
    } else {
      pageRoot.innerHTML = '<h1>The color of the sky</h1><p role="status">Opening the recorded experiment…</p>'
    }
  }
  window.scrollTo(0, 0)
  try {
    const verified=load(async signal => {
      const response = await asset('./runs/' + key + '.json', { signal })
      if (!response.ok) throw Error('Recording unavailable. Choose Train live to build it here.')
      return response.text()
    }, key)
    if(thenStudy&&importing)importing.openStudy=true
    await verified
  } catch (err) {
    jumpOnLoad = null
    if (movie) {
      movie.waiting = false
      movie.error = true
      paintMovie()
    } else if (data) resetView(data, 'return')
    else failed()
    error(err.message, () => {
      if (busy || loading || selecting || saving || study.busy) return
      replaceCurrent(() => openRecording(key, link))?.catch(handle)
    })
  }
}

function enterStep(step, guess) {
  const jump = jumpOnLoad
  jumpOnLoad = null
  const keepLens = !!movie
  stopPlayback()
  movie = null
  busy = false
  hidden = false
  page = 'lab'
  data.guess = guess ?? null
  if (!keepLens) clearLens()
  tab = 'tokens'
  items = null
  prompt = fixed()
  intervention = null
  if (jump?.step != null) {
    Object.assign(lens, { side: jump.side, layer: jump.layer, head: jump.head, position: null })
    intervention = interventionFor(lens, jump.effect)
    if (jump.effect?.startsWith('mute/')) lens.position=intervention.position
  }
  pendingPath=jump?.path??null
  pendingDecision=jump?.change??null
  pos = clamp(step - data.timeline.base)
  if (jump?.step!=null) { fieldShown='prompt'; showHeadTest() }
  if(jump?.slot!=null) {
    lens.view='training'
    traceRequest={slot:jump.slot,step}
  }
  afterDraw=keepLens || !!jump
  display()
}

function finishMovie(step) {
  if (!movie) return
  stopPlayback()
  if (step != null) stepFrame(movie, step)
  if (loading || data?.lesson !== movie.key || data.source !== 'recorded') {
    movie.waiting = true
    movie.stopStep = step
    if (movie.error) {
      movie.waiting = false
      error('Open the recording again or use Train live for full inspection.')
    }
    paintMovie()
    return
  }
  enterStep(step ?? movie.frames[movie.index].step, movie.guess)
}

function toggleMovie() {
  if (movie.running) { stopPlayback(); paintMovie(); return }
  const limit = movie.hidden ? movie.config.warmup : movie.frames.at(-1).step
  if (movie.frames[movie.index].step >= limit) movie.index = 0
  movie.running = true
  paintMovie()
  const current=movie
  function advance(){
    if(movie!==current||!movie.running)return
    const first = movie.score?.first
    const split = first == null ? null : movie.config.warmup+first
    if (!movie.hidden && pace.stop && split != null && movie.frames[movie.index].step < split &&
      movie.frames[movie.index+1]?.step >= split) return finishMovie(split)
    if(!nudge(movie, finishMovie))return
    paintMovie()
    schedule()
  }
  function schedule(){
    const beat=copyChapter(current)
    if(beat?.hold)$('#checkpoint-status').textContent='Step '+current.frames[current.index].step+'. '+beat.heading+'. '+beat.message
    const delay=beat?.hold || (current.hidden ? 340 : 225)
    playTimer=setTimeout(advance,delay/pace.speed)
  }
  schedule()
}

function lesson(key) {
  return replaceCurrent(() => {
    if (location.protocol !== 'file:') window.history.replaceState(null, '', '#' + key)
    return openRecording(key)
  })
}

// Following a second share link may change only the fragment. A skip
// link, malformed URL or pending edit must never replace an experiment.
window.addEventListener('hashchange', event => {
  if (event.newURL !== location.href) return
  const destination=isBuild(location.hash)?'build':studioRoute(location.hash)?'studio':dateRoute(location.hash)?'selection':location.hash==='#answers'?'findings':
    ['#lora','#scale','#badges'].includes(location.hash)?'lora':null
  const toStart=!location.hash && (route(new URL(event.oldURL).hash,null) || page==='lora' || page==='findings' || page==='selection' || page==='studio' || page==='build')
  const link=route(location.hash,toStart?{key:'copy'}:null)
  if(!destination && !link)return
  // Read-only result sheets may yield to a link. Leave a form in progress
  // intact and keep the address consistent with the open document.
  if(dialog.open && dialog.querySelector('#repair, #decision .trial-result')) dialog.close()
  if(dialog.open && dialog.querySelector('#teaching') && !dialog.querySelector('.omit-form'))dialog.close()
  const setAddress = url => {
    if (location.protocol !== 'file:') window.history.replaceState(null, '', url)
  }
  if(destination){
    if (busy || selecting || study.busy || saving || dialog.open || (loading && !movie)) {
      setAddress(event.oldURL)
      return notice('Finish the current action or open the link in a new tab.')
    }
    if(destination==='findings')results.answersFirst=true
    navigate(destination).catch(handle)
    return
  }
  const locked = busy || study.busy || selecting || saving || dialog.open || page === 'new' ||
    (loading && !importing?.recorded) || (study.local.length && !study.kept)
  if (dirty || locked) setAddress(event.oldURL)
  if (locked) return notice('Your work is still open. Open the recording link in another tab.')
  replaceCurrent(async () => {
    if (location.href !== event.newURL) setAddress(event.newURL)
    if (importing?.recorded) cancelImport(true)
    returnTo = null
    leaveAdapters?.()
    leaveAdapters = null
    if (link.step == null || data?.source !== 'recorded' || data.lesson !== link.key) {
      return openRecording(link.key, link)
    }
    // Reuse the verified worker for this recording. Reset all local probe
    // choices before applying only the coordinates encoded in the link.
    quiet()
    stopPlayback()
    movie = returnMovie = null
    jumpOnLoad = link
    enterStep(link.step, data.guess)
    window.scrollTo(0, 0)
  })?.catch(handle)
})

async function train(type, options = {}) {
  if (movie && loading && type === 'reproduce') cancelImport(true)
  if (busy || loading) return
  stopPlayback()
  movie = null
  jumpOnLoad = null
  dialog.close()
  if (!client || client.closed) client = new Client('./worker.js', progress)
  if (type==='new' || type==='reproduce') {
    resetStudy()
    dateTarget=options.checkDate??null
  } else if (type==='fork')dateTarget=null
  if (type === 'new' || type === 'reproduce') {
    const view=lens?.view
    lens = makeLens(type === 'new' ? options.config.spec : recipe(options.lesson).spec)
    if(type==='reproduce') lens.view=options.single?'training':view
    fieldShown = 'prompt'
    metric = options.config?.tests ? 'main' : 'loss'
  }
  items = null
  traceRequest=null
  client.pace(pace, fieldShown==='heads' ? lens.side : null)
  const was = client
  window.scrollTo(0, 0)
  revision++
  dirty = true
  busy = true
  hidden = false
  page = 'lab'
  intervention = null
  readId++
  quiet()
  chrome()
  $('#bar [data-action=pause]')?.focus({preventScroll:true})
  pageRoot.innerHTML = '<h1>Preparing training</h1><p role="status">Checking the model and backend…</p>' +
    button('pause', 'Pause', 'pause', 'secondary')
  try {
    const value = await client.send(type, options)
    if (client !== was || client.closed) return
    dirty = true
    if (dialog.querySelector('[data-action=confirmStop]')) dialog.close()
    if (options.studyCase && value.done) {
      const {step,alignedSlot:slot,hash}=options.studyCase
      traceRequest={step,slot,hash}
      lens.side='B'
    }
    afterDraw=true
    const target=dateTarget
    const matched=target && value.active===0 && value.config.spec.seed===target.seed && value.config.prompt===target.prompt
    const ready=matched && value.timeline.base+value.timeline.end>=target.step
    if(ready)lens.side='B'
    resetView(value, 'trained', ready?target.step-value.timeline.base:type === 'step' || options.single ? value.timeline.end : null)
    if(ready) {
      pendingDecision=target
      dateTarget=null
    } else if(!matched)dateTarget=null
    if (value.match !== undefined) {
      const line = value.match ? 'CPU reproduction matches every recorded state.' + (value.exact ? '' : ' Compare the numbers in Run details.') : 'Reproduction differs from the recording. Check replay on the original runtime.'
      if (value.match) notice(line)
      else error(line)
    }
  } catch (err) {
    if (client !== was || client.closed) return
    busy = false
    if (err.recovery) resetView(err.recovery, 'recovery')
    else if (data) display()
    else failed()
    handle(err)
  }
}

const resize = new ResizeObserver(() => draw())
function draw() {
  const plot = $('#plot')
  if (!plot || !data || page !== 'lab') return
  chartAt = curve(plot, data.timeline, pos, hidden, metric)
}
function preparePlot() {
  resize.disconnect()
  const plot = $('#plot')
  if (!plot) return
  resize.observe(plot)
  draw()
  plot.onclick = e => {
    if (!hidden && !busy) go(chartAt(e))
  }
}

function updateMap() {
  const root=$('#map-area')
  if (!root || !data || hidden) return
  render(root,learningMap(data,pos,lens,busy))
  paintLearningMap(root,data)
}

function openSample(side,index,column,focus=false) {
  if (busy || movie || !data?.readings) return
  stopPlayback()
  const rows=data.readings[side].points
  const row=rows[Math.min(rows.length-1,Math.max(0,column))]
  const mark=selection(data.readings,side,index,row.step)
  prompt=mark.prompt
  intervention=null
  tab='tokens'
  Object.assign(lens,{side,example:mark.index,position:null,cell:null,focus:null,mask:15})
  go(mark.step - data.timeline.base)
  if (focus) document.querySelector('.sample-field[data-side="'+side+'"]')?.focus({preventScroll:true})
  else ($('#spotlight') || $('#labScope'))?.scrollIntoView({block:'start'})
}

function refreshTop() {
  if (!$('#top') || hidden) return
  const identity=focusIdentity($('#top'))
  lens.playing=playing
  const quick=$('[data-action="quickPlay"]')
  if(quick) {
    quick.innerHTML=icon(playing?'pause':'play')
    quick.setAttribute('aria-label',(playing?'Pause':'Play')+' the training history')
  }
  if (guided(data)) {
    render($('#top'),playbackBar(data,pos,playing,busy,fieldShown,lens,intervention))
    if (busy) render($('#spotlight'),stageBody(data,pos,lens,null,fixed(),null,true))
  } else {
    render($('#top'),livePanel(data,busy,pos,metric,playing))
    if (busy && $('#labScope')) render($('#labScope'),customStage(data,pos,lens,null,fixed(),null,true))
  }
  chrome()
  preparePlot()
  updateMap()
  recoverFocus($('#top'),identity,'#scrub')
}

function display() {
  chrome()
  if (page !== 'lab' || !data) return
  pageRoot.innerHTML = viewer(data, hidden, pos, metric, playing, busy, lens, fieldShown, intervention)
  drawMaps(pageRoot)
  preparePlot()
  updateMap()
  if (!busy) read()
}

function temperatureCheck() {
  if (!$('#math-rows') || !items) return
  lens.temperature = Number($('#temperature').value)
  lens.tokenId = Number($('#math-token').value)
  $('#temperature-result').textContent = fmt(lens.temperature,2)
  $('#math-rows').innerHTML = mathRows(items,lens.tokenId,lens.temperature)
}

function paint() {
  if (items && $('#inspector')) {
    const identity=focusIdentity(pageRoot)
    lens.playing=playing
    if ($('#labScope')) {
      render($('#labScope'),customStage(data,pos,lens,items,prompt,intervention,false))
      $('#labScope').removeAttribute('aria-busy')
    }
    if ($('#spotlight')) {
      render($('#spotlight'),stageBody(data,pos,lens,items,prompt,intervention,false))
      $('#spotlight').removeAttribute('aria-busy')
    }
    $('#inspector').innerHTML = inspector(data, items, { hidden, pos, tab, prompt, intervention, lens })
    if (returnTo) {
      const target = $(returnTo)
      if (target) {
        target.scrollIntoView({ block: 'start' })
        target.focus({ preventScroll: true })
      }
      returnTo = null
    }
    $('#inspector').removeAttribute('aria-busy')
    recoverFocus(pageRoot,identity,'.analysis')
    focusAfterDraw()
    settled()
    if (pendingDecision!=null) {
      const step=pendingDecision
      pendingDecision=null
      if (!dialog.open) testUpdate(typeof step==='number'?step:step.step,typeof step==='number'?null:step).catch(handle)
    }
    if (pendingPath) {
      const initial=pendingPath
      pendingPath=null
      if (!dialog.open) followSignal(initial).catch(handle)
    }
    if (traceRequest) {
      const request=traceRequest
      traceRequest=null
      if(request.hash && items.B.hash!==request.hash)
        error('The original study checkpoint did not reproduce on this browser. Compare replay in Run details.')
      else if (request.step==null || request.step===parentStep()) inspectTeaching(request.slot)?.catch(handle)
    }
  }
}

// Latest-only queue. Dragging through hundreds of steps cannot flood the worker.
async function read() {
  if (fieldShown==='heads' && (!data.canTestHeads || prompt!==fixed())) fieldShown='prompt'
  const headMode = fieldShown==='heads' ? effectMode(lens,intervention) : null
  queued = { id: ++readId, options: { at: pos, prompt, intervention, headMode, tab: hidden ? 'opening' : tab, ...lens } }
  $('#spotlight')?.setAttribute('aria-busy', 'true')
  $('#labScope')?.setAttribute('aria-busy', 'true')
  $('#inspector')?.setAttribute('aria-busy', 'true')
  if (reading) return
  reading = true
  try {
    while (queued) {
      const req = queued
      queued = null
      try {
        const result = await client.send('inspect', req.options)
        if (req.id === readId && !busy) {
          items = result
          if (result.effects) data.effects = result.effects
          if (fieldShown==='heads' || $('#top .testing-heads')) refreshTop()
          paint()
        }
      } catch (err) {
        if (req.id === readId) {
          handle(err)
          if (intervention) {
            intervention = null
            read()
          } else {
            $('#inspector')?.removeAttribute('aria-busy')
            $('#spotlight')?.removeAttribute('aria-busy')
            $('#labScope')?.removeAttribute('aria-busy')
          }
        }
      }
    }
  } finally { reading = false }
}

function go(index, scrub = false) {
  if (busy || hidden) return
  pos = clamp(index)
  if (intervention?.kind === 'rate' && (pos <= 0 || data.timeline.A[parentStep()]?.backend !== 'cpu')) intervention = null
  if (scrub) {
    $('#step').textContent = parentStep()
    if (guided(data)) {
      const spare = document.createElement('div')
      spare.innerHTML = playbackBar(data, pos, false, false, fieldShown,lens,intervention)
      for (const key of ['.spark', '.timeline-fill', '.jumps', '.reel-head', '.pick-history', '.winner-lanes']) {
        $('#top ' + key)?.replaceWith(spare.querySelector(key))
      }
      const slider = $('#scrub')
      slider.setAttribute('aria-valuetext',spare.querySelector('#scrub').getAttribute('aria-valuetext'))
    }
    const legend = $('#legend')
    if (legend) {
      const spare = document.createElement('div')
      spare.innerHTML = livePanel(data, busy, pos, metric, playing)
      legend.innerHTML = spare.querySelector('#legend').innerHTML
      if ($('.challenge-curve')) $('.challenge-curve').replaceWith(spare.querySelector('.challenge-curve'))
    }
    const prev = $('[data-action="prev"]'), next = $('[data-action="next"]')
    if (prev) prev.disabled = parentStep() === 0
    if (next) next.disabled = pos === data.timeline.end
    draw()
    updateMap()
  } else refreshTop()
  read()
}
function stopPlayback() {
  clearTimeout(playTimer)
  if (movie) movie.running = false
  clearInterval(playback)
  playing = false
}
function togglePlayback() {
  if (playing) { stopPlayback(); refreshTop(); settled(); return }
  if (pos === data.timeline.end) pos = -data.timeline.base
  playing = true
  refreshTop()
  read()
  playback = setInterval(() => {
    if (reading) return
    if (pos >= data.timeline.end) { stopPlayback(); refreshTop(); settled() }
    else go(pos + 1)
  }, 230)
}

async function drawResults(focus) {
  const info = await findings()
  if (page !== 'findings') return
  pageRoot.innerHTML = findingsView(info, results)
  if (focus) $(focus)?.focus({ preventScroll: true })
}

function trainDate(entry) {
  const start=()=>{
    closeDates?.()
    closeDates=null
    returnMovie=null
    if(location.protocol!=='file:')window.history.replaceState(null,'',location.pathname+location.search)
    const config=caseRecipe(entry)
    return train('new',{config,train:true,backend:'cpu',checkDate:entry}).catch(handle)
  }
  return replaceCurrent(start)
}

async function navigate(next) {
  if (movie && next === 'lab') return
  if (movie && loading) {
    if (next === 'study') {
      importing.openStudy=true
      return notice('Opening local research when the recording is ready…')
    }
    cancelImport(true)
  }
  if (busy || loading || study.busy || selecting) return
  if (page===next && (page==='new'||page==='build')) {
    if(page==='build'&&!$('#model-dialog')?.open){
      if(location.hash==='#build/scale')$('[data-build=native]')?.click()
      if(location.hash==='#build/trace')$('[data-build=recorded]')?.click()
    }
    return
  }
  if (page==='build' && isBuild(location.hash) && location.protocol!=='file:')
    window.history.replaceState(null,'',location.pathname+location.search)
  if (page==='studio' && next!=='studio' && studioRoute(location.hash)&&location.protocol!=='file:')
    window.history.replaceState(null,'',location.pathname+location.search)
  if (page==='new' && $('#new-form')) {
    draftScroll = window.scrollY
    draftForm = Array.from(pageRoot.childNodes)
  }
  leaveAdapters?.()
  leaveAdapters=null
  closeDates?.()
  closeDates=null
  if(location.protocol!=='file:' && page==='selection' && next!=='selection' && dateRoute(location.hash))
    window.history.replaceState(null,'',location.pathname+location.search)
  if(location.protocol!=='file:' && page==='findings' && next!=='findings' && location.hash==='#answers')
    window.history.replaceState(null,'',location.pathname+location.search)
  if (location.protocol !== 'file:' && page==='lora' && next!=='lora' && ['#lora','#scale','#badges'].includes(location.hash))
    window.history.replaceState(null,'',location.pathname+location.search)
  const id = movie?.key
  if (movie) {
    stopPlayback()
    movie = null
    jumpOnLoad = null
    if (data) {
      clearLens()
      hidden = false
      pos = data.timeline.end
    }
  }
  if (next === 'lab' && returnMovie) {
    const key = returnMovie
    returnMovie = null
    return openRecording(key)
  }
  if (id) returnMovie = id
  if (selecting) return
  if (next === 'lab' && !data) return openRecording()
  if (!data && next === 'study') return openRecording('copy',undefined,true)
  stopPlayback()
  readId++
  resize.disconnect()
  page = next
  quiet()
  chrome()
  if (page === 'lab') display()
  if (page === 'new') {
    if (draftForm) {
      pageRoot.replaceChildren(...draftForm)
      draftForm=null
    } else { pageRoot.innerHTML=newRun(); draftScroll=0 }
    estimate()
  }
  if (page==='build') {
    if(location.protocol!=='file:'&&!isBuild(location.hash))window.history.replaceState(null,'','#build')
    leaveAdapters=mountBuilder(pageRoot)
  }
  if (page==='studio') leaveAdapters=mountStudio(pageRoot,notice)
  if (page==='lora') leaveAdapters=mountAdapters(pageRoot)
  if (page === 'guide') {
    pageRoot.innerHTML = guide()
    drawPlanet($('#guide-world'),[6,7,3,5],'Vela with a pink sky, purple ocean, yellow grass and black snow')
  }
  if (page==='selection') {
    const ticket=++dateSheetId
    const initial=dateRoute(location.hash)??{}
    if(location.protocol!=='file:' && !dateRoute(location.hash))window.history.replaceState(null,'','#selection')
    pageRoot.innerHTML='<h1>When does one update matter?</h1><p role="status">Opening the measured predictions…</p>'
    try {
      const reports=await loadDates()
      if(page!=='selection'||ticket!==dateSheetId)return
      closeDates=mountDates(pageRoot,reports,initial,trainDate,notice)
    } catch(err) {
      if(page!=='selection'||ticket!==dateSheetId)return
      pageRoot.innerHTML='<h1>Study unavailable</h1><p>The local report could not be opened. Your current experiment is unchanged.</p>'+
        button('selection','Try again','undo','secondary')+button('lab','Back to lab','prev','link')
      handle(err)
    }
  }
  if (page === 'findings') {
    pageRoot.innerHTML = '<h1>Lab findings</h1><p role="status">Opening the published measurements…</p>'
    await drawResults()
  }
  if (page === 'files') {
    pageRoot.innerHTML = files()
    try {
      const rows = await stored('list')
      if (page === 'files') pageRoot.innerHTML = files(rows)
    } catch { if (page === 'files') pageRoot.innerHTML = files([], 'Storage unavailable. Import and download still work.') }
  }
  if (page === 'study') {
    pageRoot.innerHTML = studyView(data, study, report)
    if (!report) {
      try {
        const response = await asset('./runs/summary.json')
        if (response.ok) report = await response.json()
        if (page === 'study' && !study.busy && report) {
          const container = document.createElement('div')
          container.innerHTML = studyView(data, study, report)
          $('.paper')?.replaceWith(container.querySelector('.paper'))
        }
      } catch { /* The controller works offline without the published report. */ }
    }
  }
  pageRoot.focus({ preventScroll: true })
  window.scrollTo(0, page==='new'?draftScroll:0)
}

function privateMode(clear) {
  const separate=$('#source').value==='separate'
  const custom = $('#source').value === 'private' || separate
  $('#private').hidden = !custom || separate
  $('#train-label').textContent=separate?'Training corpus':'Corpus'
  $('#validation-input').hidden=!separate
  $('#validation').disabled=!separate
  $('#validation').required=separate
  $('#clock-intro').hidden = $('#source').value !== 'clock'
  if (clear) {
    setTreatment($('#new-form'),null)
    $('#validation').value=''
    const source = $('#source').value
    const c = source === 'clock' ? clockTask() : recipe(source === 'copy' ? 'copy' : 'sky')
    $('#new-form [name="tests"]').value = c.tests ? c.tests.map(t => t.prompt + t.answer).join('\n') : ''
    $('#challenges').open = !!c.tests
    $('#new-form [name="title"]').value = custom ? 'My experiment' : c.title
    $('#corpus').value = custom ? '' : c.texts.train + c.texts.validation
    if (!custom) {
      for (const [key,value] of Object.entries({decay:0,ramp:0,clip:1,schedule:'flat',duration:''})) $('#new-form').elements[key].value=value
      for (const [name, value] of Object.entries({ ...c.spec, warmup: c.warmup, initialRate: c.initialRate, updates: c.updates,
        prompt: c.prompt, rateA: c.rateA, rateB: c.rateB })) $('#new-form [name="' + name + '"]').value = value
    }
  }
  $('#counts').textContent = separate?'The model fits its alphabet on training only. Use a combined total of up to 256 KiB.':custom
    ? 'The final 15% or one context plus a target is held out. Maximum 256 KiB and 255 unique training characters.'
    : 'Built-in text has a fixed held-out split. Editing this text starts a private run.'
  estimate()
}

function countEdits() {
  const text = Array.from($('#alternate').value)
  const original = Array.from(data.config.texts.train)
  const known = new Set(data.vocab)
  let changed = 0, unknown = 0
  for (const [i,ch] of text.entries()) {
    if (original[i] !== ch) changed++
    if (!known.has(ch)) unknown++
  }
  const delta = text.length - original.length
  const message = delta ? (delta > 0 ? 'Remove ' : 'Add ') + num(Math.abs(delta)) + ' characters to match A.' :
    unknown ? 'Replace ' + num(unknown) + ' characters outside the training vocabulary.' :
      !changed ? 'Change at least one character.' : ''
  $('#alternate-summary').textContent = num(text.length) + ' characters · ' + (message || num(changed) + ' changed positions')
  return message
}
function updateFactor() {
  const text = $('#factor').value === 'text'
  const form = $('#fork-form').elements
  $('#text-fork').hidden = !text
  $('#rate-help').hidden = text
  form.alternate.disabled = !text
  form.rateB.readOnly = text
  if (text) {
    if (!form.alternate.value) form.alternate.value = data.config.texts.train
    form.rateA.value = form.rateB.value = p()['rate' + form.side.value]
    countEdits()
  } else {
    form.rateA.value = p().rateA
    form.rateB.value = p().rateB
  }
}

function pairOptions(form) {
  const n = k => attrNum(form, k)
  return { backend: form.get('backend'), guess: form.get('guess') || null, prompt: form.get('prompt'),
    rateA: n('rateA'), rateB: n('rateB'), updates: n('updates') }
}
function startOptions(form) {
  const spec = readShape(form)
  const privateText = ['private','separate'].includes(form.get('source'))
  const texts = dataFor(form)
  const vocabulary = corpus(texts, spec.context).vocab
  const lines = form.get('tests')
  const tests = lines ? customTests(lines, vocabulary, spec.context) : undefined
  const { backend, guess, ...pair } = pairOptions(form)
  return { backend, guess, config: { ...pair, spec, texts, tests, treatment:treatmentFor($('#new-form')), privateText: privateText || !!tests, title: form.get('title'),
    warmup: attrNum(form, 'warmup'), initialRate: attrNum(form, 'initialRate') } }
}

function replaceCurrent(action) {
  if (!dirty) return action()
  show('Replace unsaved run?', '<p>Starting another experiment will replace the active run. Save a copy to keep your changes.</p>' +
    '<div class="actions">' + button('save', 'Save a copy', 'save', 'primary') +
      button('replace', 'Replace this run', '', 'secondary') + '</div>')
  $('[data-action="replace"]').onclick = e => {
    e.stopPropagation()
    dialog.close()
    Promise.resolve(action()).catch(handle)
  }
}

function exported(kind, side) {
  if (!data || client.closed) throw Error('Open an experiment first.')
  const view = kind === 'full' && !hidden && !movie && lens ? { at: pos, tab, prompt, lens, intervention } : null
  return client.send('export', { kind, side, at: pos, guess: data.guess, view })
}
async function saveCopy() {
  if (loading || saving || busy) return
  saving = true
  const stamp = revision, snapshot = data, name = data.config.title
  const saveDialog = dialog.open && $('#dialog-title')?.textContent === 'Save on this device?'
  try {
    const content = await exported('full')
    try {
      await stored('save', { id: crypto.randomUUID(), name, time: Date.now(), content, bytes: new Blob([content]).size,
        step: snapshot.timeline.base + snapshot.timeline.end, pairs: snapshot.pairs.length })
    } catch { throw Error('Could not store the run locally. Download the experiment JSON to keep it.') }
    if (stamp === revision && snapshot === data) {
      dirty = false
      if (saveDialog && $('#dialog-title')?.textContent === 'Save on this device?') dialog.close()
      notice('Saved on this device · ' + name)
    } else notice('Saved the earlier checkpoint. Newer changes were not saved.')
    if (page === 'files' && !loading) await navigate('files')
  } finally { saving = false }
}

async function sample(form) {
  const result = $('#generated')
  result.textContent = 'Generating…'
  const at = pos
  const parts = await Promise.all(['A', 'B'].map(async side => {
    const output = await client.send('sample', { at, side, prompt, seed: attrNum(form, 'sampleSeed'),
      temperature: attrNum(form, 'temperature'), count: attrNum(form, 'count') })
    return '<section><h3>Branch ' + side + '</h3><pre>' + esc(prompt + output) + '</pre></section>'
  }))
  result.innerHTML = '<div class="lower">' + parts.join('') + '</div>'
}

async function sourceHistory() {
  if (!history) {
    const response = await asset('./runs/history.json', { signal: AbortSignal.timeout(20000) })
    if (!response.ok) throw Error('Source trials unavailable. Try fresh search.')
    history = await response.json()
  }
  return history
}

async function loadSearch(file, transfer) {
  requireThat(file.size <= journalLimit, 'Search file exceeds 512 KiB.')
  if (study.busy) return
  const current = data
  const raw = await file.text()
  const restored = await restoreJournal(raw, current.config, transfer ? [] : await sourceHistory(), transfer)
  if (current !== data || study.busy || page !== 'study') return
  if (transfer) {
    study.extra = [...study.extra, ...restored.local].slice(-128)
    notice('Added ' + restored.local.length + ' observations to future history searches.')
  } else {
    Object.assign(study, restored, { imported: true, kept: false })
    notice('Reopened ' + restored.local.length + ' trials. Continue uses the original search settings.')
  }
  await navigate('study')
}

async function search(options, resume = false) {
  if (study.busy) return
  if (!resume) {
    study.options = options
    study.local = []
    study.kept = false
    study.prior = options.method === 'history' ? study.extra.map(observation) : []
    study.imported = false
  }
  const drawStudy = () => { chrome(); pageRoot.innerHTML = studyView(data, study, report) }
  study.busy = true
  drawStudy()
  const current = studyClient = new Client('../study/worker.js', event => {
    if (event.type === 'trial') { study.local = event.value.local; drawStudy() }
    if (event.type === 'trialStep' && $('#study-progress')) {
      $('#study-progress').textContent = 'Trial ' + (event.slot + 1) + ' · rate ' + event.rate +
        ' · step ' + event.step + ' / ' + event.steps
    }
    if (event.type === 'warning') error(event.message)
  })
  try {
    if (['history', 'previous'].includes(options.method)) await sourceHistory()
    const prior = [...(history || []), ...study.prior]
    await current.send('run', { ...options, config: data.config, prior, local: study.local })
  } finally {
    current.close()
    study.busy = false
    if (page === 'study') drawStudy()
  }
}

function focusPrompt(text) {
  lens.example = null
  prompt = text
  updateMap()
  intervention = null
  lens.position = null
  lens.cell = null
  lens.focus = null
  lens.mask = 15
  read()
}

function observe(patch, clear = true) {
  if (!movie && !busy) stopPlayback()
  Object.assign(lens, patch)
  if (clear) intervention = null
  if (movie) return paintMovie()
  if (!busy) return read()
  if (fieldShown==='heads') client.pace(pace,lens.side)
  refreshTop()
}

function freshDisplay() {
  if (movie) paintMovie()
  else if (busy) refreshTop()
  else if (items) paint()
}

// Jump to the exact stored checkpoint that generated the selected cell.
function openHeadPoint(id, col, keyboard = false) {
  const rows = data?.effects?.samples
  if (busy || movie || selecting || !rows?.length || fieldShown!=='heads') return
  stopPlayback()
  id = Math.max(0,Math.min(3,id))
  const at = rows[Math.max(0,Math.min(rows.length-1,col))].step
  const { mode, side } = data.effects
  prompt = fixed()
  tab = 'tokens'
  Object.assign(lens,{side,layer:Math.floor(id/2),head:id%2,example:null,position:null,cell:null,focus:null,view:'network'})
  intervention = interventionFor(lens,mode)
  lens.originalFlow=false
  lens.position=intervention.position ?? null
  go(at-data.timeline.base)
  if (keyboard) $('#top .head-strip[data-id="'+id+'"]')?.focus({preventScroll:true})
  else if (window.innerWidth<820) $('#spotlight')?.scrollIntoView({block:'start'})
}

function showHeadTest() {
  if (data?.canTestHeads && prompt === fixed() && publicMode(lens,intervention) !== 'view') fieldShown='heads'
  else if (fieldShown==='heads' && (intervention || prompt !== fixed())) fieldShown='prompt'
}

function applyEdit(edit) {
  stopPlayback()
  if (tab === 'generate') tab = 'tokens'
  intervention = edit
  lens.originalFlow = false
  showHeadTest()
  if(fieldShown==='heads') refreshTop()
  dialog.close()
  return read()
}

function quickStep(delta) {
  stopPlayback()
  if(movie) {
    const end=movie.hidden?movie.frames.findLastIndex(row=>row.step<=movie.config.warmup):movie.frames.length-1
    movie.index=Math.min(end,Math.max(0,movie.index+delta))
    paintMovie()
  } else go(pos+delta)
}

async function inspectTeaching(slot) {
  stopPlayback()
  if (busy) {
    traceRequest={slot}
    client.pause()
    return
  }
  if (movie) {
    const step=movie.frames[movie.index].step
    traceRequest={slot,step}
    return finishMovie(step)
  }
  if (!items?.[lens.side]?.row.update) return notice('This checkpoint starts a path. Advance one step to trace its batch.')
  const answer = data.config.tests?.find(t=>t.prompt===prompt)?.answer ?? expectedFor(data.lesson,prompt)?.answer
  const id=data.vocab.indexOf(answer)
  const link = (data.source==='recorded'||data.match) && prompt===fixed() && data.active===0 ?
    i=>publicBase()+'#'+[data.lesson,parentStep(),lens.side,lens.layer+1,lens.head+1,'answer',i+1].join('/') : null
  await openTeaching({dialog,show,client,data,side:lens.side,at:pos,prompt,slot,link,focus:id>=0?id:undefined,
    onWeight:index=>{
      tab='update'
      returnTo='.analysis'
      return observe({index})
    }, onFork:options=>train('fork',options)})
}

async function followSignal(initial=null) {
  if (busy || !data.canTestHeads || prompt!=='BEACHBE') return
  const single=intervention?.kind==='activation' && intervention.stage==='head' &&
    intervention.layer===0 && intervention.channel==null && intervention.value===0 &&
    intervention.donor==null && intervention.position!=null && intervention.position<6
  const {side}=lens
  const position=single?intervention.position:2
  const upstream=single?intervention.head:1
  const options={side,at:pos,position,upstream}
  const address=(data.source==='recorded' || data.match) ?
    publicBase()+'#copy/'+parentStep()+'/'+side+'/1/'+(upstream+1)+'/mute/'+(position+1)+'/path':null
  await openPath({dialog,show,client,options,address,initial,vocab:data.vocab})
}

async function testUpdate(change=null,studyCase=null) {
  if(movie || busy || !items || !available(data,parentStep()))return notice('Choose a completed CPU update after the fork.')
  const sourceUrl=(data.source==='recorded'||data.match) && !data.active && data.lesson && prompt===fixed() ?
    publicBase():null
  stopPlayback()
  if(intervention) {
    intervention=null
    showHeadTest()
    refreshTop()
    await read()
  }
  await openDecision({dialog,show,client,data,sourceUrl,change,studyCase,notify:notice,onError:handle,
    options:{side:lens.side,step:parentStep(),prompt},
    onKeep:next=>{
      revision++
      dirty=true
      lens.side='B'
      if(location.protocol!=='file:' && location.hash)window.history.replaceState(null,'',location.pathname+location.search)
      resetView(next,'trained',next.timeline.end)
      window.scrollTo(0,0)
      $('#new-history')?.focus({preventScroll:true})
    }})
}

const actions = {
  selection: () => {
    dialog.close()
    return navigate('selection')
  },
  toHistory: visitControls,
  toInspector: () => focusFirst('#model-message','#v-prompt','.analysis','#inspector'),
  keys: () => show('Keyboard controls',keyGuide),
  numbers: () => {
    const frame=snapshot()
    if(frame?.probe)show('Numbers at step '+frame.step,numericView(frame))
  },
  parentPair: () => {
    const parent=p()?.parent
    if(parent)return selectPair(parent.pair,{step:parentStep(),side:parent.side})
  },
  changeStep: el => {
    stopPlayback()
    prompt=fixed()
    lens.cell=lens.example=lens.position=null
    actions.jump(el)
  },
  decide: () => testUpdate(),
  inspectSplit: () => {
    if(!movie)return
    const step=movie.config.warmup+movie.score.first
    movie.hidden=false
    fieldShown='prompt'
    lens.side='B'
    finishMovie(step)
    window.scrollTo(0,0)
  },
  routing: () => followSignal(),
  teach: () => inspectTeaching(),
  single: () => train('reproduce',{lesson:movie?.key ?? data.lesson,guess:movie?movie.guess:data.guess,single:true}),
  profile: applyProfile, fitSteps,
  removeTreatment: () => {
    setTreatment($('#new-form'),null)
    estimate()
    $('#new-form [name=rateA]').focus()
    notice('Training will use a single corpus and the two rates shown.')
  },
  recipeFile: () => recipeSheet({dialog,show,notify:notice,
    config:()=>{
      const form=$('#new-form')
      requireThat(form.checkValidity(),'Check the required fields and value ranges in the draft.')
      return startOptions(new FormData(form)).config
    },
    apply:c=>{
      fillRecipe($('#new-form'),c)
      privateMode(false)
      $('#source').focus()
      notice('Recipe loaded. Review the split and settings before training.')
    },
    prepare:config=>replaceCurrent(()=>train('new',{backend:'cpu',config,train:false}).catch(handle))}),
  mapReset: () => { focusPrompt(fixed()); ($('#spotlight') || $('#labScope'))?.scrollIntoView({block:'start'}) },
  lesson: el => { dialog.close(); return lesson(el.dataset.key) },
  filmPlay: toggleMovie,
  compareFlow: () => {
    lens.originalFlow=!lens.originalFlow
    freshDisplay()
  },
  perspective: el => { lens.view = el.dataset.view; freshDisplay() },
  readModel: () => show('How to read the network',modelHelp),
  matrix: el => {
    tab = 'update'
    returnTo = '.analysis'
    return observe({ index: Number(el.dataset.index) })
  },
  breakpoint: () => {
    pace.stop = !pace.stop
    if (busy) client.pace(pace, fieldShown==='heads' ? lens.side : null)
    if (movie) paintMovie()
    else refreshTop()
  },
  tempo: () => {
    if (movie) {
      pace.speed = pace.speed === 1 ? 2 : pace.speed === 2 ? .5 : 1
      if (movie.running) { stopPlayback(); toggleMovie() }
      else paintMovie()
    } else {
      pace.hz = pace.hz === 0 ? 12 : pace.hz === 12 ? 3 : 0
      client.pace(pace, fieldShown==='heads' ? lens.side : null)
      refreshTop()
    }
  },
  skip: () => finishMovie(movie.frames.at(-1).step),
  quickBack: () => quickStep(-1),
  quickNext: () => quickStep(1),
  quickPlay: () => movie ? toggleMovie() : togglePlayback(),
  chartField: el=>{
    fieldShown=el.dataset.field
    if(movie) return paintMovie()
    if(busy) client.pace(pace, fieldShown==='heads' ? lens.side : null)
    refreshTop()
    if(fieldShown==='heads' && !busy) {
      stopPlayback()
      if(prompt!==fixed()) return focusPrompt(fixed())
      if(publicMode(lens,intervention)==='view') intervention=null
      return read()
    }
  },
  headMode: el=>{
    const edit=interventionFor(lens,el.dataset.mode)
    lens.position=edit?.position ?? null
    return applyEdit(edit)
  },
  headPeak: el=>openHeadPoint(Number(el.dataset.id),Number(el.dataset.col)),
  historyStep: el=>{
    stopPlayback()
    prompt=fixed()
    intervention=null
    Object.assign(lens,{side:el.dataset.side,position:null,example:null,cell:null,focus:null})
    go(Number(el.dataset.step)-data.timeline.base)
  },
  toggleScore: () => {
    fieldShown = fieldShown === 'main' ? 'other' : 'main'
    if (movie) paintMovie()
    else refreshTop()
  },
  exchange: () => applyEdit({ kind:'rate' }),
  isolate: () => {
    stopPlayback()
    intervention = null
    tab = 'changes'
    lens.side = 'B'
    lens.mask = 15
    lens.focus = items.B.before.top
    returnTo = '.analysis'
    return read()
  },
  hit: el => {
    lens.example = null
    lens.side = 'B'
    lens.position = null
    lens.cell = null
    prompt = fixed()
    actions.jump(el)
  },
  jump: el => {
    stopPlayback()
    intervention = null
    go(Number(el.dataset.step) - data.timeline.base)
  },
  onset: el => {
    lens.side = 'B'
    actions.jump(el)
    const r = data.readings.B.onset
    notice('At least 75% correct at three samples from step ' + r.step + ' through ' + r.confirmed + '.')
  },
  design: () => show('Experiment design', design(movie?.key || data.lesson, movie ? null : data.config)),
  aboutHeads: () => show('Reading attention', arcsHelp),
  head: el => observe({ head: Number(el.dataset.head), layer: Number(el.dataset.layer), cell: null }),
  side: el => observe({ side: el.dataset.side, mask: 15, cell: null }),
  point: el => {
    const position = Number(el.dataset.at)
    return observe({ position: lens.position === position ? null : position, cell: null }, false)
  },
  cell: el => {
    const r = Number(el.dataset.row), c = Number(el.dataset.col)
    return observe({ cell: { r, c }, position: c }, false)
  },
  channel: el => observe({ channel: Number(el.dataset.at) }, false),
  mute: () => applyEdit(interventionFor(lens, 'mute')),
  swap: () => applyEdit(interventionFor(lens, 'swap')),
  patch: () => show('Patch an activation', patchForm(data, items, lens, prompt)),
  weight: el => observe({ index: Number(el.dataset.index) }),
  largest: () => observe({ index: null }),
  zero: () => applyEdit({ kind: 'weight', index: items[lens.side].weight.index, value: 0, side: lens.side }),
  allGroups: () => observe({ mask: 15 }),
  group: el => observe({ mask: lens.mask ^ (1 << Number(el.dataset.index)) }),
  mask: el => observe({ mask: Number(el.dataset.mask) }),
  editExample: el => show('Change one training example', exampleForm(data, items[lens.side], Number(el.dataset.index), lens.side)),
  challenge: el => {
    const row = items[lens.side].tests[el.dataset.key][Number(el.dataset.index)]
    tab = 'tokens'
    returnTo = guided(data) ? '#spotlight' : '#inspector'
    focusPrompt(row.prompt)
  },
  donor: el => applyEdit(interventionFor(lens, el.dataset.mode)),
  impactStep: el => {
    stopPlayback()
    go(Number(el.dataset.step) - data.timeline.base)
  },
  backToSignal: () => $('#spotlight')?.scrollIntoView({ block: 'start' }),
  why: () => $('#causality')?.scrollIntoView({ block: 'start' }),
  researchResults: () => { results.answersFirst=false; return navigate('findings') },
  answers: () => { results.answersFirst=true; return navigate('findings') },
  omissionSeed: el=>{
    results.answers.seed=Number(el.dataset.seed)
    return drawResults('[data-action=omissionSeed][aria-pressed=true]')
  },
  replaySeed: () => replaceCurrent(async()=>{
    const report=await findings()
    const point=report.omission.fixed.points.find(p=>p.seed===results.answers.seed)
    const config=recipe('copy')
    config.spec.seed=point.seed
    config.updates=point.step-config.warmup
    config.title+=' · seed '+point.seed
    if(location.protocol!=='file:' && location.hash==='#answers')
      window.history.replaceState(null,'',location.pathname+location.search)
    return train('new',{config,studyCase:point,train:true,backend:'cpu'})
  }),
  resultGroup: el => {
    results.group = el.dataset.group
    results.seed = results.group === 'heads' ? 29 : 79
    return drawResults('[data-action="resultGroup"][aria-pressed="true"]')
  },
  resultSeed: el => {
    results.seed = Number(el.dataset.seed)
    return drawResults('[data-action="resultSeed"][aria-pressed="true"]')
  },
  runSeed: el => replaceCurrent(() => {
    selectedStudyHead = Number(el.dataset.head)
    const config = recipe('copy')
    config.spec.seed = Number(el.dataset.seed)
    config.title += ' · seed ' + config.spec.seed
    return train('new', { config, train: true, backend:'cpu' })
  }),
  share: () => show('Share this step', shareForm(data.lesson, parentStep(), lens, intervention, prompt === fixed())),
  copyLink: async () => {
    const input = $('#share-link')
    input.select()
    try {
      await navigator.clipboard.writeText(input.value)
      dialog.close()
      notice('Public link copied.')
    } catch { error('Copy the selected link with your keyboard.') }
  },
  neutral: () => { $('#temperature').value = '1'; temperatureCheck() },
  dismiss: quiet, close: () => dialog.close(),
  lessons: () => show('Open a recording', ['copy','flags','conflict','sky'].map(key =>
    button('lesson',esc(recipe(key).title),'play','secondary wide','data-key="' + key + '"')).join('')),
  recorded: () => lesson('copy'),
  reproduce: () => train('reproduce', { lesson: movie?.key || data.lesson, guess: movie ? movie.guess : data.guess }),
  guessA: () => reveal('A'), guessB: () => reveal('B'), reveal: () => reveal(null),
  pause: () => { client.pause(); notice('Pausing after this matched step…') },
  stop: () => {
    client.pause()
    show('Stop and discard this run?',
      '<p>Training will pause at the next complete step. You can keep the run and save it, or stop the worker and lose unsaved progress.</p>'+
      '<div class="actions">'+button('close','Keep run',null,'primary')+button('confirmStop','Discard run','close','secondary')+'</div>')
  },
  confirmStop: () => { if(busy) { client.close(); failed() } },
  step: () => train('step'), train: () => train('train'),
  prev: () => { stopPlayback(); go(pos - 1) }, next: () => { stopPlayback(); go(pos + 1) },
  play: togglePlayback,
  last: () => { stopPlayback(); intervention = null; go(data.timeline.end) },
  first: () => { stopPlayback(); lens.example = null; lens.position = null; lens.cell = null; tab = 'tokens'; intervention = null; prompt = fixed(); go(p().first) },
  main: () => { metric = 'main'; refreshTop() }, other: () => { metric = 'other'; refreshTop() },
  loss: () => { metric = 'loss'; refreshTop() }, confidence: () => { metric = 'confidence'; refreshTop() },
  fork: () => show('Fork a checkpoint', forkForm(data, pos, prompt, lens.side)),
  undo: () => {
    intervention = null
    if(fieldShown==='heads') { fieldShown='prompt'; lens.position=null }
    read()
  },
  prompt: () => show('Edit the probe', '<form id="prompt-form">' + field('prompt', 'Predict after', prompt,
    'required maxlength="512" spellcheck="false" autocomplete="off"') +
    '<p>Only this inspection changes. The recorded comparison keeps its original prompt.</p><button class="primary">Inspect</button></form>'),
  resetPrompt: () => focusPrompt(fixed()),
  settings: () => show('Run details', settings(data)),
  measurements: async el => {
    const target=$('#measurement-result'), run=client, key=data.lesson
    if (!data.match || !['copy','sky','flags','conflict'].includes(key)) return
    el.disabled=true
    target.textContent='Checking the public recording…'
    try {
      const response=await asset('./runs/'+key+'.json',{signal:AbortSignal.timeout(30000)})
      if (!response.ok) throw Error('The recording is unavailable.')
      const text=await response.text()
      if(run!==client || !target.isConnected || !dialog.open) return
      const result=await run.send('measurements',{text})
      target.innerHTML=measurementTable(result)
    } catch(err) {
      target.textContent='Comparison incomplete. '+err.message+' Your run is unchanged.'
    } finally { el.disabled=false }
  },
  device: async el => {
    const target = $('#parity')
    target.textContent = 'Checking GPU updates and restoring a four-layer comparison…'
    el.disabled = true
    try {
      const { passed, samples, archive } = await client.send('device')
      const number = x => x.toExponential(3)
      target.innerHTML = '<p>' + (passed ? 'WebGPU parity passed.' : 'WebGPU check incomplete or outside tolerance.') +
        ' Maximum absolute errors over four matched steps per shape, including one ignored target.</p>' +
        '<table><thead><tr><th>Layers</th><th>Loss</th><th>Gradient</th><th>Weight</th><th>Probability</th></tr></thead><tbody>' +
        samples.map(s => '<tr><td>' + s.spec.layers + '</td>' +
          [s.lossError, s.gradientError, s.weightError, s.probabilityError].map(v => '<td>' + number(v) + '</td>').join('') +
        '</tr>').join('') + '</tbody></table>' +
        (archive.matched ? `<p>Four-layer GPU test · ${num(archive.params)} parameters · ${archive.updates} updates. Both branches, optimizer states and full archive matched after recovery.</p>` :
          '<p>Archive check failed. '+esc(archive.error)+'</p>')
    } catch (err) { target.textContent = 'Device test incomplete. ' + err.message + ' CPU remains available.' }
    finally { el.disabled = false }
  },
  cancelCheck: () => loading ? cancelImport() : client.pause(),
  cancelSwitch: () => client.pause(),
  verify: async el => {
    el.disabled = true
    const target = $('#verification')
    target.textContent = 'Replaying from random weights…'
    target.insertAdjacentHTML('afterend', button('cancelCheck', 'Cancel replay', 'close', 'secondary'))
    try {
      const result = await client.send('verify')
      target.textContent = result.mismatch ? 'CPU replay first differs at step ' + result.mismatch.step +
        '. Stored checkpoints remain available.' : 'Matched ' + result.checked + ' states from the seed.'
    } catch (err) { target.textContent = err.message }
    finally { el.disabled = false; dialog.querySelector('[data-action="cancelCheck"]')?.remove() }
  },
  compare: async () => {
    const result = $('#generated')
    result.textContent = 'Comparing…'
    const r = await client.send('compare', { at: pos, prompt })
    const str = id => token(data.vocab[id])
    const shared = r.common.map(str).join('')
    result.innerHTML = '<p>Shared continuation · <code>' + (shared || 'empty') + '</code></p><p>' +
      (r.a == null ? 'The first 64 generated characters agree.' : 'First difference at generated character ' +
        (r.common.length + 1) + ' · A predicts ' + str(r.a) + ' (' + pct(r.p) + '), B predicts ' + str(r.b) + ' (' + pct(r.q) + ').') + '</p>'
  },
  save: () => {
    if (!data) return error('Open a run first.')
    if (data.config.privateText || prompt !== fixed() || intervention?.donor || data.config.tests) show('Save on this device?', '<p>This stores a full, unencrypted copy of your text, prompts, temporary edits and checkpoints in browser storage.</p>' +
      button('saveConfirmed', 'Save local copy', 'save', 'primary'))
    else return saveCopy()
  },
  saveConfirmed: saveCopy,
  export: () => data ? show('Export experiment', exportForm(data, pos)) : error('Open an experiment first.'),
  download: async () => { download('first-weights.fw.json', await exported('full')); dialog.close() },
  metrics: async () => { download('first-weights.csv', await exported('metrics'), 'text/csv'); dialog.close() },
  open: el => replaceCurrent(() => load(async () => {
    const row = await stored('open', el.dataset.id)
    requireThat(row, 'This save no longer exists.')
    return row.content
  })),
  remove: el => show('Delete this local copy?', '<p>This removes only the selected browser save.</p>' +
    button('delete', 'Delete local copy', 'trash', 'secondary', 'data-id="' + esc(el.dataset.id) + '"')),
  delete: async el => { await stored('delete', el.dataset.id); dialog.close(); await navigate('files') },
  pauseStudy: () => studyClient?.pause(),
  stopStudy: () => studyClient?.close(),
  continueStudy: () => search(study.options, true),
  downloadStudy: async () => download('first-weights-trials.json', await journal(data.config, study)),
  keepStudy: () => {
    if (!study.kept) {
      study.extra = [...study.extra, ...study.local.map(observation)].slice(-128)
      study.kept = true
    }
    return navigate('study')
  },
  forgetHistory: () => { study.extra = []; study.kept = false; return navigate('study') },
  testRate: () => replaceCurrent(() => train('new', { backend: study.options.backend, train: true, config: {
    ...data.config, treatment: undefined, title: 'Recommendation vs 0.01', warmup: 0, updates: study.options.steps,
    rateA: 0.01, rateB: recommend(study.local)
  } }))
}

function reveal(guess) {
  if (movie) {
    stopPlayback()
    jumpOnLoad = null
    Object.assign(movie, { guess, hidden: false, index: 0 })
    fieldShown='prompt'
    lens.side = 'B'
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches)
      return finishMovie(pace.stop && movie.score.first ? movie.config.warmup+movie.score.first : movie.frames.at(-1).step)
    toggleMovie()
    focusFirst('.quick-time [data-action=quickPlay]','[data-action=filmPlay]')
    return
  }
  data.guess = guess
  hidden = false
  pos = p().first ?? data.timeline.end
  display()
  window.scrollTo(0, 0)
}

dialog.addEventListener('cancel', event => {
  if (loading) { event.preventDefault(); cancelImport() }
})
document.addEventListener('keydown', event => {
  if(event.defaultPrevented||toolbarMove(event))return
  if(movie&&!movie.waiting&&['quick-scrub','film-scrub'].includes(event.target.id)&&
    !event.altKey&&!event.ctrlKey&&!event.metaKey&&['ArrowLeft','ArrowRight','ArrowDown','ArrowUp'].includes(event.key)){
    event.preventDefault()
    quickStep(['ArrowLeft','ArrowDown'].includes(event.key)?-1:1)
    return
  }
  if (event.altKey || event.metaKey || event.ctrlKey || !['ArrowLeft','ArrowRight',' '].includes(event.key) ||
      event.target.closest('input,button,textarea,select,dialog,summary,a,[contenteditable]') || dialog.open || page !== 'lab' || busy || selecting) return
  if(event.key===' '){
    if(event.repeat || event.shiftKey || movie?.waiting)return
    if(movie || (data && !hidden && !loading && data.timeline.A.length>1)) {
      event.preventDefault()
      if(movie?.hidden)reveal()
      else movie?toggleMovie():togglePlayback()
    }
    return
  }
  const dir = event.key === 'ArrowRight' ? 1 : -1
  if (movie && !movie.waiting) {
    event.preventDefault()
    quickStep(dir)
  } else if (!hidden && data && !loading) {
    event.preventDefault()
    stopPlayback()
    go(pos + dir * (event.shiftKey ? data.readings?.interval || 8 : 1))
  }
})

function onMap(el,event) {
  const r=el.getBoundingClientRect()
  return [(event.clientX-r.left)/r.width,(event.clientY-r.top)/r.height]
}
document.addEventListener('pointermove', e => {
  const cell=e.target.closest('.sample-field')
  if (cell && !busy && e.pointerType==='mouse') previewSample(cell,data,...onMap(cell,e))
})
document.addEventListener('pointerout',e=>{
  const cell=e.target.closest('.sample-field')
  if (cell && !busy && !cell.contains(e.relatedTarget)) updateMap()
})
document.addEventListener('keydown',e=>{
  const strip=e.target.closest('.head-strip')
  if(strip && !busy && ['ArrowLeft','ArrowRight','ArrowDown','ArrowUp'].includes(e.key)){
    e.preventDefault()
    const col=measuredIndex(data.effects.samples,parentStep())
    return openHeadPoint(Number(strip.dataset.id)+Number(e.key==='ArrowDown')-Number(e.key==='ArrowUp'),
      col+Number(e.key==='ArrowRight')-Number(e.key==='ArrowLeft'),true)
  }
  const cell=e.target.closest('.sample-field')
  if (!cell || busy || !['ArrowLeft','ArrowRight','ArrowDown','ArrowUp'].includes(e.key)) return
  e.preventDefault()
  const side=cell.dataset.side
  const current=selection(data.readings,side,lens.example??0,parentStep())
  openSample(side,current.index+Number(e.key==='ArrowDown')-Number(e.key==='ArrowUp'),
    current.column+Number(e.key==='ArrowRight')-Number(e.key==='ArrowLeft'),true)
})

document.addEventListener('click', event => {
  if (selecting && !event.target.closest('[data-action="cancelSwitch"]')) { event.preventDefault(); return }
  const cell=event.target.closest('.sample-field')
  if (cell && !busy) {
    const side=cell.dataset.side
    const mark=event.detail ? coordinates(data.readings,side,...onMap(cell,event)) :
      selection(data.readings,side,lens.example??0,parentStep())
    return openSample(side,mark.index,mark.column)
  }
  const strip = event.target.closest('.head-strip')
  if(strip && !busy && data?.effects){
    const cell=event.target.closest('.head-sample')
    const column=cell ? Number(cell.dataset.col) : measuredIndex(data.effects.samples,parentStep())
    return openHeadPoint(Number(strip.dataset.id),column,!event.detail)
  }
  if(event.target.closest('.head-grid')) return
  const lane=event.target.closest('.winner-lanes:not(.progressive) .winner-strip')
  if(lane && !movie && !busy) {
    const box=lane.getBoundingClientRect()
    const step=Math.min(Number(lane.dataset.extent), Math.max(0,Math.floor((Number(lane.dataset.extent)+1)*(event.clientX-box.left)/box.width)))
    actions.historyStep({dataset:{side:lane.dataset.side,step}})
    return
  }
  const chart = event.target.closest('.spark')
  if (chart && !busy && !movie?.waiting) {
    const bounds = chart.getBoundingClientRect()
    const max = Number(chart.dataset.extent) || (movie ? (movie.hidden ? movie.config.warmup : movie.frames.at(-1).step) : data.timeline.base + data.timeline.end)
    const step = Math.max(0, Math.round(max * (event.clientX - bounds.left) / bounds.width))
    stopPlayback()
    if (movie) {
      stepFrame(movie, Math.min(step, movie.hidden ? movie.config.warmup : max))
      paintMovie()
    } else go(step - data.timeline.base)
    return
  }
  const el = event.target.closest('[data-action]')
  if (!el || el.disabled) return
  event.preventDefault()
  const key = el.dataset.action
  const run = async () => {
    if (loading && !movie) {
      if (['close', 'cancelCheck'].includes(key)) cancelImport()
      return
    }
    if (['lab', 'new', 'study', 'files', 'guide','lora','studio','build'].includes(key)) return navigate(key)
    if (busy && !['pause','teach','confirmStop','stop','dismiss','close','aboutHeads','perspective','readModel','toHistory','keys','head','side','point','tempo','breakpoint','toggleScore','chartField'].includes(key)) return
    if (el.closest('#inspector[aria-busy], #spotlight[aria-busy], #labScope[aria-busy]')) return
    if (['tokens', 'attention', 'update', 'changes', 'examples', 'tests', 'generate'].includes(key)) {
      stopPlayback()
      tab = key
      if (tab === 'generate') intervention = null
      if (el.closest('#spotlight, .details-panel, .task-line')) returnTo = '.analysis'
      if (intervention?.kind === 'rate' && tab !== 'tokens') intervention = null
      refreshTop()
      read()
    } else if (key === 'modelA' || key === 'modelB') {
      download('model-' + key.at(-1) + '.json', await exported('model', key.at(-1)))
      dialog.close()
    } else if (Object.hasOwn(actions, key)) await actions[key](el)
  }
  run().catch(handle)
})

document.addEventListener('submit', event => {
  event.preventDefault()
  const form = new FormData(event.target)
  const start = event.submitter?.value !== 'prepare'
  const submit = async () => {
    switch (event.target.id) {
      case 'new-form': {
        const opts = startOptions(form)
        return replaceCurrent(() => train('new', { ...opts, train: start }))
      }
      case 'fork-form': {
        const options = { ...pairOptions(form), side: form.get('side'), at: pos, train: start }
        if (form.get('factor') === 'text') {
          const problem = countEdits()
          requireThat(!problem,problem)
          options.rateB = options.rateA
          options.treatment = { kind:'corpus', A:data.config.texts.train, B:form.get('alternate') }
        }
        return train('fork', options)
      }
      case 'prompt-form': dialog.close(); return focusPrompt(form.get('prompt'))
      case 'coordinate-form': {
        const { start, cols } = event.target.dataset
        return observe({ index: Number(start) + attrNum(form, 'weightRow') * Number(cols) + attrNum(form, 'weightCol') })
      }
      case 'weight-form':
        return applyEdit({ kind: 'weight', side: lens.side, index: items[lens.side].weight.index, value: attrNum(form, 'weightValue') })
      case 'patch-form': {
        const patch = { kind: 'activation', stage: form.get('stage'), position: attrNum(form, 'patchPosition'),
          side: lens.side, layer: attrNum(form, 'patchLayer'), head: attrNum(form, 'patchHead'),
          channel: form.get('patchChannel') === '' ? null : attrNum(form, 'patchChannel') }
        if (form.get('patchMode') === 'donor') {
          patch.donor = form.get('donor')
          requireThat([...patch.donor].length === items[lens.side].before.ids.length,
            'Enter one donor character for each visible input.')
        } else patch.value = attrNum(form, 'patchValue')
        return applyEdit(patch)
      }
      case 'example-form': {
        const side = lens.side, w = items[side].weight
        const index = Number(event.target.dataset.index)
        const sequence = form.get('sequence')
        const source = w.examples[index].ids.map(i => data.vocab[i]).join('')
        requireThat(sequence !== source, 'Change at least one character in the replacement.')
        requireThat([...sequence].length === data.config.spec.context + 1 && [...sequence].every(c => data.vocab.includes(c)),
          'Use the same number of characters and the original alphabet.')
        return train('fork', { side, at: pos - 1, rateA: w.peak, rateB: w.peak, prompt, updates: attrNum(form, 'updates'),
          train: true, backend: 'cpu', treatment: { kind: 'example', index, sequence } })
      }
      case 'sample-form': return sample(form)
      case 'study-form': return search({ method: form.get('method'), backend: form.get('backend'),
        rounds: attrNum(form, 'rounds'), steps: attrNum(form, 'steps') })
    }
  }
  submit().catch(handle)
})

document.addEventListener('toggle', ({ target }) => {
  if (target.id === 'score-math' && target.isConnected && lens) lens.mathOpen = target.open
}, true)

document.addEventListener('input', ({ target }) => {
  if (target.id === 'alternate') countEdits()
  if (target.name === 'rateA' && $('#factor')?.value === 'text') $('#fork-form').elements.rateB.value = target.value
  if (target.id === 'temperature' || target.id === 'math-token') temperatureCheck()
  if (target.id==='quick-scrub') {
    stopPlayback()
    if (movie) {
      stepFrame(movie,Number(target.value))
      paintMovie()
    } else go(Number(target.value)-data.timeline.base)
    return
  }
  if (target.id === 'film-scrub') {
    stopPlayback()
    stepFrame(movie, Number(target.value))
    paintMovie(true)
  }
  if (target.id === 'scrub') { stopPlayback(); go(Number(target.value) - data.timeline.base, true) }
  if (target.id === 'corpus' && $('#source').value!=='separate') { $('#source').value = 'private'; privateMode(false) }
  if (target.closest('#new-form') && (target.id!=='corpus' || $('#source').value==='separate')) estimate()
})

async function selectPair(next,origin=null) {
  if (selecting) return
  stopPlayback()
  selecting = true
  pageRoot.inert = true
  chrome()
  const stamp = ++revision
  const progress = document.createElement('div')
  progress.className = 'switch-progress'
  progress.innerHTML = '<span role="status">Checking the inherited steps…</span>' + button('cancelSwitch','Cancel switch','close','secondary')
  pageRoot.before(progress)
  try {
    const value = await client.send('select', { pair: next })
    if (stamp === revision && page === 'lab') {
      const anchor=origin?origin.step-value.timeline.base:null
      if(origin)lens.side=origin.side
      resetView(value,origin?'trained':'selected',anchor)
    }
  } finally {
    selecting = false
    pageRoot.inert = false
    progress.remove()
    if (data && $('#pair')) $('#pair').value = String(data.active)
    if(origin) {
      window.scrollTo(0,0)
      afterDraw=true
    } else focusFirst('#pair')
    chrome()
  }
}

document.addEventListener('change', ({ target }) => {
  const changed = async () => {
    if (target.id==='replication-step') {
      results.answers.checkpoint=Number(target.value)
      return drawResults('#replication-step')
    }
    if (target.id === 'comparator' || target.id === 'scoring') {
      results.comparator = $('#comparator').value
      results.full = $('#scoring').value === 'full'
      return drawResults('#' + target.id)
    }
    if (target.id === 'factor' || (target.name === 'side' && $('#factor')?.value === 'text')) updateFactor()
    if (target.id === 'tensor') return observe({ index: Number(target.value) })
    if (target.id === 'focus') return observe({ focus: Number(target.value) }, false)
    if (target.id === 'patch-mode') {
      const other = target.value === 'donor'
      $('#patch-source').hidden = !other
      $('#patch-input').hidden = other
      $('#patch-source input').disabled = !other
      $('#patch-input input').disabled = other
    }
    if (target.id === 'patch-site') {
      $('#patch-head').disabled = target.value !== 'head'
      $('#patch-channel').replaceChildren(...channels(data.config.spec, target.value).map(([v, name]) => new Option(name, v)))
    }
    if (target.id === 'source') privateMode(true)
    if (target.id === 'pair') return selectPair(Number(target.value))
    if (target.id === 'contrast') {
      $('#comparison-evidence').innerHTML = contrast(report, target.value)
      $('#contrast').focus({ preventScroll: true })
    }
    if (target.id === 'effect') {
      if (target.value==='current') return
      lens.originalFlow=false
      if (fieldShown==='heads') fieldShown='prompt'
      const [layer, head] = target.value.split('-').map(Number)
      intervention = target.value === 'off' ? null : ['weight', 'rate'].includes(target.value) ? { kind: target.value } : { kind: 'head', layer, head }
      await read()
    }
    const file = target.files?.[0]
    if (!file) return
    if (target.id === 'search-file' || target.id === 'learn-file') {
      target.value = ''
      return loadSearch(file, target.id === 'learn-file')
    }
    if (target.id === 'import') {
      target.value = ''
      requireThat(file.size <= limits.archive, 'Experiment exceeds 32 MiB.')
      await replaceCurrent(() => load(() => file.text()))
    }
    if (target.id === 'text-file') {
      requireThat(file.size <= limits.bytes, 'Use text up to 256 KiB.')
      $('#corpus').value = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer())
      privateMode(false)
    }
  }
  changed().catch(handle)
})

chrome()
const start = route(location.hash)
results.answersFirst=location.hash==='#answers'
const opening = isBuild(location.hash)?navigate('build'):studioRoute(location.hash)?navigate('studio'):dateRoute(location.hash)?navigate('selection'):results.answersFirst ? navigate('findings') : ['#lora','#scale','#badges'].includes(location.hash) ? navigate('lora') : openRecording(start.key, start)
opening.catch(err => {
  failed()
  error(err.message + ' Serve the docs directory on localhost or HTTPS.')
})
