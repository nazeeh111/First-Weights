import { contrast } from './evidence.js'
import { estimateBytes } from './resources.js'
import { Client } from './client.js'
import { example } from './example.js'
import { limits, splitText, requireThat, corpus, shape } from '../engine/data.js'
import { stored, download } from './storage.js'
import { $, esc, button, iconButton, icon, select, field, number, kb, num, pct, fmt, token } from './ui.js'
import { navigation, header, viewer, inspector, livePanel } from './view.js'
import { curve } from './chart.js'
import { files, newRun, guide, studyView, settings, exportForm, forkForm } from './screens.js'
import { recommend } from '../study/controller.js'
import { journal, observation, restoreJournal, journalLimit } from '../study/journal.js'

const pageRoot = $('#screen'), dialog = $('#dialog')
let data, client, page = 'lab', pos = 0, hidden = true, playing = false, busy = false, dirty = false
let prompt = '', tab = 'tokens', metric = 'loss', intervention = null, items, loading = false
let chartAt, playback, noticeTimer, readId = 0, reading = false, queued = null, recording, history, report
let studyClient, importing, revision = 0, saving = false
const study = { local: [], extra: [], prior: [], busy: false, kept: false, options: null, imported: false }
const p = () => data.pairs[data.active]
const fixed = () => p()?.prompt ?? data.config.prompt
const attrNum = (form, key) => Number(form.get(key))
const parentStep = () => data.timeline.base + pos
const clamp = n => Math.max(-data.timeline.base, Math.min(data.timeline.end, n))
const quiet = () => { $('#alert').hidden = true }

function notice(text) {
  clearTimeout(noticeTimer)
  $('#notice').textContent = text
  $('#notice').hidden = false
  noticeTimer = setTimeout(() => { $('#notice').hidden = true }, 5000)
}

function error(text) {
  const box = dialog.open ? $('#dialog-error') : $('#alert')
  box.hidden = false
  box.textContent = text
  if (!dialog.open) box.insertAdjacentHTML('beforeend', iconButton('dismiss', 'Dismiss', 'close'))
}
const handle = err => error(err?.message || 'This action failed. Reload the recorded run to retry.')
function show(title, html) {
  stopPlayback()
  dialog.innerHTML = `<div class="spread"><h2 id="dialog-title">${title}</h2>${iconButton('close', 'Close', 'close')}</div>
    <div id="dialog-error" role="alert" hidden></div>${html}`
  if (!dialog.open) dialog.showModal()
}

function progress(event) {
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
  $('#rail').innerHTML = navigation(page)
  $('#bar').innerHTML = header(page, data, busy, hidden)
  if (busy || study.busy || loading) {
    document.querySelectorAll('#rail button, #rail .mark, #bar [data-action]:not([data-action="stop"])')
      .forEach(el => { if (el.tagName === 'BUTTON') el.disabled = true })
  }
}

function resetView(value, mode, from = null) {
  stopPlayback()
  data = value
  busy = false
  loading = false
  hidden = mode === 'recorded'
  if (mode !== 'inspect') {
    intervention = null
    tab = 'tokens'
    prompt = fixed()
    metric = 'loss'
  }
  pos = clamp(from ?? (hidden ? 0 : data.timeline.verdict?.first && data.done ? data.timeline.verdict.first : data.timeline.end))
  page = 'lab'
  display()
}

// Verify in a separate worker and switch only on success. Cancellation,
// fetch failures and stale imports cannot overwrite a working experiment.
async function load(read, recorded = false) {
  if (busy || loading || study.busy) return
  loading = true
  stopPlayback()
  const ticket = importing = { cancel: new AbortController() }
  if (!recorded) show('Checking experiment', '<p id="verification" role="status">Checking text, checkpoints and recorded metrics…</p>' +
    button('cancelCheck', 'Cancel import', 'close', 'secondary'))
  chrome()
  const timeout = setTimeout(() => ticket.cancel.abort(), 20000)
  try {
    const text = await read(ticket.cancel.signal)
    clearTimeout(timeout)
    if (ticket !== importing) return
    const next = ticket.worker = new Client('./worker.js', event => {
      if (client === next || event.type === 'verified') progress(event)
    })
    const value = await next.send('load', { text, recorded })
    if (ticket !== importing) return
    readId++
    queued = null
    client?.close()
    client = next
    revision++
    resetStudy()
    resetView(value, recorded ? 'recorded' : 'restored')
    dirty = false
    if (!recorded) notice('Recovered and checked · ' + value.digest.slice(0, 12))
  } catch (err) {
    if (ticket === importing) throw err
  } finally {
    clearTimeout(timeout)
    if (ticket.worker !== client) ticket.worker?.close()
    if (importing === ticket) {
      importing = null
      loading = false
      dialog.close()
      chrome()
    }
  }
}

function cancelImport() {
  const ticket = importing
  if (!ticket) return
  importing = null
  loading = false
  ticket.cancel.abort()
  ticket.worker?.close()
  dialog.close()
  chrome()
  notice('Import cancelled. The current experiment is unchanged.')
}

async function openRecording() {
  return load(async signal => {
    if (!recording) {
      const response = await fetch('./runs/sky.json', { signal })
      if (!response.ok) throw Error('The recording could not be loaded. Check the static server.')
      recording = await response.text()
    }
    return recording
  }, true)
}

async function train(type, options = {}) {
  if (busy || loading) return
  stopPlayback()
  dialog.close()
  if (!client || client.closed) client = new Client('./worker.js', progress)
  if (type === 'new' || type === 'reproduce') resetStudy()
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
  pageRoot.innerHTML = '<h1>Preparing training</h1><p role="status">Checking the model and backend…</p>' +
    button('pause', 'Pause', 'pause', 'secondary')
  try {
    const value = await client.send(type, options)
    if (client !== was || client.closed) return
    dirty = true
    resetView(value, 'trained', type === 'step' ? value.timeline.end : null)
    if (value.match !== undefined) {
      const line = value.match ? 'CPU reproduction matches every recorded state.' : 'Reproduction differs from the recording. Check replay on the original runtime.'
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

function refreshTop() {
  if (!$('#top') || hidden) return
  $('#top').innerHTML = livePanel(data, busy, pos, metric, playing)
  chrome()
  preparePlot()
}

function display() {
  chrome()
  if (page !== 'lab' || !data) return
  pageRoot.innerHTML = viewer(data, hidden, pos, metric, playing, busy)
  preparePlot()
  if (!busy) read()
}

function paint() {
  if (items && $('#inspector')) {
    $('#inspector').innerHTML = inspector(data, items, { hidden, pos, tab, prompt, intervention })
    $('#inspector').removeAttribute('aria-busy')
  }
}

// Latest-only queue. Dragging through hundreds of steps cannot flood the worker.
async function read() {
  queued = { id: ++readId, options: { at: pos, prompt, intervention } }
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
          paint()
        }
      } catch (err) {
        if (req.id === readId) handle(err)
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
    const legend = $('#legend')
    if (legend) {
      const spare = document.createElement('div')
      spare.innerHTML = livePanel(data, busy, pos, metric, playing)
      legend.innerHTML = spare.querySelector('#legend').innerHTML
    }
    const prev = $('[data-action="prev"]'), next = $('[data-action="next"]')
    if (prev) prev.disabled = parentStep() === 0
    if (next) next.disabled = pos === data.timeline.end
    draw()
  } else refreshTop()
  read()
}
function stopPlayback() {
  clearInterval(playback)
  playing = false
}
function togglePlayback() {
  if (playing) { stopPlayback(); refreshTop(); return }
  if (pos === data.timeline.end) pos = -data.timeline.base
  playing = true
  refreshTop()
  read()
  playback = setInterval(() => {
    if (reading) return
    if (pos >= data.timeline.end) { stopPlayback(); refreshTop() }
    else go(pos + 1)
  }, 230)
}

async function navigate(next) {
  if (busy || loading || study.busy) return
  if (next === 'lab' && !data) return openRecording()
  if (!data && next === 'study') return error('Open an experiment to use it for research.')
  stopPlayback()
  readId++
  resize.disconnect()
  page = next
  quiet()
  chrome()
  if (page === 'lab') display()
  if (page === 'new') { pageRoot.innerHTML = newRun(); estimate() }
  if (page === 'guide') pageRoot.innerHTML = guide()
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
        const response = await fetch('./runs/summary.json')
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
  window.scrollTo(0, 0)
}

function estimate() {
  const form = new FormData($('#new-form'))
  const n = k => attrNum(form, k)
  const length = [...form.get('corpus')].length
  const vocab = new Set(form.get('corpus')).size + 1
  const gpu = form.get('backend') === 'webgpu'
  const params = 2 * vocab * n('width') + n('context') * n('width') + 8 * n('layers') * n('width') ** 2
  const steps = n('warmup') + 2 * n('updates')
  const bytes = estimateBytes(params, n('warmup'), n('updates'), gpu)
  $('#estimate').textContent = num(length) + ' characters · ' + num(steps) + ' total updates · up to ' + kb(bytes) +
    ' including checkpoints' + (bytes >= limits.archive ? '. May hit the 32 MiB limit. Reduce steps or width to avoid stopping early.' : '.')
}
function privateMode(clear) {
  const custom = $('#source').value === 'private'
  $('#private').hidden = !custom
  if (clear) $('#corpus').value = custom ? '' : example().texts.train + example().texts.validation
  $('#counts').textContent = custom
    ? 'The final 15% or one context plus a target is held out. Maximum 256 KiB and 255 unique training characters.'
    : 'Built-in text has a fixed held-out split. Editing this text starts a private run.'
  estimate()
}

function pairOptions(form) {
  const n = k => attrNum(form, k)
  return { backend: form.get('backend'), guess: form.get('guess') || null, prompt: form.get('prompt'),
    rateA: n('rateA'), rateB: n('rateB'), updates: n('updates') }
}
function startOptions(form) {
  const spec = Object.fromEntries(['seed', 'context', 'width', 'heads', 'layers', 'batch'].map(k => [k, attrNum(form, k)]))
  const privateText = form.get('source') === 'private'
  const texts = privateText ? splitText(form.get('corpus'), spec.context) : example().texts
  shape(spec)
  corpus(texts, spec.context)
  const { backend, guess, ...pair } = pairOptions(form)
  return { backend, guess, config: { ...pair, spec, texts, privateText, title: form.get('title'),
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
  return client.send('export', { kind, side, at: pos, guess: data.guess })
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
    const response = await fetch('./runs/history.json', { signal: AbortSignal.timeout(20000) })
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

const actions = {
  dismiss: quiet, close: () => dialog.close(),
  recorded: () => replaceCurrent(openRecording),
  reproduce: () => train('reproduce', { guess: data.guess }),
  guessA: () => reveal('A'), guessB: () => reveal('B'), reveal: () => reveal(null),
  pause: () => { client.pause(); notice('Pausing after this matched step…') },
  stop: () => { client.close(); failed() },
  step: () => train('step'), train: () => train('train'),
  prev: () => { stopPlayback(); go(pos - 1) }, next: () => { stopPlayback(); go(pos + 1) },
  play: togglePlayback,
  last: () => { stopPlayback(); intervention = null; go(data.timeline.end) },
  first: () => { stopPlayback(); tab = 'tokens'; intervention = null; prompt = fixed(); go(p().first) },
  loss: () => { metric = 'loss'; refreshTop() }, confidence: () => { metric = 'confidence'; refreshTop() },
  fork: () => show('Fork a checkpoint', forkForm(data, pos, prompt)),
  undo: () => { intervention = null; read() },
  prompt: () => show('Edit the probe', '<form id="prompt-form">' + field('prompt', 'Predict after', prompt,
    'required maxlength="512" spellcheck="false" autocomplete="off"') +
    '<p>Only this inspection changes. The recorded comparison keeps its original prompt.</p><button class="primary">Inspect</button></form>'),
  resetPrompt: () => { prompt = fixed(); read() },
  settings: () => show('Run details', settings(data)),
  device: async el => {
    const target = $('#parity')
    target.textContent = 'Comparing three CPU and GPU updates on each of two public models…'
    el.disabled = true
    try {
      const { passed, samples } = await client.send('device')
      const number = x => x.toExponential(3)
      target.innerHTML = '<p>' + (passed ? 'WebGPU parity passed.' : 'WebGPU differs beyond tolerance.') +
        ' Maximum absolute errors over three matched steps per shape.</p>' +
        '<table><thead><tr><th>Layers</th><th>Loss</th><th>Gradient</th><th>Weight</th><th>Probability</th></tr></thead><tbody>' +
        samples.map(s => '<tr><td>' + s.spec.layers + '</td>' +
          [s.lossError, s.gradientError, s.weightError, s.probabilityError].map(v => '<td>' + number(v) + '</td>').join('') +
        '</tr>').join('') + '</tbody></table>'
    } catch (err) { target.textContent = 'Device test incomplete. ' + err.message + ' CPU remains available.' }
    finally { el.disabled = false }
  },
  cancelCheck: () => loading ? cancelImport() : client.pause(),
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
    if (data.config.privateText) show('Save on this device?', '<p>This stores a full, unencrypted copy of your text, prompts and checkpoints in browser storage.</p>' +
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
    ...data.config, title: 'Recommendation vs 0.01', warmup: 0, updates: study.options.steps,
    rateA: 0.01, rateB: recommend(study.local)
  } }))
}

function reveal(guess) {
  data.guess = guess
  hidden = false
  pos = p().first ?? data.timeline.end
  display()
  window.scrollTo(0, 0)
}

dialog.addEventListener('cancel', event => {
  if (loading) { event.preventDefault(); cancelImport() }
})
document.addEventListener('click', event => {
  const el = event.target.closest('[data-action]')
  if (!el || el.disabled) return
  event.preventDefault()
  const key = el.dataset.action
  const run = async () => {
    if (loading) {
      if (['close', 'cancelCheck'].includes(key)) cancelImport()
      return
    }
    if (['lab', 'new', 'study', 'files', 'guide'].includes(key)) return navigate(key)
    if (['tokens', 'attention', 'update', 'generate'].includes(key)) {
      stopPlayback()
      tab = key
      intervention = null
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
      case 'fork-form': return train('fork', { ...pairOptions(form), side: form.get('side'), at: pos, train: start })
      case 'prompt-form': prompt = form.get('prompt'); dialog.close(); return read()
      case 'sample-form': return sample(form)
      case 'study-form': return search({ method: form.get('method'), backend: form.get('backend'),
        rounds: attrNum(form, 'rounds'), steps: attrNum(form, 'steps') })
    }
  }
  submit().catch(handle)
})

document.addEventListener('input', ({ target }) => {
  if (target.id === 'scrub') { stopPlayback(); go(Number(target.value) - data.timeline.base, true) }
  if (target.id === 'corpus') { $('#source').value = 'private'; privateMode(false) }
  if (target.closest('#new-form')) estimate()
})

document.addEventListener('change', ({ target }) => {
  const changed = async () => {
    if (target.id === 'source') privateMode(true)
    if (target.id === 'pair') {
      target.disabled = true
      const stamp = ++revision
      try {
        const value = await client.send('select', { pair: Number(target.value) })
        if (stamp === revision) resetView(value, 'selected')
      } finally { target.disabled = false }
    }
    if (target.id === 'contrast') {
      $('#comparison-evidence').innerHTML = contrast(report, target.value)
      $('#contrast').focus({ preventScroll: true })
    }
    if (target.id === 'effect') {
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
openRecording().catch(err => {
  failed()
  error(err.message + ' Serve the docs directory on localhost or HTTPS.')
})
