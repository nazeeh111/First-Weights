// Browser-native integration tests on a disposable origin. Interact through
// the same controls a reader uses. There is no test mode in the shipped app.
import { Engine } from './engine/model.js'
import { webgpu } from './engine/gpu.js'
import { sampleBatch } from './engine/data.js'
import { example } from './lab/example.js'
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
  throw Error('Timed out at ' + label + '. ' + (find('#alert')?.textContent || '') + ' ' + (find('h1')?.textContent || ''))
}
const click = key => {
  const el = control(key)
  if (!el || el.disabled) throw Error('Unavailable button ' + key)
  el.click()
}
const ready = () => !!find('#inspector:not([aria-busy]) .branch')
function set(selector, value) {
  const field = find(selector)
  if (!field) throw Error('Missing ' + selector)
  field.value = value
  field.dispatchEvent(new Event('input', { bubbles: true }))
  field.dispatchEvent(new Event('change', { bubbles: true }))
}
const choose = (k, v) => set('[name="' + k + '"]', String(v))

async function testGpu() {
  if (!navigator.gpu || !(await navigator.gpu.requestAdapter())) {
    report.webgpu = { status: 'unavailable' }
    return
  }
  const config = example()
  const cases = []
  for (const spec of [config.spec, { ...config.spec, layers: 2, batch: 3, context: 9, width: 12, heads: 3 }]) {
    const engine = new Engine(spec, config.texts)
    const gpu = await webgpu(engine)
    try {
      let s = engine.start(), gradientError = 0, lossError = 0, weightError = 0
      for (let i = 0; i < 3; i++) {
        const { x, y } = sampleBatch(spec, engine.data.training, s.rng)
        const cpu = engine.cpu(s.w, x, y, true), other = await gpu.gradient(s.w, x, y)
        lossError = Math.max(lossError, Math.abs(cpu.loss - other.loss))
        for (let k = 0; k < s.w.length; k++) gradientError = Math.max(gradientError, Math.abs(cpu.gradient[k] - other.gradient[k]))
        const a = await engine.step(s, 0.01), b = await engine.step(s, 0.01, gpu)
        for (let k = 0; k < s.w.length; k++) weightError = Math.max(weightError, Math.abs(a.state.w[k] - b.state.w[k]))
        s = a.state
      }
      cases.push({ spec, lossError, gradientError, weightError })
      check(lossError < 0.0001 && gradientError < 0.0002 && weightError < 0.002, 'GPU/CPU parity · ' + spec.layers + ' layer(s)')
    } finally { gpu.close() }
  }
  report.webgpu = { status: 'passed', cases }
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
  check(find('#notice').textContent.includes('matches every recorded state'), 'all live CPU states match the recording')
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
  frame.src = '/index.html'
  await until(() => control('guessA') && find('.before .matrix'), 'true reload')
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
  await until(() => ready() && find('#step').textContent === '76', 'return to untouched parent')
  click('new')
  set('#source', 'private')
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
  click('study')
  await until(() => find('#study-form'), 'local controller')
  choose('rounds', 2)
  choose('steps', 3)
  find('#study-form button.primary').click()
  await until(() => control('testRate') && !control('testRate').disabled, 'autonomous trials')
  check(doc().querySelectorAll('.forms tbody tr').length === 2, 'two completed controller trials')
  click('testRate')
  await until(() => ready() && find('#bar').textContent.includes('Recommendation'), 'recheck controller rate')
  check(!!control('fork'), 'research result opens in the shared viewer')
  const raw = await (await fetch('./runs/sky.json')).text()
  const { exp } = await recover(raw)
  const cloned = await recover(await save(exp))
  check(lastState(exp.pair.A).w.every((v, i) => v === lastState(cloned.exp.pair.A).w[i]), 'portable file round trip')
  await testGpu()
}

try {
  await run()
  report.status = 'passed'
} catch (error) {
  report.status = 'failed'
  report.error = error.message
  report.stack = error.stack?.split('\n').slice(0, 4)
}
await result(report)
