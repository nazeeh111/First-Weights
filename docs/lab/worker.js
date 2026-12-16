import { Experiment, comparison, fingerprint, sides } from '../engine/experiment.js'
import { save, recover, replay, metricsCSV } from '../engine/archive.js'
import { preparePrefix, displayTimeline } from './prefix.js'
import { exchangeRate } from '../engine/intervene.js'
import { checkDevice } from '../engine/diagnostics.js'
import { example } from './example.js'
import { integer, requireThat } from '../engine/data.js'

let exp, guess = null, source = 'recorded', requested = 'cpu', paused = false
let elapsed = 0, expected = null
function tickEvery(interval) {
  let step = 0
  return () => ++step % interval === 0 ? tick() : undefined
}
const warn = message => postMessage({ type: 'warning', message })
const tick = () => new Promise(resolve => setTimeout(resolve, 0))
const summary = () => ({
  config: exp.config, vocab: exp.engine.vocab, params: exp.engine.plan.weights.count,
  tensors: exp.engine.plan.weights.tensors, source, backend: exp.runtime.name, requested,
  training: exp.engine.data.training.length, validation: exp.engine.data.valid.length,
  unknown: exp.engine.data.valid.filter(t => !t).length, active: exp.active, guess, elapsed,
  pairs: exp.pairs.map(p => ({ parent: p.parent, prompt: p.prompt, limit: p.limit, rateA: p.rateA,
    rateB: p.rateB, base: p.A.rows[0].step, ...comparison(p) })),
  builtIn: exp.config.texts.train === example().texts.train && exp.config.texts.validation === example().texts.validation,
  done: exp.done, timeline: displayTimeline(exp)
})

function install(next, label, prediction, backend = 'cpu') {
  exp?.runtime.close()
  exp = next
  requested = backend
  source = label
  guess = prediction
  elapsed = 0
}

async function fit(count = Infinity) {
  paused = false
  source = 'live'
  const started = performance.now()
  if (requested === 'webgpu' && !exp.runtime.device) {
    requested = await exp.runtime.use(requested)
  }
  let nextReport = 0
  try {
    while (!paused && !exp.done && count-- > 0) {
      await exp.advance()
      requested = exp.runtime.name
      const now = performance.now()
      if (now >= nextReport || exp.done) {
        postMessage({ type: 'progress', value: { ...summary(), elapsed: elapsed + now - started } })
        nextReport = now + 90
        await tick()
      }
    }
  } finally {
    elapsed += performance.now() - started
  }
  const result = summary()
  if (exp.done && expected && exp.active === 0 && JSON.stringify(exp.config) === expected.config) {
    const rows = exp.timeline()
    result.match = sides.every(s => rows[s].every((r, j) => expected[s][j] === r.hash))
  }
  return result
}

async function inspect({ at, prompt, intervention }) {
  const muted = intervention?.kind === 'head' ? { head: intervention.head, layer: intervention.layer } : null
  const result = await exp.inspect(at, prompt, muted)
  for (const side of sides) {
    const item = result[side]
    const state = await exp.seek(side, at)
    item.hash = fingerprint(state)
    item.embeddings = Array.from(state.w.slice(0, exp.engine.vocab.length * exp.engine.spec.width))
    if (intervention?.kind === 'weight' && item.row.update) {
      const { index, before } = item.row.update.largest
      // 'seek' returns a copy, never a reference to a training state.
      state.w[index] = before
      item.after = exp.engine.probe(state, prompt)
    }
    if (intervention?.kind === 'rate' && item.row.backend === 'cpu' && at > 0) {
      item.after = await exchangeRate(exp, side, at, prompt)
    }
    if (item.row.update) {
      const offset = item.row.update.offsets[0]
      item.sample = Array.from(exp.engine.data.training.slice(offset, offset + exp.config.spec.context + 1))
    }
  }
  return result
}

async function compareGenerated({ at, prompt }) {
  const engine = exp.engine
  const [a, b] = await Promise.all(sides.map(s => exp.seek(s, at)))
  const prefix = Array.from(engine.data.encode(prompt))
  const common = []
  for (let i = 0; i < 64; i++) {
    const p = engine.forward(a, prefix), q = engine.forward(b, prefix)
    if (p.top !== q.top) return { common, a: p.top, b: q.top, p: p.probs[p.top], q: q.probs[q.top] }
    common.push(p.top)
    prefix.push(p.top)
  }
  return { common }
}

async function handle(type, options) {
  if (type === 'load') {
    paused = false
    let checked = 0
    const progress = async () => {
      if (++checked % 8 === 0) {
        postMessage({ type: 'verified', checked })
        await tick()
      }
      if (paused) throw Error('Import cancelled. The previous experiment is unchanged.')
    }
    const result = await recover(options.text, warn, {
      pinned: options.recorded ? '3dd64c1eb4dc6b75e3fbeff3e56d908cb378d82dbd81773ce66119409863e870' : null,
      progress
    })
    await preparePrefix(result.exp, progress)
    if (paused) throw Error('Import cancelled. The previous experiment is unchanged.')
    if (options.recorded) {
      const timeline = result.exp.timeline()
      expected = { config: JSON.stringify(result.exp.config),
        A: timeline.A.map(r => r.hash), B: timeline.B.map(r => r.hash) }
    } else result.exp.config.privateText = true
    install(result.exp, options.recorded ? 'recorded' : 'restored', result.guess)
    return { ...summary(), digest: result.digest }
  }
  if (type === 'new' || type === 'reproduce') {
    const demo = type === 'reproduce'
    install(new Experiment(demo ? example() : options.config, warn), 'live',
      options.guess ?? null, demo ? 'cpu' : options.backend)
    if (demo || options.train) return fit()
    return summary()
  }
  if (!exp) throw Error('Open a recording or start a run first.')
  switch (type) {
    case 'device': return checkDevice()
    case 'status': return summary()
    case 'train': return fit()
    case 'step': return fit(1)
    case 'inspect': return inspect(options)
    case 'compare': return compareGenerated(options)
    case 'fork':
      exp.checkBudget()
      await exp.fork(options.side, options.at, options)
      await preparePrefix(exp, tickEvery(16))
      source = 'live'
      requested = options.backend
      guess = options.guess ?? null
      if (requested !== exp.runtime.name) exp.runtime.close()
      return options.train ? fit() : summary()
    case 'select':
      exp.active = integer(options.pair, 0, exp.pairs.length - 1, 'Fork')
      await preparePrefix(exp, tickEvery(16))
      guess = null
      return summary()
    case 'sample': {
      requireThat(sides.includes(options.side), 'Unknown branch.')
      const state = await exp.seek(options.side, options.at)
      return exp.engine.generate(state, options.prompt, options.count, options.temperature, options.seed)
    }
    case 'export':
      if (options.kind === 'metrics') return metricsCSV(exp)
      if (options.kind === 'model') {
        const state = await exp.seek(options.side, options.at)
        return JSON.stringify({ format: 'first-weights/model-1', version: exp.version, spec: exp.config.spec,
          vocab: exp.engine.vocab, step: state.step, tensors: exp.engine.plan.weights.tensors, weights: Array.from(state.w) })
      }
      return save(exp, options.guess ?? guess)
    case 'verify':
      paused = false
      return replay(exp, async checked => {
        if (checked % 12 < 2) {
          postMessage({ type: 'verified', checked })
          await tick()
        }
        if (paused) throw Error('Replay cancelled.')
      })
    default: throw Error('Unknown command.')
  }
}

// Queue substantive commands. Pause can interrupt a training loop between atomic pairs.
let queue = Promise.resolve()
onmessage = ({ data: { id, type, options = {} } }) => {
  if (type === 'pause') { paused = true; return }
  queue = queue.then(async () => {
    try {
      const value = await handle(type, options)
      postMessage({ id, value })
    } catch (error) {
      postMessage({ id, error: error.message || String(error), recovery: exp ? summary() : null })
    }
  })
}
