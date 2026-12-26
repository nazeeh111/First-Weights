import { recipeConfig } from './recipe.js'
import { decisionScan, keepDecision } from '../engine/decision.js'
import { repeatPath } from './repeat-path.js'
import { routingTest } from '../engine/routing.js'
import { headTask, measureHeads } from './head-effects.js'
import { remember, measurePrediction, trajectory, attachTrajectory } from './trajectory.js'
import { prepareTeaching } from '../engine/teaching.js'
import { comparison, fingerprint, sides } from '../engine/experiment.js'
import { Laboratory } from '../engine/branches.js'
import { attachReadings, measurementHistory } from '../engine/meters.js'
import { observeChallenge, measureChallenge } from './clock.js'
import { dataEdits, displayedScores } from './lineage.js'
import { inspect, currentFrame, previousStates } from './instrument.js'
import { identify, recipe } from './lessons.js'
import { trajectoryDigest, measurementReport } from '../engine/proof.js'
import { proofs, recordings } from '../runs/proofs.js'
import { save, recover, replay, metricsCSV } from '../engine/archive.js'
import { preparePrefix, displayTimeline } from './prefix.js'
import { checkDevice } from '../engine/diagnostics.js'
import { example } from './example.js'
import { integer, requireThat } from '../engine/data.js'

let exp, guess = null, source = 'recorded', requested = 'cpu', paused = false
let headSide = null
let observedTokens = 0, delay = 0, stopOnChange = false
let elapsed = 0, expected = null, lesson = null, match, exact
function tickEvery(interval) {
  let step = 0
  return () => ++step % interval === 0 ? tick() : undefined
}
const warn = message => postMessage({ type: 'warning', message })
const tick = () => new Promise(resolve => setTimeout(resolve, 0))
function timeline() {
  const rows = displayTimeline(exp)
  for (const s of sides) rows[s] = rows[s].map(({ step, valid, top, confidence, backend, total }) =>
    ({ step, valid, top, confidence, backend, total }))
  return rows
}
const summary = (progress = false, previous = null) => ({
  treatment: progress ? undefined : exp.pair?.treatment,
  config: progress ? { ...exp.config, texts: undefined, treatment: undefined } : exp.config,
  canTestHeads: headTask(exp,lesson), effects: progress && headSide ? measureHeads(exp,headSide,'mute') : null,
  match, exact, lesson, edits:dataEdits(exp), trail:trajectory(exp), readings: displayedScores(exp), frame: progress ? currentFrame(exp, previous) : null, vocab: exp.engine.vocab, params: exp.engine.plan.weights.count,
  tensors: exp.engine.plan.weights.tensors, source, backend: exp.runtime.name, requested, observedTokens,
  training: exp.engine.data.training.length, validation: exp.engine.data.valid.length,
  unknown: exp.engine.data.valid.filter(t => !t).length, active: exp.active, guess, elapsed,
  pairs: exp.pairs.map(p => ({ parent: p.parent, treatment: p.treatment?.kind, prompt: p.prompt, limit: p.limit, rateA: p.rateA,
    rateB: p.rateB, base: p.A.rows[0].step, ...comparison(p) })),
  builtIn: exp.config.texts.train === example().texts.train && exp.config.texts.validation === example().texts.validation,
  done: exp.done, timeline: timeline()
})

function install(next, label, prediction, backend = 'cpu') {
  exp?.runtime.close()
  exp = next
  lesson = identify(next.config)
  expected = null
  exact = match = undefined
  requested = backend
  source = label
  guess = prediction
  elapsed = 0
  observedTokens = 0
}

async function fit(count = Infinity) {
  source = 'live'
  const started = performance.now()
  if (!paused && requested === 'webgpu' && !exp.runtime.device) {
    requested = await exp.runtime.use(requested)
  }
  const report = previous => postMessage({ type:'progress', value:{ ...summary(true, previous), elapsed:elapsed+performance.now()-started } })
  // Let the first live frame paint and the Pause control receive input even
  // on a tiny model whose entire run can fit in one display frame.
  if (count === Infinity) { report(); await new Promise(done=>setTimeout(done,160)) }
  let nextReport = 0
  const watch = !exp.pair || comparison(exp.pair).first == null
  try {
    while (!paused && !exp.done && count-- > 0) {
      const stepStart = performance.now()
      const paths = exp.pair ? 2 : 1
      const previous = previousStates(exp)
      await exp.advance()
      observedTokens += paths * exp.engine.spec.batch * exp.engine.spec.context
      measureChallenge(exp)
      measurePrediction(exp)
      requested = exp.runtime.name
      const now = performance.now()
      if (watch && stopOnChange && exp.pair && exp.pair.A.rows.at(-1).top !== exp.pair.B.rows.at(-1).top) break
      if (now >= nextReport || exp.done || delay) {
        report(previous)
        nextReport = now+85
        if (delay && !exp.done && count > 0)
          await new Promise(done => setTimeout(done, Math.max(0,delay-(performance.now()-stepStart))))
        else await tick()
      }
    }
  } finally {
    elapsed += performance.now() - started
  }
  if (exp.done && expected && exp.active === 0 && exp.pairs.length === 1) {
    // Exact release comparison includes the sampler, optimizer, every row and
    // checkpoint. The user's guess is deliberately outside this comparison.
    const live = JSON.parse(await save(exp))
    exact = live.digest === expected
    match = exact || await trajectoryDigest(live.body) === proofs[lesson]
  }
  return summary()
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
  if(type==='recipe')return recipeConfig(options.raw)
  if (type === 'load') {
    let checked = 0
    const progress = async () => {
      if (++checked % 8 === 0) {
        postMessage({ type: 'verified', checked })
        await tick()
      }
      if (paused) throw Error('Import cancelled. The previous experiment is unchanged.')
    }
    // A recording is identified by its pinned digest. Sky has no challenge
    // series or guided movie, so its archive can open without any frames.
    const key = options.recorded
    requireThat(!key || Object.hasOwn(recordings,key), 'Unknown recording.')
    const story = key && key !== 'sky' ? options.story : null
    requireThat(!key || key === 'sky' || (story?.readings && story.trail), 'Recording preview unavailable.')
    const result = await recover(options.text, warn, {
      pinned: key ? recordings[key] : undefined, progress, onState: (run,track,i,state)=>{
        observeChallenge(run,track,i,state)
        remember(run,track,i,state)
      }
    })
    if (story) {
      attachReadings(result.exp,story.readings)
      attachTrajectory(result.exp,story.trail)
    }
    await preparePrefix(result.exp, progress)
    if (paused) throw Error('Import cancelled. The previous experiment is unchanged.')
    if (result.view) {
      if (result.view.tab === 'tests' && !measurementHistory(result.exp)) throw Error('This experiment has no challenge tests.')
      // Re-run the view on the scratch experiment before replacing a user session.
      await inspect(result.exp, { ...result.view, ...result.view.lens })
    }
    if (!options.recorded) result.exp.config.privateText = true
    install(result.exp, options.recorded ? 'recorded' : 'restored', result.guess)
    return { ...summary(), digest: result.digest, view: result.view }
  }
  if (type === 'new' || type === 'reproduce') {
    const demo = type === 'reproduce'
    const next = new Laboratory(demo ? recipe(options.lesson) : options.config, warn)
    measureChallenge(next)
    measurePrediction(next)
    install(next, 'live', options.guess ?? null, demo ? 'cpu' : options.backend)
    if (demo) expected = recordings[options.lesson]
    if (demo || options.train) return fit(options.single ? 1 : Infinity)
    return summary()
  }
  if(type==='repeatPath')return repeatPath(options,stats=>postMessage({type:'measured',...stats}))
  if (!exp) throw Error('Open a recording or start a run first.')
  switch (type) {
    case 'decision':
    case 'keepDecision': {
      // Long comparisons yield to the cancel button even on a wide model.
      let deadline=0
      const progress=async stats=>{
        if(performance.now()>=deadline || stats.updates===stats.total){
          postMessage({type:'decision-progress',key:options.key,...stats})
          await tick()
          deadline=performance.now()+45
        }
        if(paused) throw Error('Replay cancelled.')
      }
      if(type==='decision') return decisionScan(exp,options,progress)
      await keepDecision(exp,options,{progress,observe:measureChallenge,prepare:next=>preparePrefix(next,()=>progress({updates:0,total:1}))})
      if(options.prompt!==exp.config.prompt) exp.config.privateText=true
      expected=null
      exact=match=undefined
      source='live'
      requested='cpu'
      exp.runtime.close()
      guess=null
      return summary()
    }
    case 'routing': {
      requireThat(headTask(exp,lesson) && sides.includes(options.side),'Choose a copying checkpoint.')
      const state=await exp.seek(options.side,options.at)
      const report=routingTest(exp.engine,state,'BEACHBE',options.position,options.upstream,exp.engine.vocab.indexOf('A'))
      return {...report,side:options.side,seed:exp.config.spec.seed,fingerprint:fingerprint(state)}
    }
    case 'measurements':
      requireThat(match && expected,'Run a public experiment first.')
      return measurementReport(exp,options.text,expected)
    case 'device': return checkDevice()
    case 'status': return summary()
    case 'train': return fit()
    case 'step': return fit(1)
    case 'inspect': {
      const result = await inspect(exp, options)
      if (options.headMode) {
        result.effects = measureHeads(exp, options.side, options.headMode)
        if (result.effects) result.effects.sites = result[options.side].sites
      }
      return result
    }
    case 'teaching': {
      const session = await prepareTeaching(exp,options.side,options.at,options.prompt,options.focus)
      const { summary: view } = session
      const slot = options.slot ?? view.omit ?? exp.engine.spec.context - 1
      const selection = session.select(slot)
      const effects = []
      if (options.scan) {
        requireThat(view.canOmit && view.canScan,'Select a smaller unmasked CPU update to measure every target.')
        let next = 0
        for (let i=0; i<view.count; i++) {
          if (paused) break
          effects.push(session.measure(i))
          const now = performance.now()
          if (now >= next) {
            postMessage({type:'scan',key:options.key,count:i+1})
            await tick()
            next=now+50
          }
        }
      }
      return { view, selection, effects, cancelled:options.scan && effects.length!==view.count }
    }
    case 'compare': return compareGenerated(options)
    case 'fork':
      exp.checkBudget()
      await exp.fork(options.side, options.at, options)
      if ((options.treatment && options.treatment.kind !== 'omit') || options.prompt !== exp.config.prompt) exp.config.privateText = true
      expected = null
      exact = match = undefined
      measureChallenge(exp)
      await preparePrefix(exp, tickEvery(16))
      source = 'live'
      requested = options.backend
      guess = options.guess ?? null
      if (requested !== exp.runtime.name) exp.runtime.close()
      return options.train ? fit() : summary()
    case 'select': {
      const previous = exp.active
      exp.active = integer(options.pair, 0, exp.pairs.length - 1, 'Fork')
      try {
        const checkpoint = tickEvery(16)
        await preparePrefix(exp, () => {
          if (paused) throw Error('Switch cancelled. The original comparison is still open.')
          return checkpoint()
        })
        if (paused) throw Error('Switch cancelled. The original comparison is still open.')
        guess = null
        return summary()
      } catch (err) {
        exp.active = previous
        throw err
      }
    }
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
      return save(exp, options.guess ?? guess, options.view ?? null)
    case 'verify':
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

postMessage({type:'started'})

// Queue substantive commands. Pause can interrupt a training loop between atomic pairs.
let queue = Promise.resolve(), interruption = 0
onmessage = ({ data: { id, type, options = {} } }) => {
  if (type === 'pace') {
    headSide = sides.includes(options.headSide) ? options.headSide : null
    stopOnChange = options.stop === true
    delay = [3,12].includes(options.hz) ? 1000/options.hz : 0
    return
  }
  if (type === 'pause') { paused = true; interruption++; return }
  const generation = interruption
  queue = queue.then(async () => {
    // A pause sent during a queued operation or prefix reconstruction must
    // survive entry to fit(). Resume arrives as a new command.
    paused = generation !== interruption
    try {
      const value = await handle(type, options)
      postMessage({ id, value })
    } catch (error) {
      postMessage({ id, error: error.message || String(error), recovery: exp ? summary() : null })
    }
  })
}
