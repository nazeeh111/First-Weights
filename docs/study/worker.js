import { trial } from './trial.js'
import { describe, propose, recommend, rates, methods } from './controller.js'
import { integer, requireThat, shape } from '../engine/data.js'
import { trialSeed } from './tasks.js'

postMessage({type:'started'})

let stopped = false, running = false
const warn = message => postMessage({ type: 'warning', message })
async function run(options) {
  const { config, method, prior, local, rounds, steps } = options
  const spec = shape(config.spec)
  integer(rounds, 1, rates.length, 'Trials')
  integer(steps, 1, 128, 'Updates per trial')
  requireThat(methods.includes(method), 'Unknown controller.')
  const features = describe(config.texts.train, spec)
  const history = method === 'fresh' || method === 'fixed' ? [] : prior
  let lastReport = 0, backend = options.backend
  for (let slot = local.length; slot < rounds && !stopped; slot++) {
    const decision = performance.now()
    const { rate, ranks } = propose(method, features, spec.seed, local, history)
    const decisionMs = performance.now() - decision
    const output = await trial({
      spec, texts: config.texts, rate, steps, seed: trialSeed(spec.seed, slot), backend, warn,
      onStep: async step => {
        if (performance.now() - lastReport > 80 || step === steps) {
          postMessage({ type: 'trialStep', slot, step, rate, steps })
          lastReport = performance.now()
          await new Promise(resolve => setTimeout(resolve, 0))
        }
        if (stopped && step < steps) throw Error('interrupted')
      }
    })
    if (output.backends.includes('cpu')) backend = 'cpu'
    local.push({ ...output, features, decisionMs, ranks })
    postMessage({ type: 'trial', value: { local, recommended: recommend(local) } })
  }
  return local
}

onmessage = async ({ data: { type, id, options } }) => {
  if (type === 'pause') { stopped = true; return }
  if (running) { postMessage({ id, error: 'A search is already running.' }); return }
  stopped = false
  running = true
  try { postMessage({ id, value: await run(options) }) }
  catch (error) {
    if (error.message === 'interrupted') postMessage({ id, value: options.local })
    else postMessage({ id, error: error.message })
  } finally { running = false }
}
