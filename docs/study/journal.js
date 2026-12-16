// A search file is separate from a model archive. It contains measurements
// and a fingerprint of the setup, with no corpus, prompt or tensors.
import { engineVersion } from '../engine/model.js'
import { integer, requireThat, shape } from '../engine/data.js'
import { sha256 } from '../engine/archive.js'
import { describe, methods, rates, fixed, propose } from './controller.js'
import { trialSeed } from './tasks.js'

export const journalLimit = 512 * 1024
const format = 'first-weights/search-1'

function finite(x, min = -1e8, max = 1e8) {
  requireThat(Number.isFinite(x) && x >= min && x <= max, 'Invalid trial measurement.')
  return x
}

function setupId(config) {
  return sha256(JSON.stringify([engineVersion, shape(config.spec), config.texts.train, config.texts.validation]))
}

function settings({ rounds, steps, method, backend }) {
  integer(rounds, 1, rates.length, 'Trials')
  integer(steps, 1, 128, 'Steps')
  requireThat(methods.includes(method) && ['cpu', 'webgpu'].includes(backend), 'Unknown search policy or device.')
  return { rounds, steps, method, backend }
}

export function observation({ features, rate, gain, success }) {
  requireThat(Array.isArray(features) && features.length === 5 && [...rates, fixed].includes(rate),
    'Invalid historical observation.')
  requireThat(success === (gain > 0), 'Incorrect trial outcome.')
  return { features: features.map(x => finite(x, -10, 10)), rate, gain: finite(gain), success }
}

export async function journal(config, study) {
  const body = {
    setup: await setupId(config), seed: config.spec.seed, options: settings(study.options),
    added: study.prior.map(observation), local: study.local
  }
  const digest = await sha256(JSON.stringify(body))
  return JSON.stringify({ format, digest, body }, null, 2)
}

export async function restoreJournal(text, config, history, transfer = false) {
  requireThat(text.length <= journalLimit, 'Search file exceeds 512 KiB.')
  const { format: type, digest, body } = JSON.parse(text)
  requireThat(type === format && digest === await sha256(JSON.stringify(body)), 'Invalid search file or checksum.')
  const options = settings(body.options)
  const seed = integer(body.seed, 0, 0xffffffff, 'Seed')
  requireThat(Array.isArray(body.added) && body.added.length <= 128 && Array.isArray(body.local) &&
    body.local.length > 0 && body.local.length <= options.rounds, 'Invalid search history.')
  const prior = body.added.map(observation)
  const local = []
  const features = describe(config.texts.train, config.spec)
  if (!transfer) requireThat(body.setup === await setupId(config) && seed === config.spec.seed,
    'Reopen the original experiment with the same text, model and seed, or add these observations as history.')
  for (const [i, row] of body.local.entries()) {
    const obs = observation(row)
    requireThat(obs.gain === finite(row.before, 0) - finite(row.after, 0) &&
      row.seed === trialSeed(seed, i) && row.steps === options.steps, 'Inconsistent trial metadata.')
    if (transfer) { local.push(obs); continue }
    const inputs = options.method === 'history' ? [...history, ...prior] : history
    const expected = propose(options.method, features, seed, local, inputs)
    requireThat(obs.rate === expected.rate && features.every((v, i) => Math.abs(v - obs.features[i]) < 1e-10) &&
      row.tokens === row.steps * config.spec.batch * config.spec.context, 'The proposal does not match this search.')
    requireThat([row.initial, row.final].every(x => typeof x === 'string' && /^[0-9a-f]{8}$/.test(x)) &&
      Array.isArray(row.backends) && row.backends.length > 0 && row.backends.length <= 2 &&
      row.backends.every(b => ['cpu', 'webgpu'].includes(b)), 'Invalid trial state.')
    const cost = {}
    for (const k of ['setupMs', 'trainMs', 'validateMs', 'totalMs']) cost[k] = finite(row.cost[k], 0)
    requireThat(Array.isArray(row.curve) && row.curve.length === Math.ceil(row.steps / 8) + 1 &&
      row.curve[0].loss === row.before && row.curve.at(-1).loss === row.after, 'Invalid trial curve.')
    const curve = row.curve.map(({ step, loss }, j) => {
      requireThat(step === Math.min(j * 8, row.steps), 'Unexpected trial step.')
      return { step, loss: finite(loss, 0) }
    })
    local.push({ ...obs, seed: row.seed, before: row.before, after: row.after, steps: row.steps,
      tokens: row.tokens, initial: row.initial, final: row.final, rng: integer(row.rng, 0, 0xffffffff, 'Sampler'),
      backends: row.backends, cost, curve, decisionMs: finite(row.decisionMs, 0), ranks: expected.ranks })
  }
  return { local, options, prior }
}
