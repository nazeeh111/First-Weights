// Evidence forks use the same decoder, Adam update and sampler as rate forks.
// A rule is immutable and local to one pair. Its descendants start clean unless
// the user explicitly chooses another edited stream.
import { Experiment, Runtime, fingerprint, sides } from './experiment.js'
import { copyState, optimize } from './model.js'
import { ignoredLabel, integer, limits, rate, requireThat, sampleBatch } from './data.js'

const recipes = new WeakMap()
const indexed = new WeakMap()
export const newFormat = 'first-weights/2'

function known(engine, text, size) {
  requireThat(typeof text === 'string' && text.length <= limits.bytes &&
    new TextEncoder().encode(text).length <= limits.bytes && [...text].length === size,
  'The two data streams must have the same character count.')
  const ids = engine.data.encode(text)
  requireThat(!ids.includes(0), 'Use only characters from the training vocabulary.')
  return ids
}

function validate(engine, patch, rateA, rateB) {
  if (patch === undefined) return
  requireThat(patch && rateA === rateB, 'Change the evidence with equal learning rates.')
  const { context, batch } = engine.spec
  // Branch A repeats the source. B borrows a single update from the
  // other recipe, then uses A's peak rate and training stream thereafter.
  if (patch.kind === 'once') {
    if (Object.hasOwn(patch, 'rate')) {
      requireThat(patch.A === undefined && patch.B === undefined && patch.rate !== rateA,
        'Change either the rate or the batch on one step.')
      return { kind: 'once', rate: rate(patch.rate) }
    }
    const rule = { kind:'once', A:patch.A, B:patch.B }
    const size = engine.data.training.length
    indexed.set(rule, { A:known(engine,patch.A,size), B:known(engine,patch.B,size) })
    return rule
  }
  if (patch.kind === 'omit') {
    return { kind: 'omit', index: integer(patch.index, 0, batch - 1, 'Example'),
      position: integer(patch.position, 0, context - 1, 'Target position') }
  }
  if (patch.kind === 'example') {
    const index = integer(patch.index, 0, batch - 1, 'Example')
    const sequence = known(engine, patch.sequence, context + 1)
    const rule = { kind: 'example', index, sequence: patch.sequence }
    indexed.set(rule, { B: sequence })
    return rule
  }
  requireThat(patch.kind === 'corpus', 'Unknown intervention.')
  const rule = { kind: 'corpus', A: patch.A, B: patch.B }
  const size = engine.data.training.length
  indexed.set(rule, { A: known(engine, patch.A, size), B: known(engine, patch.B, size) })
  return rule
}

export function challenges(engine, rows) {
  requireThat(Array.isArray(rows), 'Provide prediction tests as an array.')
  integer(rows.length, 1, 32, 'Prediction tests')
  return rows.map(({ prompt, answer }, i) => {
    requireThat(typeof prompt === 'string' && prompt.length && [...prompt].length <= engine.spec.context &&
      typeof answer === 'string' && [...answer].length === 1 && !engine.data.encode(prompt + answer).includes(0),
    'Check the context and alphabet on challenge ' + (i + 1) + '.')
    return { prompt, answer }
  })
}

function register(pair, rule) {
  if (rule) {
    pair.treatment = rule
    for (const side of sides) recipes.set(pair[side], { side, rule })
  }
  return pair
}

export function restoreRule(exp, pair, patch, index) {
  const rule = validate(exp.engine, patch, pair.rateA, pair.rateB)
  if (index === 0) requireThat(JSON.stringify(rule) === JSON.stringify(exp.config.treatment),
    'The first branch intervention differs from the run configuration.')
  return register(pair, rule)
}

export function peakFor(track, i, normal) {
  const choice = recipes.get(track)
  return i === 1 && choice?.side === 'B' && choice.rule.kind === 'once'
    ? choice.rule.rate ?? normal : normal
}

function streamFor(engine, recipe, i) {
  if (recipe?.rule.kind === 'corpus') return indexed.get(recipe.rule)[recipe.side]
  if (recipe?.rule.kind === 'once' && recipe.rule.rate === undefined) {
    return indexed.get(recipe.rule)[i === 1 ? recipe.side : 'A']
  }
  return engine.data.training
}

// Recover one example from the recorded offsets on the actual stream,
// including one-time replacements. Inspection never consumes the sampler.
export function trainingExample(engine, track, i, index = 0) {
  integer(index, 0, engine.spec.batch - 1, 'Example')
  const recipe = recipes.get(track)
  const changed = recipe && indexed.get(recipe.rule)?.[recipe.side]
  if (changed && recipe.rule.kind === 'example' && i === 1 && recipe.rule.index === index)
    return Array.from(changed)
  const ids = streamFor(engine, recipe, i)
  const start = track.rows[i].update.offsets[index]
  return Array.from(ids.subarray(start, start + engine.spec.context + 1))
}

export function batchFor(engine, rng, track, i) {
  const recipe = recipes.get(track)
  const changed = recipe && indexed.get(recipe.rule)?.[recipe.side]
  const ids = streamFor(engine, recipe, i)
  const batch = sampleBatch(engine.spec, ids, rng)
  if (recipe?.side === 'B' && recipe.rule.kind === 'omit' && i === 1) {
    batch.omit = recipe.rule.index * engine.spec.context + recipe.rule.position
  }
  if (recipe?.rule.kind === 'example' && i === 1 && changed) {
    const offset = recipe.rule.index * engine.spec.context
    batch.x.set(changed.subarray(0, engine.spec.context), offset)
    batch.y.set(changed.subarray(1), offset)
  }
  return batch
}

// Keep a true copy of every label for inspection. Mask the loss on just this
// call, including when the answer is an input to a later prediction.
export function labelsFor(batch) {
  if (batch.omit == null) return batch.y
  const labels = batch.y.slice()
  labels[integer(batch.omit, 0, labels.length - 1, 'Ignored loss')] = ignoredLabel
  return labels
}

export async function stepFor(engine, state, rate, track, i, device = null) {
  if (!recipes.has(track)) return engine.step(state, rate, device)
  const batch = batchFor(engine, state.rng, track, i)
  const labels = labelsFor(batch)
  const result = device
    ? await device.gradient(state.w, batch.x, labels)
    : engine.cpu(state.w, batch.x, labels, true)
  return optimize(state, result, batch, peakFor(track,i,rate), engine.plan.weights.tensors, engine.spec.tuning)
}

class PairedRuntime extends Runtime {
  constructor(run, warn) {
    super(run.engine, warn)
    this.run = run
  }

  async advance(states, rates) {
    const pair = this.run.pair
    if (!pair?.treatment) return super.advance(states, rates)
    const attempt = async () => {
      const results = []
      for (const [j, side] of sides.entries()) {
        results.push(await stepFor(this.engine, states[j], rates[j], pair[side], pair[side].rows.length, this.device))
      }
      return results
    }
    try { return await attempt() } catch (err) {
      if (!this.device) throw err
      this.fallback(err)
      return attempt()
    }
  }
}

export class Laboratory extends Experiment {
  constructor(input, warn) {
    super(input, warn)
    this.runtime = new PairedRuntime(this, warn)
    if (input.treatment !== undefined) {
      const { rateA, rateB } = this.config
      this.config.treatment = validate(this.engine, input.treatment, rateA, rateB)
      if (this.pair) register(this.pair, this.config.treatment)
    }
    if (input.tests !== undefined) this.config.tests = challenges(this.engine, input.tests)
  }

  openPair(parent, state, options) {
    const rule = validate(this.engine, options.treatment, options.rateA, options.rateB)
    if (rule?.kind === 'corpus' || (rule?.kind === 'once' && rule.A !== undefined)) {
      const bytes = new TextEncoder().encode(JSON.stringify([rule, this.config,
        ...this.pairs.map(p => p.treatment ?? null)])).length
      requireThat(bytes < 2 * 1024 * 1024, 'Too much edited text in this file. Save it and begin a new one.')
    }
    return register(super.openPair(parent, state, options), rule)
  }

  checkBudget() {
    super.checkBudget()
    // Reserve additional room for branch-specific corpora. Ordinary rate
    // forks keep the original budget and file format.
    if (!this.pairs.some(p => p.treatment)) return
    const tracks = [this.stem, ...this.pairs.flatMap(p => [p.A, p.B])]
    const states = tracks.reduce((n, t) => n + t.saved.length, 4)
    const rows = tracks.reduce((n, t) => n + t.rows.length, 3)
    requireThat(states * this.engine.plan.weights.count * 16 + rows * 1700 < limits.archive - 2500000,
      'Checkpoint budget reached. Save this comparison before starting another.')
  }

  async seek(side, at, pairId = this.active) {
    const { track, i, rate } = this.locate(side, at, pairId)
    if (!recipes.has(track)) return super.seek(side, at, pairId)
    const saved = track.saved.findLast(s => s.at <= i)
    let state = copyState(saved.state)
    for (let j = saved.at + 1; j <= i; j++) {
      requireThat(track.rows[j].backend === 'cpu', 'Missing device checkpoint.')
      state = (await stepFor(this.engine, state, rate, track, j)).state
    }
    requireThat(fingerprint(state) === track.rows[i].hash, 'Edited data replay does not match the saved state.')
    return state
  }
}
