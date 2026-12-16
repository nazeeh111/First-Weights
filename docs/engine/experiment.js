import { Engine, copyState, engineVersion } from './model.js'
import { limits, integer, rate, requireThat, sampleBatch, shape } from './data.js'
import { webgpu } from './gpu.js'

export const stride = 12
export const sides = ['A', 'B']

export function validPrompt(prompt) {
  requireThat(typeof prompt === 'string' && prompt.length > 0 && prompt.length <= 512,
    'Use a nonempty prompt of up to 512 UTF-16 units.')
  return prompt
}

export function config(input) {
  const { title, spec, texts, prompt, warmup, initialRate, rateA, rateB, updates } = input
  requireThat(typeof title === 'string' && title.trim() && title.length <= 80, 'Give the experiment a short name.')
  return {
    title, spec: shape(spec), texts: { train: texts.train, validation: texts.validation },
    prompt: validPrompt(prompt), warmup: integer(warmup, 0, 128, 'Shared steps'),
    initialRate: rate(initialRate), rateA: rate(rateA), rateB: rate(rateB),
    updates: integer(updates, 1, limits.steps, 'Paired steps'), privateText: input.privateText !== false
  }
}

// Cheap divergence indicator. The file envelope separately uses SHA-256.
export function fingerprint(state) {
  let hash = (2166136261 ^ state.step ^ state.rng) >>> 0
  for (const field of [state.w, state.m, state.v]) {
    const words = new Uint32Array(field.buffer, field.byteOffset, field.length)
    for (let i = 0; i < words.length; i++) hash = Math.imul(hash ^ words[i], 16777619)
  }
  return (hash >>> 0).toString(16).padStart(8, '0')
}

export function observe(engine, state, prompt, update = null, backend = null) {
  const { top, probs } = engine.forward(state, engine.data.encode(prompt))
  const { loss, correct, total } = engine.validation(state)
  return { step: state.step, valid: loss, correct, total, top, confidence: probs[top],
    hash: fingerprint(state), backend, update }
}

function append(track, state, row) {
  const i = track.rows.length
  // GPU arithmetic can differ between devices. Store every device-produced state.
  if (i > 1 && (i - 1) % stride && track.rows[i - 1].backend !== 'webgpu') track.saved.pop()
  track.saved.push({ at: i, state })
  track.rows.push(row)
}

function trackAt(engine, state, prompt) {
  return { rows: [observe(engine, state, prompt)], saved: [{ at: 0, state: copyState(state) }] }
}

export function lastState(track) { return track.saved.at(-1).state }

export function comparison(pair) {
  const n = pair.A.rows.length - 1
  let first = null, sumA = 0, sumB = 0
  for (let i = 1; i <= n; i++) {
    const a = pair.A.rows[i], b = pair.B.rows[i]
    if (first === null && a.top !== b.top) first = i
    sumA += a.valid
    sumB += b.valid
  }
  const done = n === pair.limit
  const winner = !done ? null : Math.abs(sumA - sumB) < n * 1e-8 ? 'tie' : sumA < sumB ? 'A' : 'B'
  return { n, first, done, winner, meanA: n ? sumA / n : null, meanB: n ? sumB / n : null }
}

// A transaction contains either a single common update or both matched updates.
// Retry the whole transaction on the CPU after a device failure.
export class Runtime {
  constructor(engine, warn = () => {}) {
    this.engine = engine
    this.warn = warn
    this.device = null
  }

  async use(requested, open = webgpu) {
    this.close()
    if (requested === 'webgpu') {
      try { this.device = await open(this.engine) } catch (error) { this.fallback(error) }
    }
    return this.name
  }

  get name() { return this.device ? 'webgpu' : 'cpu' }
  close() { this.device?.close(); this.device = null }
  fallback(error) {
    this.close()
    this.warn((error?.message || 'GPU failure') + ' Using CPU from the last complete step.')
  }

  async advance(states, rates) {
    const attempt = async () => {
      const results = []
      for (let i = 0; i < states.length; i++) {
        results.push(await this.engine.step(states[i], rates[i], this.device))
      }
      return results
    }
    try { return await attempt() } catch (error) {
      if (!this.device) throw error
      this.fallback(error)
      return attempt()
    }
  }
}

export class Experiment {
  constructor(input, warn) {
    this.config = config(input)
    this.version = engineVersion
    this.engine = new Engine(this.config.spec, this.config.texts)
    this.runtime = new Runtime(this.engine, warn)
    this.stem = trackAt(this.engine, this.engine.start(), this.config.prompt)
    this.pairs = []
    this.active = 0
    if (!this.config.warmup) this.openPair(null, lastState(this.stem), this.config)
  }

  get pair() { return this.pairs[this.active] }
  get done() { return !!this.pair && this.pair.A.rows.length === this.pair.limit + 1 }

  openPair(parent, state, options) {
    const { prompt, rateA, rateB, updates } = options
    requireThat(this.pairs.length < limits.pairs, 'This file has 12 comparisons. Save it before starting a new one.')
    const pair = { parent, prompt: validPrompt(prompt), rateA: rate(rateA), rateB: rate(rateB),
      limit: integer(updates, 1, limits.steps, 'Paired steps'),
      A: trackAt(this.engine, state, prompt), B: trackAt(this.engine, state, prompt) }
    this.active = this.pairs.push(pair) - 1
    return pair
  }

  async fork(side, at, options) {
    requireThat(sides.includes(side) && this.pair, 'Select a branch.')
    const state = await this.seek(side, at)
    return this.openPair({ pair: this.active, side, at }, state, options)
  }

  // at is relative to the fork. Negative positions select the common prefix.
  locate(side, at, pairId = this.active) {
    requireThat(sides.includes(side), 'Unknown branch.')
    const pair = this.pairs[pairId]
    if (!pair) {
      integer(at, -this.config.warmup, this.stem.rows.length - 1 - this.config.warmup, 'Position')
      return { track: this.stem, i: at + this.config.warmup, rate: this.config.initialRate }
    }
    integer(at, -pair.A.rows[0].step, pair[side].rows.length - 1, 'Position')
    if (at >= 0) return { track: pair[side], i: at, rate: pair['rate' + side] }
    if (pair.parent) return this.locate(pair.parent.side, pair.parent.at + at, pair.parent.pair)
    return { track: this.stem, i: at + this.config.warmup, rate: this.config.initialRate }
  }

  async seek(side, at, pairId = this.active) {
    const { track, i, rate } = this.locate(side, at, pairId)
    const saved = track.saved.findLast(s => s.at <= i)
    let state = copyState(saved.state)
    for (let j = saved.at + 1; j <= i; j++) {
      requireThat(track.rows[j].backend === 'cpu', 'Missing GPU checkpoint.')
      state = (await this.engine.step(state, rate)).state
    }
    requireThat(fingerprint(state) === track.rows[i].hash,
      'Replay differs from the saved state. Try a stored step on the original browser.')
    return state
  }

  checkBudget() {
    const tracks = [this.stem, ...this.pairs.flatMap(p => [p.A, p.B])]
    const points = tracks.reduce((n, t) => n + t.saved.length, 0)
    const rows = tracks.reduce((n, t) => n + t.rows.length, 0)
    const bytes = (points + 4) * this.engine.plan.weights.count * 16 + (rows + 3) * 1700
    requireThat(bytes < limits.archive - 2 * limits.bytes, 'Checkpoint budget reached. Export the run or reduce width and steps.')
  }

  async advance() {
    requireThat(!this.done, 'The selected comparison is complete.')
    this.checkBudget()
    const pair = this.pair
    const tracks = pair ? [pair.A, pair.B] : [this.stem]
    const rates = pair ? [pair.rateA, pair.rateB] : [this.config.initialRate]
    const results = await this.runtime.advance(tracks.map(lastState), rates)
    const rows = results.map(({ state, update }) =>
      observe(this.engine, state, pair?.prompt ?? this.config.prompt, update, this.runtime.name))
    if (pair) requireThat(rows[0].update.offsets.every((v, i) => v === rows[1].update.offsets[i]),
      'The matched data streams diverged.')
    results.forEach(({ state }, j) => append(tracks[j], state, rows[j]))
    if (!pair && results[0].state.step === this.config.warmup) {
      this.openPair(null, results[0].state, this.config)
    }
    return rows
  }

  timeline() {
    const pair = this.pair
    const base = pair?.A.rows[0].step ?? this.config.warmup
    const end = pair ? pair.A.rows.length - 1 : this.stem.rows.length - 1 - base
    const traces = {}
    for (const side of sides) {
      const series = []
      for (let i = -base; i <= end; i++) {
        const { track, i: j } = this.locate(side, i)
        series.push(track.rows[j])
      }
      traces[side] = series
    }
    return { ...traces, base, end, verdict: pair ? comparison(pair) : null }
  }

  async inspect(at, prompt, mute = null) {
    validPrompt(prompt)
    const result = {}
    for (const side of sides) {
      const state = await this.seek(side, at)
      const { track, i } = this.locate(side, at)
      const row = track.rows[i]
      const before = this.engine.probe(state, prompt)
      const after = mute ? this.engine.probe(state, prompt, mute) : null
      result[side] = { before, after, row }
    }
    return result
  }
}

export function checkOrder(engine, row, rng) {
  const batch = sampleBatch(engine.spec, engine.data.training, rng)
  requireThat(row.update.offsets.length === batch.offsets.length &&
    batch.offsets.every((v, j) => v === row.update.offsets[j]), 'Data order mismatch.')
  return batch.rng
}
