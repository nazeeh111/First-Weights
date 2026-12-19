import { graph } from './graph.js'
import { workspace } from './cpu.js'
import { corpus, effectiveRate, holdout, integer, rate, requireThat, sampleBatch, shape, stream } from './data.js'

export const engineVersion = 'fw-decoder/1'
export const copyState = state => ({
  step: state.step, rng: state.rng, w: state.w.slice(), m: state.m.slice(), v: state.v.slice()
})

export function initialize(plan) {
  const { count, tensors } = plan.weights
  const { seed } = plan.spec
  const random = stream(seed ^ 0x51f15e)
  const w = new Float32Array(count)
  for (const { start, size, scale } of tensors) {
    for (let i = start; i < start + size; i++) w[i] = (random.next() * 2 - 1) * Math.sqrt(3) * scale
  }
  return { step: 0, rng: (seed ^ 0x343fd) >>> 0, w, m: new Float32Array(count), v: new Float32Array(count) }
}

export function probabilities(logits, temperature = 1) {
  requireThat(temperature >= 0.05 && temperature <= 5, 'Temperature must be between 0.05 and 5.')
  const max = Math.max(...logits)
  const exp = Array.from(logits, l => Math.exp((l - max) / temperature))
  const sum = exp.reduce((x, y) => x + y, 0)
  requireThat(Number.isFinite(sum) && sum > 0, 'Prediction is not finite.')
  return exp.map(v => v / sum)
}

export function argmax(values) {
  let winner = 0
  for (let j = 1; j < values.length; j++) if (values[j] > values[winner]) winner = j
  return winner
}

// The optimizer is shared by both gradient backends. The new state is published
// only after all components are finite. A failed step never advances the sampler.
export function optimize(state, result, batch, peak, tensors, tuning) {
  const learningRate = effectiveRate(rate(peak),state.step+1,tuning)
  const { gradient: grad, loss } = result
  requireThat(Number.isFinite(loss) && loss >= 0 && grad.length === state.w.length, 'Invalid training result.')
  let norm2 = 0
  for (let j = 0; j < grad.length; j++) norm2 += grad[j] ** 2
  requireThat(Number.isFinite(norm2), 'Training produced a non-finite gradient.')
  const norm = Math.sqrt(norm2), limit = tuning?.clip ?? 1
  const clip = limit / Math.max(limit, norm)
  const next = copyState(state)
  next.rng = batch.rng
  next.step++
  const b1 = 1 - 0.9 ** next.step, b2 = 1 - 0.999 ** next.step
  let change = 0, largest = 0, index = 0
  const byTensor = []
  for (const { start, size } of tensors) {
    let sum = 0
    for (let j = start; j < start + size; j++) {
      const g = grad[j] * clip
      next.m[j] = 0.9 * state.m[j] + 0.1 * g
      next.v[j] = 0.999 * state.v[j] + 0.001 * g * g
      // Decoupled AdamW on every tensor. Preserve the exact legacy operation
      // order and round once when publishing to the float32 weight buffer.
      const direction = learningRate * (next.m[j] / b1) / (Math.sqrt(next.v[j] / b2) + 1e-8)
      next.w[j] = state.w[j] * (1 - learningRate * (tuning?.decay ?? 0)) - direction
      const delta = next.w[j] - state.w[j]
      if (Math.abs(delta) > Math.abs(largest)) {
        largest = delta
        index = j
      }
      sum += delta * delta
    }
    change += sum
    byTensor.push(Math.sqrt(sum))
  }
  requireThat(Number.isFinite(change), 'Update would produce invalid weights.')
  return { state: next, update: {
    loss, offsets: batch.offsets, norm, clip, change: Math.sqrt(change), byTensor,
    largest: { index, gradient: grad[index], before: state.w[index], after: next.w[index] }
  } }
}

export class Engine {
  constructor(config, texts) {
    this.spec = shape(config)
    this.data = corpus(texts, this.spec.context)
    this.vocab = this.data.vocab
    this.plan = graph(this.spec, this.vocab.length)
    this.cpu = workspace(this.plan)
    this.validation = this.evaluator(this.data.valid)
    this.probes = new Map()
  }

  start() { return initialize(this.plan) }

  evaluator(ids, cap = 8) {
    const held = holdout(ids, this.spec.context, cap)
    requireThat(held.offsets.length > 0, 'Evaluation split too short.')
    const evaluate = workspace(graph(this.spec, this.vocab.length, held.offsets.length))
    return state => {
      const { loss, logits } = evaluate(state.w, held.x, held.y)
      const v = this.vocab.length
      let correct = 0
      for (let r = 0; r < held.y.length; r++) {
        if (argmax(logits.subarray(r * v, (r + 1) * v)) === held.y[r]) correct++
      }
      requireThat(Number.isFinite(loss), 'Validation loss is not finite.')
      return { loss, correct, total: held.y.length }
    }
  }

  async step(state, learningRate, backend = null) {
    const batch = sampleBatch(this.spec, this.data.training, state.rng)
    const result = backend
      ? await backend.gradient(state.w, batch.x, batch.y)
      : this.cpu(state.w, batch.x, batch.y, true)
    return optimize(state, result, batch, learningRate, this.plan.weights.tensors, this.spec.tuning)
  }

  forward(state, tokens, mute = null) {
    const ids = tokens.slice(-this.spec.context)
    const time = ids.length
    integer(time, 1, this.spec.context, 'Prompt length')
    if (mute) {
      integer(mute.layer, 0, this.spec.layers - 1, 'Layer')
      integer(mute.head, 0, this.spec.heads - 1, 'Head')
    }
    if (!this.probes.has(time)) {
      const plan = graph(this.spec, this.vocab.length, 1, time)
      if (this.probes.size >= 5) this.probes.delete(this.probes.keys().next().value)
      this.probes.set(time, { plan, execute: workspace(plan) })
    }
    const { plan, execute } = this.probes.get(time)
    const { a, logits } = execute(state.w, ids, null, false, mute)
    const last = logits.slice(-this.vocab.length)
    return { plan, ids, a, logits: last, probs: probabilities(last), top: argmax(last) }
  }

  probe(state, prompt, mute = null, capture = null) {
    const { plan, ids, a, logits, probs, top } = this.forward(state, this.data.encode(prompt), mute)
    const { time, spec, weights, residuals } = plan
    const { heads, width: d } = spec
    const at = (time - 1) * d
    const attention = plan.attention.map(({ scores }) =>
      Array.from({ length: heads }, (_, j) => Array.from(a.slice(
        scores + (j * time + time - 1) * time, scores + (j + 1) * time * time))))
    // Project each additive path through the realized final normalization scale.
    // This sums to the logit up to float rounding, without implying causality.
    let norm2 = 0
    for (let j = 0; j < d; j++) norm2 += a[plan.h + at + j] ** 2
    const denom = Math.sqrt(1e-5 + norm2 / d)
    const components = residuals.map(({ name, offset }) => {
      let dot = 0
      for (let j = 0; j < d; j++) dot += a[offset + at + j] * state.w[weights.readout + j * this.vocab.length + top]
      return { name, value: dot / denom }
    })
    const probe = { ids: Array.from(ids), top, probs, logits: Array.from(logits), attention, components }
    if (capture) probe.flow = capture(plan, a)
    return probe
  }

  generate(state, prompt, count = 64, temperature = 0.8, sampleSeed = 1234) {
    integer(count, 1, 256, 'Length')
    const random = stream(integer(sampleSeed, 0, 0xffffffff, 'Sample seed'))
    const ids = Array.from(this.data.encode(prompt))
    let text = ''
    for (let i = 0; i < count; i++) {
      const { logits } = this.forward(state, ids)
      const distribution = probabilities(logits, temperature)
      let r = random.next(), token = 0
      while (token + 1 < distribution.length && (r -= distribution[token]) > 0) token++
      ids.push(token)
      text += this.vocab[token] || '�'
    }
    return text
  }
}
