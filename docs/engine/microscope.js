import { graph } from './graph.js'
import { workspace } from './cpu.js'
import { probabilities, argmax, copyState } from './model.js'
import { effectiveRate, integer, requireThat } from './data.js'
import { fingerprint } from './experiment.js'
import { batchFor, labelsFor, peakFor } from './branches.js'

export const groupNames = ['Embeddings', 'Attention', 'Feed-forward', 'Readout']
const workspaces = new WeakMap()

function locate(plan, edit) {
  const { layers, heads, width } = plan.spec
  const layer = integer(edit.layer, 0, layers - 1, 'Layer')
  const position = integer(edit.position ?? plan.time - 1, 0, plan.time - 1, 'Position')
  const byName = name => plan.forward.filter(op => op.name === name)
  const stage = edit.stage ?? 'head'
  let op, offset, count
  if (stage === 'head') {
    const head = integer(edit.head, 0, heads - 1, 'Head')
    op = byName('attend')[layer]
    count = width / heads
    offset = op.args[3] + position * width + head * count
  } else if (stage === 'mlp') {
    op = byName('tanh')[layer]
    count = 2 * width
    offset = op.args[1] + position * count
  } else if (stage === 'residual') {
    op = byName('add')[2 * layer + 1]
    count = width
    offset = op.args[2] + position * count
  } else throw Error('Unknown activation site.')
  if (edit.channel != null) {
    offset += integer(edit.channel, 0, count - 1, 'Channel')
    count = 1
  }
  return { end: plan.forward.indexOf(op) + 1, offset, count, position }
}

// A private, inference-only workspace. The tape is split into two consecutive
// passes using the same backing array. Each pass reloads weights and input,
// leaving already computed activations in place. No training plan is changed.
function scratch(engine, time) {
  if (!workspaces.has(engine)) workspaces.set(engine, new Map())
  const cache = workspaces.get(engine)
  if (!cache.has(time)) {
    const plan = graph(engine.spec, engine.vocab.length, 1, time)
    const segment = { ...plan }
    if (cache.size >= 3) cache.delete(cache.keys().next().value)
    cache.set(time, { plan, segment, execute: workspace(segment) })
  }
  return cache.get(time)
}

function context(engine, prompt) {
  requireThat(typeof prompt === 'string' && prompt.length && prompt.length <= 512, 'Enter a short nonempty prompt.')
  return engine.data.encode(prompt).slice(-engine.spec.context)
}

export function intervene(engine, state, prompt, edit) {
  const ids = context(engine, prompt)
  if (edit.kind === 'head') {
    const { top, probs, logits } = engine.forward(state, ids, edit)
    return { top, probs, logits: Array.from(logits) }
  }
  if (edit.kind === 'weight') {
    const i = integer(edit.index, 0, state.w.length - 1, 'Weight')
    requireThat(Number.isFinite(edit.value) && Math.abs(edit.value) <= 100, 'Weight must be between −100 and 100.')
    const copy = copyState(state)
    copy.w[i] = edit.value
    const { top, probs, logits } = engine.forward(copy, ids)
    return { top, probs, logits: Array.from(logits), original: state.w[i], replacement: copy.w[i] }
  }
  requireThat(edit.kind === 'activation', 'Select a weight, head or activation.')
  const { plan, segment, execute } = scratch(engine, ids.length)
  const { offset, count, end, position } = locate(plan, edit)
  segment.forward = plan.forward.slice(0, end)
  let donor
  if (edit.donor !== undefined) {
    const other = context(engine, edit.donor)
    requireThat(other.length === ids.length, 'The donor and recipient must use the same context length.')
    donor = execute(state.w, other).a.slice(offset, offset + count)
  } else requireThat(Number.isFinite(edit.value) && Math.abs(edit.value) <= 100, 'Activation must be between −100 and 100.')
  const { a } = execute(state.w, ids)
  const original = Array.from(a.slice(offset, offset + count))
  if (donor) a.set(donor, offset)
  else a.fill(edit.value, offset, offset + count)
  const replacement = Array.from(a.slice(offset, offset + count))
  segment.forward = plan.forward.slice(end)
  const logits = Array.from(execute(state.w, ids).logits.slice(-engine.vocab.length))
  return { original, replacement, position, logits, probs: probabilities(logits), top: argmax(logits) }
}

// Extract the actual query, key, value and attention buffers. The last position
// is the next-token query. Earlier rows are available for the triangular grid.
export function attentionTrace(engine, state, prompt, layer, head) {
  const ids = context(engine, prompt)
  const { a, plan } = engine.forward(state, ids)
  const { time, spec } = plan
  integer(layer, 0, spec.layers - 1, 'Layer')
  integer(head, 0, spec.heads - 1, 'Head')
  const op = plan.forward.filter(op => op.name === 'attend')[layer]
  const [q, k, v, z, scores, d, heads] = op.args
  const size = d / heads
  const vector = (offset, row) => {
    const start = offset + row * d + head * size
    return Array.from(a.slice(start, start + size))
  }
  const query = vector(q, time - 1)
  const rows = Array.from(ids, (id, i) => {
    const key = vector(k, i), value = vector(v, i)
    const at = scores + (head * time + i) * time
    const weights = Array.from(a.slice(at, at + i + 1))
    const products = key.map((x, j) => x * query[j])
    const dot = products.reduce((sum, x) => sum + x, 0)
    return { id, key, value, weights, products, dot, scaled: Math.fround(dot / Math.sqrt(size)) }
  })
  const headOffset = plan.attention[layer].values
  const mlpOffset = plan.forward.filter(op => op.name === 'tanh')[layer].args[1]
  const residualOffset = plan.forward.filter(op => op.name === 'add')[2 * layer + 1].args[2]
  const activations = {}
  for (const [name, base, n, stride] of [['head', headOffset + size * head, size, d],
    ['mlp', mlpOffset, d * 2, d * 2], ['residual', residualOffset, d, d]]) {
    activations[name] = Array.from(ids, (_, j) => Array.from(a.slice(base + j * stride, base + j * stride + n)))
  }
  return { query, rows, size, mixed: vector(z, time - 1), activations }
}

export function tensorGroup(name) {
  if (name === 'token' || name === 'position') return 0
  if (name === 'readout') return 3
  if (/\.(expand|contract)$/.test(name)) return 2
  return 1
}

export function combinations(engine, old, current, prompt, target) {
  const ids = context(engine, prompt)
  const before = engine.forward(old, ids).top
  const after = engine.forward(current, ids)
  const focus = integer(target ?? after.top, 0, engine.vocab.length - 1, 'Target token')
  const rival = before !== focus ? before : argmax(after.logits.map((x, i) => i === focus ? -Infinity : x))
  const masks = []
  for (let mask = 0; mask < 16; mask++) {
    const w = old.w.slice()
    for (const t of engine.plan.weights.tensors) {
      if (mask & (1 << tensorGroup(t.name))) w.set(current.w.subarray(t.start, t.start + t.size), t.start)
    }
    const { probs, top, logits } = engine.forward({ w }, ids)
    masks.push({ mask, top, probability: probs[focus], winProbability: probs[top],
      margin: logits[focus] - logits[rival], probs })
  }
  // Average marginal probability changes over all 4! orders. Every subset of
  // size k has coefficient k!(3-k)!/4!. This allocates interactions by convention.
  const size = n => n.toString(2).split('1').length - 1
  const contributions = groupNames.map((_, j) => {
    const bit = 1 << j
    let phi = 0
    for (const r of masks) if (!(r.mask & bit)) {
      phi += (masks[r.mask | bit].probability - r.probability) * [6, 2, 2, 6][size(r.mask)] / 24
    }
    return { phi, removal: masks[15 ^ bit].probability - masks[15].probability }
  })
  const sufficient = masks.filter(m => m.top === after.top)
  const smallest = Math.min(...sufficient.map(m => size(m.mask)))
  return { masks, contributions, focus, rival, smallest,
    minimal: sufficient.filter(m => size(m.mask) === smallest).map(m => m.mask) }
}

export async function transition(exp, side, at) {
  const { engine } = exp
  const { track, i, rate } = exp.locate(side, at)
  requireThat(i > 0, 'Choose a step with an update.')
  const [old, state] = await Promise.all([exp.seek(side, at - 1), exp.seek(side, at)])
  const batch = batchFor(engine, old.rng, track, i)
  const row = track.rows[i]
  requireThat(row.update.offsets.every((v, j) => v === batch.offsets[j]) &&
    fingerprint(state) === row.hash && state.rng === batch.rng, 'Checkpoint and batch disagree.')
  return { old, state, batch, row, rate:peakFor(track,i,rate) }
}

export async function weightTrace(exp, side, at, index) {
  const { engine } = exp
  const { track, i } = exp.locate(side, at)
  if (!i) {
    const state = await exp.seek(side, at)
    const j = integer(index ?? 0, 0, state.w.length - 1, 'Weight')
    return { index: j, after: state.w[j], step: state.step, start: true }
  }
  const { old, state, batch, row, rate } = await transition(exp, side, at)
  const j = integer(index ?? row.update.largest.index, 0, state.w.length - 1, 'Weight')
  const { gradient, loss } = engine.cpu(old.w, batch.x, labelsFor(batch), true)
  const biasM = 1 - 0.9 ** state.step, biasV = 1 - 0.999 ** state.step
  const direction = state.m[j] / biasM / (Math.sqrt(state.v[j] / biasV) + 1e-8)
  const examples = batch.offsets.map((offset, b) => {
    const n = engine.spec.context
    return { offset, ids: [...batch.x.slice(b * n, b * n + n), batch.y[b * n + n - 1]] }
  })
  return { index: j, before: old.w[j], after: state.w[j], change: state.w[j] - old.w[j], step: state.step,
    raw: gradient[j], loss, peak: rate, omit: batch.omit, backend: row.backend, norm: row.update.norm, clip: row.update.clip,
    rate:effectiveRate(rate,state.step,engine.spec.tuning), decay:engine.spec.tuning?.decay ?? 0, threshold:engine.spec.tuning?.clip ?? 1,
    previousM: old.m[j], previousV: old.v[j], m: state.m[j], v: state.v[j], biasM, biasV, direction, examples }
}
