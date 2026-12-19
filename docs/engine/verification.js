import { stepFor } from './branches.js'
import { observe } from './experiment.js'
import { requireThat } from './data.js'

const close = (x, y, tol = 1e-7) => Number.isFinite(x) && Number.isFinite(y) &&
  Math.abs(x - y) <= tol * (1 + Math.abs(y))

export function sameMetrics(a, b) {
  return a.step === b.step && a.hash === b.hash && a.top === b.top &&
    a.correct === b.correct && a.total === b.total && close(a.valid, b.valid) && close(a.confidence, b.confidence)
}

function sameUpdate(a, b) {
  if (!a || !b) return a === b
  return ['loss', 'norm', 'clip', 'change'].every(k => close(a[k], b[k])) &&
    a.offsets.length === b.offsets.length && a.offsets.every((x, i) => x === b.offsets[i]) &&
    a.byTensor.length === b.byTensor.length && a.byTensor.every((x, i) => close(x, b.byTensor[i])) &&
    a.largest.index === b.largest.index && ['gradient', 'before', 'after'].every(k => close(a.largest[k], b.largest[k]))
}

export function sameRow(a, b) { return sameMetrics(a, b) && sameUpdate(a.update, b.update) }

function exact(a, b) {
  return a.step === b.step && a.rng === b.rng && ['w', 'm', 'v'].every(k =>
    a[k].length === b[k].length && a[k].every((x, j) => x === b[k][j]))
}

// All GPU transitions include the resulting state. Check the actual deltas
// against adjacent checkpoints, and compare the gradient-derived quantities
// with a fresh CPU update on the same input. This tests numerical consistency.
// A file alone cannot establish authorship or identify a physical device.
function validateGPU(engine, previous, state, reference, update) {
  const other = reference.state, ref = reference.update
  requireThat(state.step === other.step && state.rng === other.rng &&
    state.w.every((v, i) => close(v, other.w[i], 0.002)) &&
    state.m.every((v, i) => close(v, other.m[i], 0.0001)) &&
    state.v.every((v, i) => close(v, other.v[i], 0.00001)), 'GPU state outside CPU tolerance.')
  requireThat(close(ref.loss, update.loss, 0.0001) && close(ref.norm, update.norm, 0.001) &&
    close(ref.clip, update.clip, 0.001), 'GPU training metrics outside tolerance.')
  let largest = 0, index = 0, total = 0
  for (const [j, tensor] of engine.plan.weights.tensors.entries()) {
    let sum = 0
    for (let i = tensor.start; i < tensor.start + tensor.size; i++) {
      const magnitude = Math.abs(state.w[i] - previous.w[i])
      if (magnitude > largest) { largest = magnitude; index = i }
      sum += magnitude * magnitude
    }
    total += sum
    requireThat(close(Math.sqrt(sum), update.byTensor[j]), 'Incorrect GPU tensor change.')
  }
  const big = update.largest
  const gradient = (state.m[index] - 0.9 * previous.m[index]) / (0.1 * update.clip)
  requireThat(close(Math.sqrt(total), update.change) && big.index === index &&
    big.before === previous.w[index] && big.after === state.w[index] &&
    close(big.gradient, gradient, 0.0001), 'Incorrect GPU weight change.')
}

export async function verifyTrack(engine, track, base, rate, prompt, progress, onState) {
  let state = base
  const saved = new Map(track.saved.map(point => [point.at, point.state]))
  for (const [at, row] of track.rows.entries()) {
    const snapshot = saved.get(at)
    if (at > 0) {
      const expected = await stepFor(engine, state, rate, track, at)
      if (row.backend === 'webgpu') {
        validateGPU(engine, state, snapshot, expected, row.update)
        state = snapshot
      } else {
        requireThat(sameUpdate(expected.update, row.update), 'Update metadata mismatch at step ' + row.step + '.')
        state = expected.state
      }
    }
    if (snapshot) requireThat(exact(state, snapshot), 'Inconsistent checkpoint at step ' + row.step + '.')
    requireThat(sameMetrics(observe(engine, state, prompt), row), 'Prediction or score mismatch at step ' + row.step + '.')
    onState?.(track, at, state)
    if (progress) await progress()
  }
}
