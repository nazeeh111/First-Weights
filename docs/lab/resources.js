import { limits } from '../engine/data.js'
import { stride } from '../engine/experiment.js'

// Mirror the engine's per-step reservation including the current endpoint
// and spare capacity. The caller can overestimate vocabulary size safely.
export function estimateBytes(params, warmup, updates, gpu) {
  const count = n => 1 + (gpu ? n : Math.ceil(n / stride))
  const points = count(warmup) + 2 * count(updates)
  const rows = warmup + 2 * updates + 3
  return (points + 4) * params * 16 + (rows + 3) * 1700 + 2 * limits.bytes
}
