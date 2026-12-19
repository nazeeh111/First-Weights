import { stepFor } from '../engine/branches.js'
import { fingerprint } from '../engine/experiment.js'
import { requireThat } from '../engine/data.js'

// A new fork may change the probe. Re-evaluate only the inherited part once
// per prompt, using checkpointed GPU transitions verbatim.
const cache = new WeakMap()
export async function preparePrefix(exp, progress) {
  const pair = exp.pair
  if (!pair?.parent || cache.has(pair)) return
  const prompt = pair.prompt
  const base = pair.A.rows[0].step
  const prefix = []
  const prompts = new Map([[exp.stem, exp.config.prompt]])
  for (const p of exp.pairs) {
    prompts.set(p.A, p.prompt)
    prompts.set(p.B, p.prompt)
  }
  const ids = exp.engine.data.encode(prompt)
  let state
  for (let i = 0; i < base; i++) {
    const { track, i: j, rate } = exp.locate('A', i - base)
    const row = track.rows[j]
    if (prompts.get(track) === prompt) {
      state = null
      continue
    }
    if (!j || row.backend === 'webgpu') state = track.saved.find(entry => entry.at === j).state
    else if (state) state = (await stepFor(exp.engine, state, rate, track, j)).state
    else state = await exp.seek('A', i - base)
    requireThat(row.hash === fingerprint(state), 'Inherited checkpoint mismatch.')
    const { top, probs } = exp.engine.forward(state, ids)
    prefix[i] = { ...row, top, confidence: probs[top] }
    if (progress) await progress()
  }
  cache.set(pair, prefix)
}

export function displayTimeline(exp) {
  const rows = exp.timeline()
  const updates = cache.get(exp.pair)
  if (updates) updates.forEach((row, i) => { rows.A[i] = rows.B[i] = row })
  return rows
}
