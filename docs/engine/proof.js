import { sha256 } from './archive.js'

// Browsers may differ in the last bit of a reported logarithm. This second
// digest covers the actual state of training, independently of scalar metrics.
// It commits to every stored float32 checkpoint, the fingerprint, sampled
// offsets and predictions of every intervening step, and the full recipe.
export function trajectoryDigest({ version, config, vocab, stem, pairs }) {
  function track({ rows, saved }) {
    const discrete = rows.map(({ step, hash, top, correct, total, backend, update }) =>
      [step, hash, top, correct, total, backend, update?.offsets, update?.largest.index])
    return [discrete, saved]
  }
  return sha256(JSON.stringify([version, config, vocab, track(stem), pairs.map(p => [
    p.parent, p.prompt, p.limit, p.rateA, p.rateB, p.treatment, track(p.A), track(p.B)
  ])]))
}
