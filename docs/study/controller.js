// A small, non-neural controller. No weights, text, test data or engine dependency.
// A policy sees only this task's train-only features, prior trials and its own observations.
export const rates = Object.freeze([0.0005, 0.002, 0.006, 0.012, 0.024, 0.045, 0.085, 0.18])
export const methods = ['history', 'fresh', 'previous', 'fixed']
export const fixed = 0.01

export function describe(train, spec) {
  const chars = [...train]
  const counts = new Map(), pairs = new Map()
  const add = (m, k) => m.set(k, (m.get(k) || 0) + 1)
  for (let i = 1; i < chars.length; i++) {
    add(counts, chars[i - 1])
    add(pairs, chars[i - 1] + chars[i])
  }
  const entropy = map => Array.from(map.values()).reduce((s, value) => {
    const p = value / (chars.length - 1)
    return s - p * Math.log(p)
  }, 0)
  return [Math.log(new Set(chars).size), entropy(pairs) - entropy(counts),
    Math.log(spec.width / 12), spec.layers - 1, Math.log(spec.context / 12)]
}

export function mean(values) {
  if (!values.length) throw new Error('Empty sample.')
  return values.reduce((s, x) => s + x, 0) / values.length
}

export function previousBest(history) {
  // The historical grid is complete and paired. The incumbent is a single
  // global rate. No access to target outcomes is needed to choose it.
  const scores = rates.map(rate => mean(history.filter(r => r.rate === rate).map(r => r.gain)))
  return rates[scores.indexOf(Math.max(...scores))]
}

function distance(a, b) {
  return a.reduce((s, x, i) => s + (x - b[i]) ** 2, 0)
}

function tie(seed, index) {
  let z = Math.imul((seed ^ (index + 1)) >>> 0, 0x9e3779b1)
  z ^= z >>> 16
  z = Math.imul(z, 0x21f0aaad)
  return ((z ^ (z >>> 15)) >>> 0) / 4294967296
}

// Kernel regression on context and log learning rate. A non-improving trial
// contributes its actual signed gain AND a failure count. Shrink toward zero
// without observations. The bonus favours poorly sampled rates.
export function propose(method, features, seed, local, history) {
  if (!methods.includes(method)) throw new Error('Unknown policy.')
  if (method === 'fixed') return { rate: fixed }
  if (method === 'previous') return { rate: previousBest(history) }
  const prior = method === 'history' ? history : []
  const candidates = rates.filter(r => !local.some(o => o.rate === r))
  if (!candidates.length) throw new Error('All rates tested.')
  const ranks = candidates.map(rate => {
    let weight = 0, gain = 0, failures = 0
    function learn(row, w) {
      const kernel = Math.exp(-0.5 * (Math.log(rate / row.rate) / 0.7) ** 2)
      const evidence = w * kernel
      gain += evidence * row.gain
      failures += evidence * Number(!row.success)
      weight += evidence
    }
    for (const row of prior) learn(row, 0.35 * Math.exp(-distance(features, row.features)))
    for (const row of local) learn(row, 2)
    const estimate = (gain - 0.15 * failures) / (0.25 + weight)
    const bonus = 0.22 / Math.sqrt(weight + 0.25)
    return { rate, weight, failures, estimate, bonus,
      score: estimate + bonus + 0.000001 * tie(seed, rates.indexOf(rate)) }
  })
  ranks.sort((a, b) => b.score - a.score)
  return { rate: ranks[0].rate, ranks }
}

export function recommend(local) {
  if (!local.length) throw new Error('Run at least one trial.')
  return local.reduce((best, row) => row.gain > best.gain ? row : best).rate
}
