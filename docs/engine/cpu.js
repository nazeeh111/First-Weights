import { ignoredLabel } from './data.js'

// Four independent output channels reuse one input. Every dot product still
// accumulates from left to right in JS numbers and rounds only on publication.
// The two transposed products add to existing gradients. No copy of a
// transposed matrix is allocated. Strides are measured in elements.
function product(left, right, dst, x, w, z, rows, channels, inner, transpose = '') {
  const leftRow = transpose === 'left' ? 1 : inner
  const leftStep = transpose === 'left' ? rows : 1
  const rightCol = transpose === 'right' ? inner : 1
  const rightStep = transpose === 'right' ? 1 : channels
  for (let r = 0; r < rows; r++) {
    const a = x + r * leftRow, base = z + r * channels
    let j = 0
    for (; j + 3 < channels; j += 4) {
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0
      let i = a, q = w + j * rightCol
      for (let k = 0; k < inner; k++, i += leftStep, q += rightStep) {
        const v = left[i]
        s0 += v * right[q]
        s1 += v * right[q + rightCol]
        s2 += v * right[q + 2 * rightCol]
        s3 += v * right[q + 3 * rightCol]
      }
      const b = base + j
      if (transpose) {
        dst[b] += s0
        dst[b + 1] += s1
        dst[b + 2] += s2
        dst[b + 3] += s3
      } else {
        dst[b] = s0
        dst[b + 1] = s1
        dst[b + 2] = s2
        dst[b + 3] = s3
      }
    }
    // The vocabulary and hidden widths need not be divisible by four.
    for (; j < channels; j++) {
      let sum = 0
      const b = w + j * rightCol
      for (let i = 0; i < inner; i++) sum += left[a + i * leftStep] * right[b + i * rightStep]
      if (transpose) dst[base + j] += sum
      else dst[base + j] = sum
    }
  }
}

// Reverse-mode derivatives for each tape instruction. Accumulate every incoming path
// (in particular the identity path of a residual). Only the workspace is mutated.
function run(op, a, g, intervention) {
  const { name, work, args } = op
  switch (name) {
    case 'embed':
    case 'embedBack': {
      const [ids, token, position, out, d, time, n] = args
      for (let r = 0; r < n; r++) {
        const t = token + a[ids + r] * d, p = position + (r % time) * d
        const y = out + r * d
        if (name === 'embed') {
          for (let j = 0; j < d; j++) a[y + j] = a[t + j] + a[p + j]
        } else {
          for (let j = 0; j < d; j++) {
            g[t + j] += g[y + j]
            g[p + j] += g[y + j]
          }
        }
      }
      break
    }
    case 'matmul': {
      const [x, w, z, k, m, n] = args
      product(a, a, a, x, w, z, n, m, k)
      break
    }
    case 'leftBack': {
      const [x, w, z, k, m, n] = args
      // dX += dZ Wᵀ
      product(g, a, g, z, w, x, n, k, m, 'right')
      break
    }
    case 'rightBack': {
      const [x, w, z, k, m, n] = args
      // dW += Xᵀ dZ
      product(a, g, g, x, z, w, k, m, n, 'left')
      break
    }
    case 'rms':
    case 'rmsBack': {
      const [x, z, d] = args
      for (let r = 0; r < work; r++) {
        const b = x + r * d, c = z + r * d
        let sum = 0
        for (let j = 0; j < d; j++) sum += a[b + j] ** 2
        const scale = 1 / Math.sqrt(1e-5 + sum / d)
        if (name === 'rms') {
          for (let j = 0; j < d; j++) a[c + j] = a[b + j] * scale
        } else {
          let dot = 0
          for (let j = 0; j < d; j++) dot += g[c + j] * a[c + j]
          for (let j = 0; j < d; j++) g[b + j] += scale * (g[c + j] - a[c + j] * dot / d)
        }
      }
      break
    }
    case 'add': {
      const [x, y, z] = args
      for (let i = 0; i < work; i++) a[z + i] = a[x + i] + a[y + i]
      break
    }
    case 'addBack': {
      const [x, y, z] = args
      for (let i = 0; i < work; i++) {
        g[x + i] += g[z + i]
        g[y + i] += g[z + i]
      }
      break
    }
    case 'tanh': {
      const [x, z] = args
      for (let i = 0; i < work; i++) a[z + i] = Math.tanh(a[x + i])
      break
    }
    case 'tanhBack': {
      const [x, z] = args
      for (let i = 0; i < work; i++) g[x + i] += g[z + i] * (1 - a[z + i] ** 2)
      break
    }
    case 'attend':
    case 'attendBack': {
      const [q, k, v, z, p, d, heads, time, layer] = args
      const h = d / heads, scale = 1 / Math.sqrt(h)
      for (let bh = 0; bh < work; bh++) {
        const base = Math.floor(bh / heads) * time * d + (bh % heads) * h
        const mute = intervention?.layer === layer && intervention.head === bh % heads
        for (let t = 0; t < time; t++) {
          const row = base + t * d, at = p + (bh * time + t) * time
          if (name === 'attend') {
            let max = -Infinity, total = 0
            for (let s = 0; s <= t; s++) {
              let dot = 0
              for (let i = 0; i < h; i++) dot += a[q + row + i] * a[k + base + s * d + i]
              a[at + s] = dot * scale
              max = Math.max(max, a[at + s])
            }
            for (let s = 0; s <= t; s++) total += a[at + s] = Math.exp(a[at + s] - max)
            for (let s = 0; s <= t; s++) a[at + s] /= total
            for (let i = 0; i < h; i++) {
              let value = 0
              for (let s = 0; s <= t; s++) value += a[at + s] * a[v + base + s * d + i]
              a[z + row + i] = mute ? 0 : value
            }
          } else {
            // dS = P * (dP - sum(P * dP)), S = Q K^T / sqrt(h)
            let expected = 0
            for (let s = 0; s <= t; s++) {
              let dp = 0
              for (let i = 0; i < h; i++) {
                const dv = g[z + row + i]
                dp += dv * a[v + base + s * d + i]
                g[v + base + s * d + i] += a[at + s] * dv
              }
              g[at + s] = dp
              expected += dp * a[at + s]
            }
            for (let s = 0; s <= t; s++) {
              const ds = (g[at + s] - expected) * a[at + s] * scale
              for (let i = 0; i < h; i++) {
                g[q + row + i] += ds * a[k + base + s * d + i]
                g[k + base + s * d + i] += ds * a[q + row + i]
              }
            }
          }
        }
      }
      break
    }
    case 'loss': {
      const [z, y, losses, v, n] = args
      for (let r = 0; r < n; r++) {
        const dest = z + r * v, target = a[y + r]
        if (target === ignoredLabel) {
          g.fill(0, dest, dest + v)
          a[losses + r] = 0
          continue
        }
        let max = -Infinity, sum = 0
        for (let i = 0; i < v; i++) max = Math.max(max, a[dest + i])
        for (let i = 0; i < v; i++) sum += g[dest + i] = Math.exp(a[dest + i] - max)
        for (let i = 0; i < v; i++) g[dest + i] = (g[dest + i] / sum - Number(i === target)) / n
        a[losses + r] = Math.log(sum) + (max - a[dest + target])
      }
      break
    }
    default: throw new Error('Unknown operation ' + name)
  }
}

export function workspace(plan, ArrayType = Float32Array) {
  const a = new ArrayType(plan.size), g = new ArrayType(plan.size)
  const { n, vocab, logits, losses, weights } = plan
  // Returned views expire on the next call. Consumers copy all retained values.
  return function execute(w, input, targets = null, backward = false, intervention = null) {
    if (backward && intervention) throw new Error('Head interventions are inspection-only.')
    a.set(w)
    a.set(input, plan.x)
    if (targets) a.set(targets, plan.y)
    if (backward) g.fill(0)
    for (const op of plan.forward) run(op, a, g, intervention)
    let loss = null
    if (targets) {
      run(plan.loss, a, g)
      loss = 0
      for (let r = 0; r < n; r++) loss += a[losses + r] / n
      if (backward) for (const op of plan.backward) run(op, a, g)
    }
    return {
      a, loss, logits: a.subarray(logits, logits + n * vocab),
      gradient: backward ? g.subarray(0, weights.count) : null
    }
  }
}
