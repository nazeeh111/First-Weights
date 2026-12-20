import test from 'node:test'
import assert from 'node:assert/strict'
import { workspace } from '../docs/engine/cpu.js'
import { ignoredLabel, stream } from '../docs/engine/data.js'

// X and W share the trainable prefix. Two XW paths feed the same loss so
// the reverse pass must add both contributions into each input gradient.
function twoPaths(n, k, m) {
  const w = n*k, count = w + k*m, y = count
  const left = y+n, right = left+n*m, logits = right+n*m, losses = logits+n*m
  const linear = (name, z) => ({ name, args: [0, w, z, k, m, n] })
  const add = name => ({ name, args: [left, right, logits], work: n*m })
  return {
    n, x: 0, y, vocab: m, logits, losses, weights: { count }, size: losses+n,
    forward: [linear('matmul', left), linear('matmul', right), add('add')],
    loss: { name: 'loss', args: [logits, y, losses, m, n] },
    backward: [add('addBack'), ...[right, left].flatMap(z => [linear('leftBack', z), linear('rightBack', z)])]
  }
}

// Scalar reference with explicit rounding at the same tape boundaries.
function scalar(input, targets, n, k, m) {
  const Type = input.constructor, w = n*k
  const logits = new Type(n*m), grad = new Type(n*m), output = new Type(input.length)
  for (let r=0; r<n; r++) {
    for (let j=0; j<m; j++) {
      let sum = 0
      for (let i=0; i<k; i++) sum += input[r*k+i] * input[w+i*m+j]
      logits[r*m+j] = sum
      logits[r*m+j] *= 2
    }
    if (targets[r] === ignoredLabel) continue
    const row = logits.subarray(r*m, (r+1)*m)
    const max = Math.max(...row), exps = Array.from(row, v => Math.exp(v-max))
    const denominator = exps.reduce((a,b) => a+b, 0)
    grad.set(exps, r*m)
    for (let j=0; j<m; j++) grad[r*m+j] = (grad[r*m+j]/denominator - Number(j===targets[r]))/n
  }
  for (let pass=0; pass<2; pass++) {
    for (let r=0; r<n; r++) for (let i=0; i<k; i++) {
      let sum = 0
      for (let j=0; j<m; j++) sum += grad[r*m+j]*input[w+i*m+j]
      output[r*k+i] += sum
    }
    for (let i=0; i<k; i++) for (let j=0; j<m; j++) {
      let sum = 0
      for (let r=0; r<n; r++) sum += grad[r*m+j]*input[r*k+i]
      output[w+i*m+j] += sum
    }
  }
  return { logits, gradient: output }
}

for (const Type of [Float32Array, Float64Array]) {
  test(Type.name + ' forward and both matrix derivatives match scalar order with shared weights', () => {
    const rng = stream(391)
    for (const [n,k,m] of [[2,4,3],[3,5,4],[5,6,5],[4,7,6],[9,8,7],[1,9,8],[96,16,9],[8,64,255]]) {
      const plan = twoPaths(n,k,m), run = workspace(plan,Type)
      const targets = Uint16Array.from({length:n}, (_,r) => r===1 ? ignoredLabel : (r+2)%m)
      for (let repeat=0; repeat<2; repeat++) {
        const input = Type.from({length:plan.weights.count}, () => rng.next()*2-1)
        const expected = scalar(input,targets,n,k,m)
        const got = run(input,[],targets,true)
        assert.deepEqual(got.logits,expected.logits)
        assert.deepEqual(got.gradient,expected.gradient)
      }
    }
  })
}
