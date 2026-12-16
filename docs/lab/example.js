// Original miniature corpus. Parallel phrases give a small model something to
// learn quickly, while noun–colour associations need more than the previous letter.
export function example() {
  const subjects = ['sky', 'sea', 'sun', 'oak', 'fox', 'owl', 'ash', 'ice']
  const colors = ['blue', 'blue', 'gold', 'green', 'red', 'brown', 'grey', 'white']
  const scene = ['at dawn', 'at dusk', 'in light', 'in fog', 'at noon', 'in rain', 'in snow', 'at night']
  const lines = (begin, end) => {
    const out = []
    for (let j = begin; j < end; j++) for (let i = 0; i < subjects.length; i++) {
      const id = (i * 5 + j * 3) % subjects.length
      out.push('the ' + subjects[id] + ' is ' + colors[id] + ' ' + scene[(id + j) % scene.length] + '.')
    }
    return out.join('\n') + '\n'
  }
  return {
    title: 'The color of the sky',
    spec: { seed: 42, width: 16, layers: 1, heads: 2, context: 16, batch: 4 },
    texts: { train: lines(0, 6), validation: lines(6, 8) },
    prompt: 'the sky is ', warmup: 24, initialRate: 0.01, rateA: 0.002, rateB: 0.016,
    updates: 72, privateText: false
  }
}
