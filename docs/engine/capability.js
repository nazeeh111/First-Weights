import { requireThat } from './data.js'

export function compileTests(engine, tests) {
  return tests.map(t => {
    const ids = engine.data.encode(t.prompt), target = engine.vocab.indexOf(t.answer)
    requireThat(target > 0 && ids.length > 0 && ids.length <= engine.spec.context && !ids.includes(0),
      'Check the challenge alphabet and context.')
    return { ...t, ids, target }
  })
}

export function scoreTests(engine, state, tests, mute = null, inspect = null) {
  let correct = 0, probability = 0, loss = 0
  for (const { ids, target } of tests) {
    const { probs, top, logits } = engine.forward(state, ids, mute)
    if (inspect) inspect(top,probs[target],target)
    probability += probs[target]
    correct += Number(top === target)
    const high = Math.max(...logits)
    loss += high - logits[target] + Math.log(logits.reduce((s, v) => s + Math.exp(v - high), 0))
  }
  return { correct, total: tests.length, probability: probability / tests.length, loss: loss / tests.length }
}

export function firstSustained(rows, field, fraction = 0.75, count = 3) {
  for (let i = 0; i + count <= rows.length; i++) {
    const group = rows.slice(i, i + count)
    if (group.every(row => row[field]?.correct >= fraction * row[field]?.total)) {
      return { step: group[0].step, confirmed: group.at(-1).step, previous: rows[i - 1]?.step ?? null }
    }
  }
  return null
}
