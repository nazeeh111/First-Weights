import { stream } from '../engine/data.js'
import { compileTests } from '../engine/capability.js'
import { meter, measureState, measureCurrent } from '../engine/meters.js'

// The unseen set is closed under exchange of operands. Every answer occurs
// equally often within each split. Test prompts never occur in the train text.
export function equations() {
  const seen = [], tests = []
  for (let a = 0; a < 5; a++) for (let b = 0; b < 5; b++) {
    const row = { prompt: a + '+' + b + '=', answer:String((a + b) % 5) }
    const distance = (5 + a - b) % 5
    ;(distance === 2 || distance === 3 ? tests : seen).push(row)
  }
  return { seen, tests }
}

function blocks(rows, seed) {
  const random = stream(seed)
  const text = []
  for (let round = 0; round < 64; round++) {
    const block = rows.slice()
    while (block.length) {
      const [r] = block.splice(Math.floor(random.next() * block.length), 1)
      text.push(r.prompt + r.answer + '|')
    }
  }
  return text.join('')
}

export function clockTask(seed = 42) {
  const { seen, tests } = equations()
  return { title:'Five-hour clock', spec:{ seed, context:8, width:16, heads:2, layers:2, batch:8 },
    texts:{train:blocks(seen,701), validation:blocks(tests,733)}, tests, prompt:'2+4=',
    initialRate:0.006, warmup:128, rateA:0.002, rateB:0.008, updates:512, privateText:false }
}

// Decorate the challenge meter only when the texts and tests identify this
// public task exactly. An edited task becomes a normal custom challenge.
const configured = new WeakSet()
export function configureChallenges(exp) {
  if (configured.has(exp)) return
  configured.add(exp)
  if (!exp.config.tests || exp.config.tests.length !== 10) return
  const task = clockTask()
  const { texts,tests } = exp.config
  if (texts.train !== task.texts.train || texts.validation !== task.texts.validation ||
    JSON.stringify(tests) !== JSON.stringify(task.tests)) return
  const m = meter(exp)
  Object.assign(m, { id:'clock',label:'Unseen sums',other:'Practiced sums',
    contrast:compileTests(exp.engine,equations().seen) })
}

export function observeChallenge(exp, track, i, state) {
  configureChallenges(exp)
  measureState(exp, track, i, state)
}

export function measureChallenge(exp) {
  configureChallenges(exp)
  measureCurrent(exp)
}
