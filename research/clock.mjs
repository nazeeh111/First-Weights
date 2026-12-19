import assert from 'node:assert/strict'
import { readFile, writeFile, mkdir } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { Laboratory } from '../docs/engine/branches.js'
import { measurementHistory } from '../docs/engine/meters.js'
import { firstSustained } from '../docs/engine/capability.js'
import { clockTask, equations, measureChallenge } from '../docs/lab/clock.js'
import { comparison, lastState, fingerprint } from '../docs/engine/experiment.js'

const seeds = [42,151,167,181,193,227]
const { seen, tests } = equations()
const data = clockTask().texts
assert.equal(seen.length,15)
assert.equal(tests.length,10)
for (const row of tests) {
  assert.ok(!data.train.includes(row.prompt) && data.validation.includes(row.prompt + row.answer))
  assert.ok(tests.some(t => t.prompt === row.prompt[2] + '+' + row.prompt[0] + '='))
}
for (const row of seen) assert.ok(data.train.includes(row.prompt + row.answer))
for (let i = 0; i < 5; i++) for (const set of [seen, tests]) {
  assert.equal(set.filter(t => t.answer === String(i)).length, set.length / 5)
}

const sources = {}
for (const path of ['research/clock-plan.md','research/clock.mjs','docs/lab/clock.js',
  ...['model','experiment','graph','branches','cpu','data','meters','capability'].map(s => 'docs/engine/' + s + '.js')]) {
  sources[path] = createHash('sha256').update(await readFile(path)).digest('hex')
}
const runs = []
for (const seed of seeds) {
  const exp = new Laboratory(clockTask(seed))
  measureChallenge(exp)
  while (!exp.done) {
    await exp.advance()
    measureChallenge(exp)
  }
  const record = {seed,comparison:comparison(exp.pair)}
  const history = measurementHistory(exp)
  for (const s of ['A','B']) {
    const state = lastState(exp.pair[s])
    const trace = history[s].points
    const memorized = firstSustained(trace,'other',1)
    const solved = firstSustained(trace,'main',1)
    const delayed = !!(memorized && solved && solved.step >= memorized.step + 80 &&
      trace.filter(p => p.step >= solved.step && p.step <= solved.confirmed).every(p => p.other.correct === 15))
    const final = [...seen,...tests].map(({prompt}) => {
      const p = exp.engine.probe(state,prompt)
      return { top:exp.engine.vocab[p.top], probability:p.probs[p.top] }
    })
    record[s] = { hash:fingerprint(state),memorized,solved,delayed,trace,final }
    console.log(seed,s,memorized?.step,solved?.step,delayed,trace.at(-1).other.correct,trace.at(-1).main.correct)
  }
  runs.push(record)
}
const out = process.argv.includes('--record') ? 'results' : 'work'
await mkdir(out,{recursive:true})
await writeFile(out + '/clock.json',JSON.stringify({ sources,seeds,seen,tests,runs }) + '\n')
