import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import { equations, clockTask } from '../docs/lab/clock.js'
import { firstSustained } from '../docs/engine/capability.js'

const { seeds, seen, tests, sources, runs } = JSON.parse(await readFile('results/clock.json'))
const files = ['research/clock-plan.md','research/clock.mjs','docs/lab/clock.js',
  ...['model','experiment','graph','branches','cpu','data','meters','capability'].map(s => 'docs/engine/' + s + '.js')]
assert.deepEqual(files,Object.keys(sources))
for (const path of files) assert.equal(createHash('sha256').update(await readFile(path)).digest('hex'),sources[path],path)
assert.deepEqual({seen,tests},equations())
assert.deepEqual(seeds,[42,151,167,181,193,227])
assert.deepEqual(runs.map(r=>r.seed),seeds)
const { texts } = clockTask()
for (const {prompt,answer} of [...tests,...seen]) {
  const [a,b] = [Number(prompt[0]),Number(prompt[2])]
  assert.equal(answer,String((a+b)%5))
  assert.equal(texts.train.includes(prompt),Math.min((5+a-b)%5,(5+b-a)%5) < 2)
}
let practiced = 0, withheld = 0, memorized = 0, delayed = 0, perfect = 0
for (const row of runs) for (const side of ['A','B']) {
  const r = row[side]
  assert.deepEqual(r.memorized,firstSustained(r.trace,'other',1))
  assert.deepEqual(r.solved,firstSustained(r.trace,'main',1))
  assert.deepEqual(r.trace.map(s=>s.step),Array.from({length:81},(_,j)=>j*8))
  const right = (offset,list) => list.filter((q,i)=>r.final[offset+i].top===q.answer).length
  assert.equal(r.trace.at(-1).other.correct,right(0,seen))
  assert.equal(r.trace.at(-1).main.correct,right(15,tests))
  assert.equal(r.solved,null)
  assert.ok(r.trace.every(t => t.main.correct <= 2))
  practiced += right(0,seen)
  withheld += right(15,tests)
  memorized += Number(!!r.memorized)
  delayed += Number(r.delayed)
  perfect += Number(right(0,seen)===15)
}
assert.deepEqual([practiced,withheld,memorized,delayed,perfect],[169,0,6,0,6])
console.log({practiced,withheld,memorized,delayed,perfect})
