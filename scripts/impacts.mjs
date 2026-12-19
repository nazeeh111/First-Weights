import { readFile, writeFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
import { recover } from '../docs/engine/archive.js'
import { fingerprint } from '../docs/engine/experiment.js'
import { donorTest, donors } from '../docs/lab/donor.js'
import { stories } from '../docs/runs/frames.js'

const { digest, frames, config, score } = stories.copy
const { exp } = await recover(await readFile('docs/runs/copy.json','utf8'), null, { pinned: digest })
for (const text of Object.values(donors)) {
  assert.ok(!exp.config.texts.train.includes(text) && !exp.config.texts.validation.includes(text))
}
const selected = new Set([...frames.map(f => f.step), config.warmup + score.first, config.warmup + score.first - 1])
const sequence = []
for (const step of [...selected].sort((x,y) => x - y)) {
  const item = { step }
  for (const side of step > config.warmup ? ['A','B'] : ['A']) {
    const state = await exp.seek(side, step - config.warmup)
    const start = fingerprint(state)
    item[side] = []
    for (let layer = 0; layer < 2; layer++) for (let head = 0; head < 2; head++) {
      const effect = donorTest(exp.engine, state, layer, head)
      item[side].push(Object.fromEntries(Object.entries(effect).map(([k, v]) => [k, Number(v.a.toFixed(10))])))
      if (step === 640 && layer === 1 && head === 0) console.log(side, effect)
    }
    assert.equal(fingerprint(state), start)
  }
  sequence.push(item)
}
const js = '// P(A) on BEACHBE, rounded to ten decimal places for plotting. See scripts/impacts.mjs.\n' +
  'export const impacts = ' + JSON.stringify({ digest, sequence }) + '\n'
const path = 'docs/runs/impacts.js'
if (process.argv.includes('--record')) await writeFile(path, js)
else assert.ok(js === await readFile(path,'utf8'), 'Impact trajectories changed.')
console.log('Verified',sequence.length,'matched intervention samples across all four heads.')
