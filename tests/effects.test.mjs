import assert from 'node:assert/strict'
import test from 'node:test'
import { Experiment, lastState } from '../docs/engine/experiment.js'
import { exchangeRate } from '../docs/engine/intervene.js'
import { example } from '../docs/lab/example.js'

test('switching just the rate on the first update exactly recovers the other prediction', async () => {
  const exp = new Experiment({ ...example(), warmup: 0 })
  await exp.advance()
  for (const side of ['A', 'B']) {
    const original = structuredClone(exp.pair)
    const other = exp.pair[side === 'A' ? 'B' : 'A']
    const effect = await exchangeRate(exp, side, 1, exp.pair.prompt)
    assert.deepEqual(effect, exp.engine.probe(lastState(other), exp.pair.prompt))
    assert.deepEqual(exp.pair, original)
    await assert.rejects(exchangeRate(exp, side, 0, exp.pair.prompt))
  }
})
