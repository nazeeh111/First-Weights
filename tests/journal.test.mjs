import test from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { journal, restoreJournal } from '../docs/study/journal.js'
import { describe, propose } from '../docs/study/controller.js'
import { trialSeed } from '../docs/study/tasks.js'
import { trial } from '../docs/study/trial.js'
import { example } from '../docs/lab/example.js'
import { sha256 } from '../docs/engine/archive.js'

test('partial search resumes the same proposal and can transfer observations without exporting the corpus', async () => {
  const source = JSON.parse(await readFile('docs/runs/history.json', 'utf8'))
  const config = example()
  config.texts.train += ' DO_NOT_EXPORT'
  const { spec, texts } = config
  const features = describe(texts.train, spec)
  const prior = [source[2]]
  const choice = propose('history', features, spec.seed, [], [...source, ...prior])
  const row = await trial({ spec, texts, seed: trialSeed(spec.seed, 0), steps: 3, rate: choice.rate })
  const local = [{ ...row, features, decisionMs: 2, ranks: choice.ranks }]
  const options = { method: 'history', backend: 'cpu', rounds: 3, steps: 3 }
  const text = await journal(config, { prior, local, options })
  assert.ok(!text.includes('DO_NOT_EXPORT') && !text.includes(config.prompt))
  const resumed = await restoreJournal(text, config, source)
  assert.deepEqual(resumed.local, local)
  const next = state => propose('history', features, spec.seed, state.local, [...source, ...state.prior])
  assert.deepEqual(next(resumed), next({ local, prior }))
  await assert.rejects(restoreJournal(text, example(), source), /original experiment/)
  const learned = await restoreJournal(text, example(), source, true)
  assert.equal(learned.local[0].gain, row.gain)
  const changed = JSON.parse(text)
  changed.body.local[0].gain++
  await assert.rejects(restoreJournal(JSON.stringify(changed), config, source), /checksum/)
  changed.digest = await sha256(JSON.stringify(changed.body))
  await assert.rejects(restoreJournal(JSON.stringify(changed), config, source))
})
