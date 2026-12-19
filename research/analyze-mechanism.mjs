import { verifySource } from './provenance.mjs'
import { readFile, writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import { stream } from '../docs/engine/data.js'
import { firstSustained } from '../docs/engine/capability.js'
import { mean } from '../docs/study/controller.js'
import { copyBanks, copying } from '../docs/lab/lessons.js'

const local = process.argv.includes('--local')
const folder = local ? 'work/mechanism' : 'results'
const raw = await readFile(folder + '/mechanism.json')
const { cases, bank, seeds, sources, key, device } = JSON.parse(raw)
const hash = data => createHash('sha256').update(data).digest('hex')
const files = ['research/mechanism-plan.md', 'research/mechanism.mjs', 'docs/lab/lessons.js',
  ...['branches','meters','microscope','capability','model','data','experiment','cpu','graph'].map(n => 'docs/engine/' + n + '.js')]
assert.deepEqual(Object.keys(sources), files)
for (const path of files) await verifySource(path,sources[path],!local)
assert.equal(key, hash(JSON.stringify({ sources, device })))
assert.deepEqual(seeds, [5,17,29,43,59,83,101,127])
assert.deepEqual(cases.map(c => c.seed), seeds)
assert.deepEqual(bank, copyBanks())
const { texts } = copying()
const full = [bank.screen, bank.calibration, bank.test].flat().flatMap(r => [r.prompt, r.alternate])
assert.equal(full.length, new Set(full).size)
for (const s of full) assert.ok(!texts.train.includes(s) && !texts.validation.includes(s))
for (const s of bank.seen) assert.ok(texts.train.includes(s.prompt))

function interval(arr) {
  assert.equal(arr.length, seeds.length)
  assert.ok(arr.every(Number.isFinite))
  const draw = stream(9231)
  const samples = Array.from({ length: 10000 }, () => mean(arr.map(() => arr[Math.floor(draw.next() * arr.length)])))
    .sort((a,b) => a - b)
  return { mean: mean(arr), low: samples[249], high: samples[9749], positive: arr.filter(x => x > 0).length }
}

function average(rows) {
  const fields = Object.keys(rows[0])
  return Object.fromEntries(fields.map(k => [k, mean(rows.map(r => r[k]))]))
}

function inspect(stage) {
  const { calibration: { selected, attention, byHead }, rows, state } = stage
  assert.ok(byHead.every(row => row.length === 48))
  assert.deepEqual(byHead.map(mean), attention)
  assert.equal(selected, Number(attention[1] > attention[0]))
  assert.equal(rows.length, 96)
  const stats = average(rows.map(({ original: o, donor, heads }, i) => {
    const target = bank.test[i]
    const { answer, foil } = target
    assert.notEqual(answer, foil)
    const h = heads[selected], other = heads[1 - selected]
    for (const p of [o, donor, h.patch, h.muted, other.patch, other.muted]) {
      assert.ok(Number.isFinite(p.margin) && p.p >= 0 && p.q >= 0 && p.p + p.q <= 1 + 1e-7)
      assert.ok(Math.abs(p.margin - Math.log(p.p / p.q)) < 1e-6)
    }
    return { accuracy: +(o.top === answer), donorAccuracy: +(donor.top === foil),
      originalFoil: +(o.top === foil), originalP: o.p, originalQ: o.q,
      selectedAttention: h.attention, otherAttention: other.attention,
      selectedMute: +(h.muted.top === answer), otherMute: +(other.muted.top === answer),
      selectedMuteDelta: h.muted.p - o.p, otherMuteDelta: other.muted.p - o.p,
      selectedFlip: +(o.top !== h.patch.top), otherFlip: +(o.top !== other.patch.top),
      selectedDonor: +(h.patch.top === foil), otherDonor: +(other.patch.top === foil),
      selectedP: h.patch.p, selectedQ: h.patch.q, otherP: other.patch.p, otherQ: other.patch.q,
      originalMargin: o.margin, selectedMargin: h.patch.margin, otherMargin: other.patch.margin,
      selectedVsOriginal: o.margin - h.patch.margin, otherVsOriginal: o.margin - other.patch.margin,
      difference: other.patch.margin - h.patch.margin,
      donorDifference: +(h.patch.top === foil) - +(other.patch.top === foil),
      muteContrast: +(other.muted.top === answer) - +(h.muted.top === answer)
    }
  }))
  return { state, selected: selected + 1, stats }
}

const study = cases.map(row => {
  const { copy, flags, conflict, seed } = row
  assert.equal(copy.fork.step, 128)
  for (const side of ['A','B']) {
    assert.equal(copy.endpoints[side].step, 640)
    for (const run of [copy, flags, conflict]) {
      const { points, onset } = run[side]
      assert.deepEqual(firstSustained(points, 'main'), onset)
      const every = run === copy ? 16 : 8
      assert.equal(points.length, (run === copy ? 640 : run === flags ? 336 : 240) / every + 1)
      for (const [i, point] of points.entries()) {
        assert.equal(point.step, i * every)
        for (const score of [point.main,point.other]) {
          assert.equal(score.total, run === copy ? 32 : 4)
          assert.ok(score.correct >= 0 && score.correct <= score.total && score.loss >= 0)
        }
      }
    }
  }
  const codes = experiment => {
    const at = (s, k) => experiment[s].points.at(-1)[k].correct / 4
    return { original: experiment.A.points.find(p => p.step === 112).main.correct / 4,
      oldA: at('A', 'main'), oldB: at('B', 'main'), newA: at('A', 'other'), newB: at('B', 'other'),
      oldContrast: at('A','main') - at('B','main'), newContrast: at('A','other') - at('B','other') }
  }
  const seen = s => copy[s].points.at(-1).other.correct / 32
  const held = s => copy[s].points.at(-1).main.correct / 32
  const A = inspect(copy.endpoints.A), B = inspect(copy.endpoints.B)
  return { seed, fork: inspect(copy.fork), A, B, flags: codes(flags), conflict: codes(conflict),
    onsetA: copy.A.onset, onsetB: copy.B.onset, first: copy.result.first && 128 + copy.result.first,
    scores: { seenA: seen('A'), seenB: seen('B'), heldA: held('A'), heldB: held('B'),
      gain: B.stats.accuracy - A.stats.accuracy, transfer: B.stats.difference - A.stats.difference,
      gapA: seen('A') - held('A'), gapB: seen('B') - held('B') } }
})
const aggregate = f => Object.fromEntries(Object.keys(f(study[0])).map(k => [k, interval(study.map(row => f(row)[k]))]))
const summary = { key, raw: hash(raw), device, seeds, bySeed: study,
  totalMs: cases.reduce((sum, r) => sum + r.copy.totalMs + r.flags.totalMs + r.conflict.totalMs, 0),
  summary: Object.fromEntries(['fork','A','B','scores','flags','conflict'].map(k =>
    [k, aggregate(row => row[k].stats || row[k])])) }
const columns = ['seed','stage','step','head','state', ...Object.keys(study[0].B.stats)]
const csv = [columns, ...study.flatMap(r => ['fork', 'A','B'].map(k =>
  [r.seed, k, k === 'fork' ? 128 : 640, r[k].selected, r[k].state, ...Object.values(r[k].stats)]))]
  .map(v => v.join(',')).join('\n') + '\n'
const outputs = [[folder + '/mechanism.csv',csv],
  [local ? folder + '/summary.json' : 'docs/runs/mechanism.json',JSON.stringify(summary, null, 2) + '\n']]
for (const [path, data] of outputs) {
  if (local || process.argv.includes('--record')) await writeFile(path, data)
  else assert.ok(data === await readFile(path, 'utf8'), 'Recompute ' + path)
}
console.table(study.map(({ seed, B, onsetB }) => ({ seed, head: B.selected, step: onsetB?.step,
  accuracy: B.stats.accuracy, patch: B.stats.selectedDonor, other: B.stats.otherDonor, effect: B.stats.difference })))
console.log('Primary margin contrast', summary.summary.B.difference)
console.log('All prompts, source hashes, controls, measured onsets and seed contrasts verified.')
