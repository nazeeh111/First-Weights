import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import { verifySource } from './provenance.mjs'
import { readFile, writeFile } from 'node:fs/promises'
import { copying, copyBanks, alphabet, expectedFor } from '../docs/lab/lessons.js'
import { stream } from '../docs/engine/data.js'
import { mean } from '../docs/study/controller.js'

const local = process.argv.includes('--local')
const folder = local ? 'work/controls' : 'results'
const raw = await readFile(folder + '/controls.json')
const { sources, key, device, seeds, tests, runs } = JSON.parse(raw)
const sha = value => createHash('sha256').update(value).digest('hex')
const files = ['research/control-plan.md','research/control.mjs','docs/lab/lessons.js','docs/study/controller.js',
  ...['microscope','model','data','branches','experiment','cpu','graph'].map(k => 'docs/engine/' + k + '.js')]
assert.deepEqual(Object.keys(sources), files)
for (const path of files) await verifySource(path,sources[path],!local)
assert.equal(sha(JSON.stringify({ sources, tests, device })), key)
assert.deepEqual(seeds,[7,31,53,79,103,113,137,149])
assert.deepEqual(runs.map(r => r.seed), seeds)
const old = copyBanks()
const used = new Set([...Object.values(old).flat().flatMap(t => [t.prompt,t.alternate]), 'BEACHBE','BECAHBE','BEAHCBE'])
const { texts } = copying()
assert.equal(tests.length, 96)
for (const { prompt, changed, control, answer, foil, source } of tests) {
  const original = [...prompt]
  for (const [s, expected] of [[prompt,answer],[changed,foil],[control,answer]]) {
    assert.ok(!used.has(s) && !texts.train.includes(s) && !texts.validation.includes(s))
    used.add(s)
    assert.equal(expectedFor('copy', s).answer, expected)
    assert.deepEqual([...s].sort(), [...prompt].sort())
    assert.equal(s.slice(-source), prompt.slice(-source))
  }
  const diff = s => original.map((v,i) => s[i] !== v ? i : -1).filter(i => i >= 0)
  assert.deepEqual(diff(changed), [source, source+1])
  assert.deepEqual(diff(control), [source+1, source+2])
}
for (const letter of alphabet) assert.equal(tests.filter(r => r.answer === letter).length, 12)

const results = []
const times = [0,128,256,384,512,640]
for (const { seed, selected, snapshots } of runs) {
  const [a,b] = snapshots.at(-1).headMeans
  assert.equal(selected, Number(b > a))
  assert.deepEqual(snapshots.map(s => s.step),times)
  for (const { step, hash, rows } of snapshots) {
    assert.equal(rows.length,tests.length)
    const metrics = rows.map(({ plain, changed, control, heads }, i) => {
      const { answer, foil } = tests[i]
      const h = heads[selected], z = heads[1 - selected]
      for (const v of [plain, changed, control, h.changed, h.control, z.changed, z.control]) {
        assert.ok(v.p + v.q < 1 + 1e-6 && Math.abs(Math.log(v.p/v.q) - v.margin) < 1e-6)
      }
      const shift = head => head.control.margin - head.changed.margin
      return { accuracy:+(plain.top === answer), donorAccuracy:+(changed.top === foil),
        controlAccuracy:+(control.top === answer), answerProbability:plain.p, foilProbability:plain.q,
        attention:h.attention, otherAttention:z.attention,
        changedAnswer:+(h.changed.top === foil), controlFoil:+(h.control.top === foil),
        otherChangedAnswer:+(z.changed.top === foil), otherControlFoil:+(z.control.top === foil),
        keepsAnswer:+(h.control.top === answer), otherKeepsAnswer:+(z.control.top === answer),
        changedP:Math.abs(h.changed.p - plain.p), controlP:Math.abs(h.control.p - plain.p),
        otherChangedP:Math.abs(z.changed.p - plain.p), otherControlP:Math.abs(z.control.p - plain.p),
        selectedShift:shift(h), otherShift:shift(z), effect:shift(h)-shift(z) }
    })
    const record = Object.fromEntries(Object.keys(metrics[0]).map(k => [k, mean(metrics.map(m => m[k]))]))
    // Accuracy after patching includes both retained answers and newly
    // corrected mistakes. Distinguish these counts within each seed first.
    const initial = rows.filter((r, i) => r.plain.top === tests[i].answer).length
    const counts = {}
    for (const [name,head] of [['selected',selected],['other',1-selected]]) {
      let retained = 0, corrected = 0
      for (const [i,r] of rows.entries()) {
        if (r.heads[head].control.top !== tests[i].answer) continue
        if (r.plain.top === tests[i].answer) retained++
        else corrected++
      }
      counts[name + 'Retained'] = retained
      counts[name + 'Lost'] = initial - retained
      counts[name + 'Corrected'] = corrected
      counts[name + 'StillWrong'] = tests.length - initial - corrected
      assert.equal((retained + corrected) / tests.length, name === 'selected' ? record.keepsAnswer : record.otherKeepsAnswer)
    }
    results.push({ seed, step, head:selected+1, hash, ...record, initial, ...counts })
  }
}

// Use the same resampled seed vectors at every measurement time.
const draw = stream(35101)
const samples = Array.from({length:10000}, () => seeds.map(() => Math.floor(draw.next()*seeds.length)))
const curves = times.map(step => {
  const group = results.filter(r => r.step === step)
  const central = Object.fromEntries(Object.keys(group[0]).slice(4).map(k => [k,mean(group.map(r => r[k]))]))
  const interval = samples.map(ids => mean(ids.map(i => group[i].effect))).sort((a,b) => a - b)
  return { step, ...central, low:interval[249], high:interval[9749], positive:group.filter(r => r.effect > 0).length }
})
const final = results.filter(r => r.step === 640)
const retention = Object.fromEntries(['selected','other'].map(name => {
  const sum = column => final.reduce((s,row) => s + row[column],0)
  return [name, { initial:sum('initial'), retained:sum(name+'Retained'), lost:sum(name+'Lost'),
    corrected:sum(name+'Corrected'), stillWrong:sum(name+'StillWrong'),
    mean:mean(final.map(row => row[name+'Retained'] / row.initial)) }]
}))
const report = { retention, key, raw:sha(raw), device, seeds, curves, final, totalMs:runs.reduce((s,r) => s+r.totalMs,0),
  analysisMs:runs.reduce((s,r) => s+r.analysisMs,0) }
const csv = [Object.keys(results[0]), ...results.map(r => Object.values(r))].map(r => r.join(',')).join('\n') + '\n'
for (const [path, text] of [[folder + '/controls.csv',csv],[local ? folder + '/summary.json' : 'docs/runs/controls.json',JSON.stringify(report,null,2)+'\n']]) {
  if (process.argv.includes('--record') || local) await writeFile(path,text)
  else assert.ok(await readFile(path,'utf8') === text, 'Control output drifted at ' + path)
}
console.log('Checked 96 distinct matched triples, 8 seeds and 6 checkpoints', report.raw)
console.table(curves.map(({step, effect,low,high,positive,accuracy}) => ({step,effect,low,high,positive,accuracy})))
console.log(curves.at(-1))
console.log(final.map(r=>[r.seed,r.head,r.effect]))
