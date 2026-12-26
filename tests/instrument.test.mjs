import assert from 'node:assert/strict'
import test from 'node:test'
import { readFile } from 'node:fs/promises'
import { stories } from '../docs/runs/frames.js'
import { recipe } from '../docs/lab/lessons.js'
import { filmView, copyChapter, lens, movieFor, stageBody } from '../docs/lab/stage.js'
import { route, permalink, interventionFor } from '../docs/lab/guided.js'
import { inspector, viewer, header } from '../docs/lab/view.js'
import { inspect } from '../docs/lab/instrument.js'
import { recover } from '../docs/engine/archive.js'
import { Laboratory } from '../docs/engine/branches.js'
import { attachReadings, measurementHistory, measureState, measureCurrent } from '../docs/engine/meters.js'
import { save } from '../docs/engine/archive.js'

function summary(exp, key) {
  return { lesson: key, timeline: exp.timeline(), config: exp.config, active: exp.active, readings: measurementHistory(exp,true),
    vocab: exp.engine.vocab, params: exp.engine.plan.weights.count, tensors: exp.engine.plan.weights.tensors, pairs: exp.pairs.map(p => ({ ...p, base:p.A.rows[0].step })),
    source: 'recorded', backend: 'cpu' }
}

test('opening conceals the outcome and renders all measured public frames', () => {
  for (const key of ['copy','flags','conflict']) {
    const m = movieFor(key), l = lens(m.config.spec)
    assert.match(header('lab', null, false, true, m), /Reproduce live/)
    const start = filmView(m, l, 'main')
    assert.equal(m.frames[m.index].step, 0)
    assert.match(start, /guessB/)
    assert.doesNotMatch(start, /learned faster|Branch B kept|B copies/)
    m.hidden = false
    for (const [i, frame] of m.frames.entries()) {
      m.index = i
      const html = filmView(m, l, 'main')
      assert.doesNotMatch(html, /NaN|undefined/)
      assert.ok(html.includes('id="step">' + frame.step + '<'))
    }
  }
})

test('Guided playback includes the real boundaries and waits for confirmation',()=>{
  const m=movieFor('copy')
  assert.equal(copyChapter(m),null)
  m.hidden=false
  function chapter(n){
    m.index=m.frames.findIndex(f=>f.step===n)
    assert.ok(m.index>=0,'Missing sample '+n)
    const frame=m.frames[m.index]
    for(const [side,record] of [['A',frame.a],['B',frame.b??frame.a]]){
      assert.deepEqual([record.top,record.probs[m.trail.target]],m.trail[side][n])
    }
    return copyChapter(m)
  }
  assert.notEqual(chapter(136).heading,'The first disagreement')
  assert.match(chapter(137).message,/A picks B\. B picks H/)
  assert.ok(chapter(145).hold===0&&chapter(146).hold>0)
  assert.notEqual(chapter(432).heading,'Copying holds up')
  assert.match(chapter(464).message,/Since 432/)
  assert.equal(m.trail.B.findIndex(([k],step)=>step>m.config.warmup&&k===m.trail.target),146)
})

test('public links have bounded coordinates and cannot contain user text', () => {
  const l = lens(recipe('copy').spec)
  const edit = interventionFor(l, 'swap')
  assert.deepEqual(route(permalink('copy', 640, l, edit)), { key: 'copy', step: 640, layer: 1, head: 0, side: 'B', effect: 'swap' })
  assert.equal(permalink('copy', 640, l, { ...edit, donor: 'SECRET' }), '#copy/640/B/2/1/view')
  for (const hash of ['#screen', '#lab', '', '#copy/641/B/2/1/view', '#sky/10/A/2/1/view', '#flags/10/A/2/1/swap', '#__proto__', '#copy/2/A/1/2/mute?secret']) {
    assert.ok(!('step' in route(hash)))
    assert.equal(route(hash, null), null)
  }
})

test('every inspector consumes a real step and controls restore the same checkpoint', async () => {
  const key = 'copy', m = movieFor(key), { spec, prompt } = m.config, l = lens(spec)
  const { exp } = await recover(await readFile('docs/runs/copy.json', 'utf8'), null, { pinned: stories.copy.digest })
  attachReadings(exp, stories.copy.readings)
  const data = summary(exp, key)
  const pos = data.timeline.end
  assert.deepEqual(data.readings, stories.copy.readings)
  assert.match(viewer(data, false, pos, 'loss', false, false, l, 'main'), /First disagreement/)
  for (const tab of ['tokens', 'attention', 'update', 'changes', 'examples', 'tests', 'generate']) {
    const options = { at: pos, tab, prompt, ...l }
    const items = await inspect(exp, options)
    const html = inspector(data, items, { pos, tab, prompt, lens: l })
    assert.doesNotMatch(html, /NaN|undefined/)
    assert.match(html, /step 640/)
    assert.match(stageBody(data, pos, l, items, prompt, null, false), /84\.2%/)
    assert.equal(data.vocab[items.B.before.top], 'A')
  }
  const options = { at: pos, tab: 'tokens', prompt, ...l }
  const reference = await inspect(exp, options)
  for (const mode of ['mute', 'swap']) {
    const intervention = interventionFor(l, mode)
    const items = await inspect(exp, { ...options, intervention })
    assert.ok(!items.A.after)
    assert.equal(data.vocab[items.B.after.top], 'C')
    const rendered = stageBody(data, pos, l, items, prompt, intervention, false)
    assert.match(rendered, /class="was">A</)
    assert.match(rendered, /<bdi>C<\/bdi>/)
    assert.ok(rendered.includes(mode === 'swap' ? '84.2% → 0.8%' : '84.2% → 4.9%'))
    assert.match(inspector(data, items, { pos, tab: 'tokens', prompt, lens: l, intervention }), /Checkpoint|checkpoints/)
    assert.deepEqual(await inspect(exp, options), reference)
  }
  const before = await inspect(exp, { ...options, at: 8 })
  const after = await inspect(exp, { ...options, at: 9 })
  assert.equal(before.A.before.top, before.B.before.top)
  assert.notEqual(after.A.before.top, after.B.before.top)
})

test('challenge samples survive short non-aligned forks and a full import', async () => {
  const exp = new Laboratory({ ...recipe('sky'), warmup: 2, updates: 5, tests: [{ prompt: 'sky is ', answer: 'b' }] })
  measureCurrent(exp)
  while (!exp.done) { await exp.advance(); measureCurrent(exp) }
  await exp.fork('B', 3, { ...exp.config, updates: 7 })
  measureCurrent(exp)
  while (!exp.done) { await exp.advance(); measureCurrent(exp) }
  const read = measurementHistory(exp)
  assert.equal(read.A.points.at(-1).step, 12)
  const restored = await recover(await save(exp), null, { onState: measureState })
  assert.deepEqual(measurementHistory(restored.exp), read)
})

test('bookmarks check out-of-range edits before a private view can replace the session', async () => {
  const { sha256 } = await import('../docs/engine/archive.js')
  const c = { ...recipe('sky'), privateText: true, updates: 3, warmup: 1 }
  const exp = new Laboratory(c)
  while (!exp.done) await exp.advance()
  const l = lens(c.spec)
  const view = { at: 2, prompt: 'sun', tab: 'attention', lens: l, intervention: {
    kind:'activation', side:'B', layer:0, head:1, stage:'mlp', channel:2, position:1, donor:'sky'
  } }
  const original = await inspect(exp, { ...view, ...l })
  const text = await save(exp, null, view)
  const restored = await recover(text)
  assert.deepEqual(restored.view, view)
  assert.deepEqual(await inspect(restored.exp, { ...restored.view, ...restored.view.lens }), original)
  assert.deepEqual(JSON.parse(await save(restored.exp)).body.pairs, JSON.parse(text).body.pairs)
  for (const modify of [v => v.at = 4, v => v.tab = '<script>', v => v.lens.side = 'C',
    v => v.lens.position = 3, v => v.intervention.channel = 32, v => v.intervention.donor = 'unknown']) {
    const bad = JSON.parse(text)
    modify(bad.body.view)
    bad.digest = await sha256(JSON.stringify(bad.body))
    await assert.rejects(recover(JSON.stringify(bad)))
  }
})

test('clock sums separate both orders, score every answer and retain their split through save and restore', async () => {
  const { equations, clockTask, measureChallenge, observeChallenge } = await import('../docs/lab/clock.js')
  const c = { ...clockTask(), warmup: 2, updates: 7 }
  const { seen, tests } = equations()
  assert.equal(tests.length,10)
  assert.equal(seen.length,15)
  for (const t of tests) {
    assert.ok(!c.texts.train.includes(t.prompt))
    assert.ok(!c.texts.train.includes(t.prompt[2] + '+' + t.prompt[0] + '='))
  }
  const exp = new Laboratory(c)
  measureChallenge(exp)
  while (!exp.done) { await exp.advance(); measureChallenge(exp) }
  const { exp: again } = await recover(await save(exp),null,{ onState:observeChallenge })
  const scores = measurementHistory(again)
  assert.deepEqual(scores,measurementHistory(exp))
  assert.equal(scores.id,'clock')
  const l = lens(c.spec)
  const items = await inspect(again, { ...l, at:7, prompt:c.prompt, tab:'tests' })
  assert.equal(items.A.tests.main.length,10)
  assert.equal(items.B.tests.other.length,15)
  const value = summary(again,null)
  const html = viewer(value,false,7,'main',false,false,l,'main')
  assert.match(html,/Practiced sums/)
  assert.match(html,/15 practiced and [0-9]+\/10 unseen sums/)
  assert.doesNotMatch(html,/NaN|undefined/)
  const altered = new Laboratory({ ...c,tests:[...tests.slice(1),seen[0]] })
  measureChallenge(altered)
  assert.equal(measurementHistory(altered).label,'Your challenges')
})

test('the worksheet uses the same temperature normalization and stable loss as the model', async () => {
  const { scoreMath } = await import('../docs/lab/softmax.js')
  const exp = new Laboratory(recipe('sky'))
  const p = exp.engine.probe(exp.engine.start(), exp.config.prompt)
  for (const target of [p.top,0,1]) {
    const r = scoreMath(p.logits,target,1)
    assert.deepEqual(r.probs,p.probs)
    assert.ok(Math.abs(r.numerator/r.denominator-p.probs[target])<1e-12)
    assert.ok(Math.abs(r.loss+Math.log(p.probs[target]))<1e-10)
  }
  assert.ok(scoreMath(p.logits,p.top,.2).probs[p.top] > p.probs[p.top])
  assert.equal(scoreMath([1000,-1000],1,.1).loss,20000)
})
