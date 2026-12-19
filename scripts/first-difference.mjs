import { readFile, writeFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
import { recover } from '../docs/engine/archive.js'
import { comparison, fingerprint, sides } from '../docs/engine/experiment.js'
import { exchangeRate } from '../docs/engine/intervene.js'
import { combinations, groupNames, intervene } from '../docs/engine/microscope.js'
import { stories } from '../docs/runs/frames.js'
import { donorTest } from '../docs/lab/donor.js'

const { exp, digest } = await recover(await readFile('docs/runs/copy.json','utf8'),null,{pinned:stories.copy.digest})
const { engine, pair } = exp
const at = comparison(pair).first
assert.equal(exp.config.warmup + at, 137)
const probe = state => engine.probe(state,pair.prompt)
const pick = p => ({top:engine.vocab[p.top],probability:p.probs[p.top],
  pA:p.probs[engine.vocab.indexOf('A')],pB:p.probs[engine.vocab.indexOf('B')],pH:p.probs[engine.vocab.indexOf('H')]})
const report = { digest,prompt:pair.prompt,step:pair.A.rows[at].step,groups:groupNames }
for (const side of sides) {
  const before = await exp.seek(side,at-1)
  const after = await exp.seek(side,at)
  const original = fingerprint(after)
  const row = pair[side].rows[at]
  const { largest,offsets } = row.update
  const previous = pick(probe(before))
  const next = pick(probe(after))
  const exchange = pick(await exchangeRate(exp,side,at,pair.prompt))
  const revertBiggest = pick(intervene(engine,after,pair.prompt,{kind:'weight',index:largest.index,value:largest.before}))
  const masks = combinations(engine,before,after,pair.prompt,engine.vocab.indexOf('A'))
  const mutes = []
  for (let layer=0;layer<2;layer++) for (let head=0;head<2;head++) {
    mutes.push({ layer:layer+1,head:head+1, ...pick(intervene(engine,after,pair.prompt,{ kind:'head',layer,head })) })
  }
  const end = donorTest(engine,await exp.seek(side,pair.limit),1,0)
  const greedy = pair[side].rows.filter(r => engine.vocab[r.top] === 'A').map(r => r.step)
  report[side] = { previous,next,exchange,largest,revertBiggest,mutes,offsets,masks,end,
    firstCorrectPostFork:greedy[0],totalCorrectAfterFork:greedy.length }
  assert.equal(fingerprint(after),original)
  console.log(side, { previous,next,exchange,revertBiggest,mutes:mutes.map(p=>p.top),minimal:masks.minimal,
    contributions:masks.contributions.map(t=>t.phi),firstCorrect:greedy[0] })
}
assert.equal(report.A.previous.top,report.B.previous.top)
assert.notEqual(report.A.next.top,report.B.next.top)
assert.deepEqual(report.A.offsets,report.B.offsets)
const path = 'results/step-137.json'
const json = JSON.stringify(report,null,2)+'\n'
if(process.argv.includes('--record')) await writeFile(path,json)
else assert.deepEqual(JSON.parse(await readFile(path,'utf8')),report)
