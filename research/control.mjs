import { mkdir, readFile, writeFile, rename } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import os from 'node:os'
import { copying, copyBanks, alphabet } from '../docs/lab/lessons.js'
import { stream } from '../docs/engine/data.js'
import { Engine, copyState } from '../docs/engine/model.js'
import { fingerprint } from '../docs/engine/experiment.js'
import { intervene } from '../docs/engine/microscope.js'
import { mean } from '../docs/study/controller.js'

const seeds = [7,31,53,79,103,113,137,149]
const hash = s => createHash('sha256').update(s).digest('hex')
const files = ['research/control-plan.md','research/control.mjs','docs/lab/lessons.js','docs/study/controller.js',
  ...['microscope','model','data','branches','experiment','cpu','graph'].map(k => 'docs/engine/' + k + '.js')]
const sources = Object.fromEntries(await Promise.all(files.map(async path => [path,hash(await readFile(path))])))
const device = { cpu:os.cpus()[0]?.model,node:process.version,arch:os.arch(),system:os.platform(),release:os.release() }
const bank = copyBanks()
function triples() {
  const { texts } = copying()
  const exclude = new Set(['BEACHBE','BECAHBE','BEAHCBE'])
  for (const cases of Object.values(bank)) for (const { prompt, alternate } of cases) {
    exclude.add(prompt)
    exclude.add(alternate)
  }
  const random = stream(773913)
  const pick = n => Math.floor(random.next() * n)
  return Array.from({ length: 96 }, (_, j) => {
    const n = 5 + Math.floor(j / 8) % 2
    for (let attempt = 0; attempt < 10000; attempt++) {
      const letters = [...alphabet]
      const word = Array.from({ length: n }, () => letters.splice(pick(letters.length),1)[0])
      const source = 1 + pick(n - 3)
      if (word[source] !== alphabet[j % 8]) continue
      const swap = index => {
        const text = [...word]
        if (index != null) [text[index],text[index + 1]] = [word[index + 1],word[index]]
        return text.join('') + word.slice(0,source).join('')
      }
      const group = [swap(null),swap(source),swap(source + 1)]
      if (group.some(p => exclude.has(p) || texts.train.includes(p) || texts.validation.includes(p))) continue
      group.forEach(p => exclude.add(p))
      const [prompt, changed, control] = group
      return { prompt, changed, control, source, answer:word[source], foil:word[source + 1] }
    }
    throw Error('Cannot construct matched probes')
  })
}
const tests = triples()
const key = hash(JSON.stringify({ sources, tests, device }))
const dir = 'work/controls/' + key
const out = process.argv.includes('--record') ? 'results' : 'work/controls'
await mkdir(dir, { recursive:true })
await mkdir(out, { recursive:true })

function probe(engine, state) {
  const original = copyState(state)
  const headMeans = [0,1].map(head => mean(bank.calibration.map(({ prompt,source }) =>
    engine.probe(state,prompt).attention[1][head][source])))
  const rows = tests.map(({ prompt,changed,control,source,answer,foil }) => {
    const ia = engine.vocab.indexOf(answer), ib = engine.vocab.indexOf(foil)
    const plain = engine.probe(state,prompt)
    const read = p => ({ top: engine.vocab[p.top], p:p.probs[ia], q:p.probs[ib], margin:p.logits[ia] - p.logits[ib] })
    const heads = [0,1].map(head => {
      const patch = donor => intervene(engine,state,prompt,{kind:'activation',stage:'head',layer:1,head,donor})
      assert.deepEqual(patch(prompt).probs,plain.probs)
      return { attention:plain.attention[1][head][source], changed:read(patch(changed)), control:read(patch(control)) }
    })
    return { plain:read(plain), changed:read(engine.probe(state,changed)), control:read(engine.probe(state,control)), heads }
  })
  assert.deepEqual(state,original)
  return { step:state.step, hash:fingerprint(state), headMeans, rows }
}

async function train(seed) {
  const { spec,texts,warmup,initialRate,updates,rateB } = copying(seed)
  const engine = new Engine(spec,texts)
  const begin = performance.now()
  let state = engine.start(), analysisMs = 0
  const snapshots = []
  for (let i = 0; i <= warmup + updates; i++) {
    if (i > 0) state = (await engine.step(state, i <= warmup ? initialRate : rateB)).state
    if (!(i % 128)) {
      const start = performance.now()
      snapshots.push(probe(engine,state))
      analysisMs += performance.now() - start
    }
  }
  const [first,second] = snapshots.at(-1).headMeans
  return { seed, selected:Number(second > first), snapshots, analysisMs, totalMs:performance.now() - begin }
}

const runs = []
if (process.argv.includes('--check-bank')) {
  console.log('Generated',tests.length,'triples with',new Set(tests.flatMap(t=>[t.prompt,t.changed,t.control])).size,'distinct strings')
  process.exit(0)
}
for (const seed of seeds) {
  const path = dir + '/' + seed + '.json'
  let item
  if (!process.argv.includes('--fresh')) {
    try {
      const file = JSON.parse(await readFile(path,'utf8'))
      assert.equal(file.digest,hash(JSON.stringify(file.item)))
      item = file.item
    } catch (err) { if (err.code !== 'ENOENT') throw err }
  }
  if (!item) {
    item = await train(seed)
    await writeFile(path + '.tmp',JSON.stringify({item,digest:hash(JSON.stringify(item))}))
    await rename(path + '.tmp',path)
  }
  runs.push(item)
  console.log('Finished',seed,runs.length,'/',seeds.length)
}
await writeFile(out + '/controls.json',JSON.stringify({sources,key,device,seeds,tests,runs}) + '\n')
