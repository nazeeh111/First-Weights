import { readFile } from 'node:fs/promises'
import test from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'

const json = async file => JSON.parse(await readFile(file))
const hash = bytes => createHash('sha256').update(bytes).digest('hex')

test('the published CPU comparison can be reconstructed from the ordered blocks', async () => {
  const c = await json('results/cpu-3.0.1.json')
  const pins = await json('research/source-versions.json')
  assert.equal(c.baseline,pins.v3.measuredCommit)
  assert.equal(c.oldCPU,pins.v3.cpu)
  assert.equal(c.currentCPU,hash(await readFile('docs/engine/cpu.js')))
  assert.equal(c.usage,'threadCpuUsage')
  assert.equal(c.checks,c.shapes.length*2*4)
  assert.deepEqual(c.trials.map(t=>t.name),['copy','wider','odd'])
  const median = values => {
    const sorted = values.toSorted((a,b)=>a-b)
    return (sorted[3]+sorted[4])/2
  }
  for (const {pairs,summary,archive} of c.trials) {
    assert.match(archive,/^[0-9a-f]{64}$/)
    assert.deepEqual(pairs.map(p=>p.first),['old','new','new','old','new','old','old','new'])
    for (const p of pairs) for (const t of [p.old,p.new]) assert.ok(t.cpuMs>0 && t.elapsedMs>0)
    const sum = side => pairs.reduce((n,p)=>n+p[side].cpuMs,0)
    assert.equal(summary.totalCPU,sum('old')/sum('new'))
    assert.equal(summary.medianCPU,median(pairs.map(p=>p.old.cpuMs/p.new.cpuMs)))
    assert.equal(summary.medianElapsed,median(pairs.map(p=>p.old.elapsedMs/p.new.elapsedMs)))
    assert.equal(summary.lowerCPU,pairs.filter(p=>p.old.cpuMs>p.new.cpuMs).length)
  }
  assert.equal(Math.round(100*(1-1/c.trials[0].summary.totalCPU)),43)
})

test('the slower baseline trial and clock repeat identify the same recovered experiment', async () => {
  const {tagCheck,cli,repeat}=await json('results/timing-v3.0.0.json')
  const recorded=await readFile('docs/runs/copy.json')
  assert.equal(repeat.digest,hash(recorded))
  assert.equal(tagCheck.commit,(await json('research/source-versions.json')).v3.measuredCommit)
  assert.equal(cli.digest,JSON.parse(recorded).digest)
  assert.deepEqual(cli.check,{checked:1155,mismatch:null})
  assert.deepEqual(cli.matched,repeat.result)
  assert.ok(cli.timingsMs.trainToEnd>300000)
  assert.equal(repeat.samples.at(-1).step,640)
  assert.equal(repeat.samples.length,10)
})
