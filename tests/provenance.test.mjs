import assert from 'node:assert/strict'
import test from 'node:test'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { checkedObservations } from '../research/provenance.mjs'

const hash = x => createHash('sha256').update(x).digest('hex')
const cpu = 'docs/engine/cpu.js'
const old = JSON.parse(await readFile('research/source-versions.json')).v3.cpu
const current = hash(await readFile(cpu))
const fixed = 'docs/engine/data.js'
const unchanged = hash(await readFile(fixed))
const inputs = [cpu, fixed]
const sources = { [cpu]: old, [fixed]: unchanged }
const bank = [{ prompt:'BEACHBE', answer:'A' }]

test('published and repeated experiments must each match their own CPU and unchanged inputs', async () => {
  assert.notEqual(old,current)
  const verify = (source, published) => checkedObservations('omission',inputs,{ sources:source, trials:[1] },published)
  const updated = { ...sources, [cpu]:current }
  assert.deepEqual(await verify(sources,true),{ trials:[1] })
  assert.deepEqual(await verify(updated,false),{ trials:[1] })
  await assert.rejects(verify(sources,false))
  await assert.rejects(verify(updated,true))
  await assert.rejects(verify({ ...sources, [fixed]:current },true))
  await assert.rejects(verify({ ...sources, extra:old },true))
  await assert.rejects(verify({ [cpu]:old },true))
})

test('updating the CPU pin requires a new key, without hiding changed observations', async () => {
  for (const name of ['transfer','routing']) {
    const protocol = 'pilot'
    const value = name === 'transfer' ? {bank,sources} : {protocol,sources,bank}
    const raw = { protocol, key:hash(JSON.stringify(value)), bank, sources, rows:[1] }
    const result = await checkedObservations(name,inputs,raw,true)
    assert.deepEqual(result,{protocol,bank,rows:[1]})
    await assert.rejects(checkedObservations(name,inputs,{...raw,bank:[]},true))
    await assert.rejects(checkedObservations(name,inputs,{...raw,sources:{...sources,[cpu]:current}},false))
    const changed = await checkedObservations(name,inputs,{...raw,rows:[2]},true)
    assert.notDeepEqual(changed,result)
  }
})
