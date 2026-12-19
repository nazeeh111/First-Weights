// Check a full independent run against the release, skipping only provenance
// and timing fields that depend on the machine or on cache hits.
import { readFile } from 'node:fs/promises'
import { verifySource } from '../research/provenance.mjs'
import assert from 'node:assert/strict'

const excluded = new Set(['cost','ms','wallMs','totalMs','analysisMs','reused','device','key'])
let floats = 0, exact = 0, maximum = 0
function compare(a,b,path) {
  if (typeof a === 'number' && !Number.isInteger(a)) {
    const delta = Math.abs(a-b)
    assert.ok(typeof b === 'number' && delta <= 1e-7 * (1+Math.abs(a)),path + ' drifted by ' + delta)
    floats++
    maximum = Math.max(maximum,delta)
  } else if (a !== null && typeof a === 'object') {
    assert.deepEqual(Object.keys(a),Object.keys(b),path)
    for (const k of Object.keys(a)) if (!excluded.has(k) || (k === 'key' && path.includes('.'))) compare(a[k],b[k],path + '.' + k)
  } else {
    assert.equal(a,b,path)
    exact++
  }
}
for (const [from,to] of [['clock','clock'],['mechanism','mechanism/mechanism'],['controls','controls/controls'],['novel/trials','novel/trials']]) {
  const published = JSON.parse(await readFile('results/' + from + '.json'))
  const live = JSON.parse(await readFile('work/' + to + '.json'))
  // Provenance fields must match their own version. All other scientific
  // fields still go through the unchanged deterministic comparison.
  assert.deepEqual(Object.keys(published.sources),Object.keys(live.sources))
  for (const file of Object.keys(published.sources)) {
    await verifySource(file,published.sources[file])
    await verifySource(file,live.sources[file],false)
    exact++
  }
  const {sources:oldPins,...expected}=published, {sources:newPins,...actual}=live
  compare(expected,actual,from)
  console.log('Verified',from)
}
console.log('::notice::Independent training comparison ' + JSON.stringify({ exact,floats,maximum }))
