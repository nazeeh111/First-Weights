// Preserve the source hashes in published results. Changed dependencies must
// match an explicit pair of pins, for the measured release and current code.
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'

const pins = JSON.parse(await readFile(new URL('./source-versions.json',import.meta.url)))
assert.equal(pins.measuredCommit,'406ff13349760157e8dc6ca64a252ffb5723f1a6')
export function verifyHashes(file, actual, expected, historical = true) {
  const entry = Object.hasOwn(pins.files,file) && pins.files[file]
  if (!entry) return assert.equal(actual,expected,'Unexpected source drift in '+file)
  assert.equal(actual,entry.current,'Current source drift in '+file)
  assert.equal(expected,historical ? entry.measured : entry.current,'Results have an unexpected source hash in '+file)
}
export async function verifySource(file, expected, historical=true) {
  const hash = createHash('sha256').update(await readFile(file)).digest('hex')
  verifyHashes(file,hash,expected,historical)
}

// Return only the observations for the cross-version comparison. Validate
// each provenance field against its own release first, including the keys
// derived from the question bank. Only explicitly pinned revisions are allowed.
export async function checkedObservations(study, inputs, raw, published) {
  const { sources, key, ...observations } = raw
  const { protocol, bank } = observations
  assert.ok(['routing', 'transfer', 'omission'].includes(study))
  assert.equal(typeof published, 'boolean')
  assert.deepEqual(Object.keys(sources), inputs)
  assert.equal(pins.v3.measuredCommit, '546e35d08a59b460d236eb713152fcb68843b171')
  for (const file of inputs) {
    const actual = createHash('sha256').update(await readFile(file)).digest('hex')
    const previous = file === 'docs/engine/cpu.js' ? pins.v3.cpu : pins.v3.replay?.[file]
    if (previous) {
      assert.equal(actual, pins.files[file].current, 'Current source drift in '+file)
      assert.equal(sources[file], published ? previous : actual, file)
    } else {
      assert.equal(sources[file], actual, file)
    }
  }
  if (study === 'omission') assert.equal(Object.hasOwn(raw,'key'), false)
  else {
    const value = study === 'routing' ? {protocol, sources, bank} : {bank, sources}
    assert.equal(key, createHash('sha256').update(JSON.stringify(value)).digest('hex'), study + ' provenance key')
  }
  return observations
}
