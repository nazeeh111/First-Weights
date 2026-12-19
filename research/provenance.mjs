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
