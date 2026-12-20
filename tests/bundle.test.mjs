import { spawnSync } from 'node:child_process'
import test from 'node:test'
import assert from 'node:assert/strict'

test('the standalone release refuses missing and changed input hashes before emitting HTML',()=>{
  for (const [manifest,reason] of [
    [{},'Unlisted release input docs/assets/mark.svg'],
    [{'docs/assets/mark.svg':'0'.repeat(64)},'Release input changed docs/assets/mark.svg']
  ]){
    const result=spawnSync(process.execPath,['scripts/offline.mjs','--release'],{input:JSON.stringify(manifest),encoding:'utf8'})
    assert.equal(result.status,1)
    assert.equal(result.stdout,'')
    assert.ok(result.stderr.includes(reason),result.stderr)
  }
})
