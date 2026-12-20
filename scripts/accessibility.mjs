// Optional test-only dependency. Use the integrity value of the upstream
// axe-core-npm pnpm lockfile. No package manager, install hooks or site assets.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'

const version='4.14.1'
const integrity='FHfa+lmNjQZfJz1q8wKqIDwC6DExcHt/pkjNQb09a3NPjCKg2rhu5qb2S4r76ASyFNNtuFooJpZe37OgudVGtQ=='
export async function accessibilityScript() {
  const response=await fetch('https://registry.npmjs.org/axe-core/-/axe-core-'+version+'.tgz',
    {signal:AbortSignal.timeout(30000),redirect:'error'})
  assert.ok(response.ok,'Cannot download the pinned test library, HTTP '+response.status)
  const input=Buffer.from(await response.arrayBuffer())
  assert.equal(createHash('sha512').update(input).digest('base64'),integrity,'Unexpected axe-core download')
  return execFileSync('tar',['-xzOf','-','package/axe.min.js'],{input,maxBuffer:4*1024*1024})
}
