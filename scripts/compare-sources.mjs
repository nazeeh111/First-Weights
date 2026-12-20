// Maintainer tool for changes to the engine. Verify each measured source
// against git, then review the diff and retrain before accepting an update.
import { readFile, writeFile } from 'node:fs/promises'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
const sha = bytes => createHash('sha256').update(bytes).digest('hex')
const measuredCommit = '406ff13349760157e8dc6ca64a252ffb5723f1a6'
const files = {}, seen = new Map()
for (const file of ['trials','novel/trials','clock','mechanism','controls']) {
  const raw = JSON.parse(await readFile('results/'+file+'.json','utf8'))
  for (const [path,measured] of Object.entries(raw.sources)) {
    assert.match(path,/^(docs|research)\/[a-zA-Z0-9\/_-]+\.(md|m?js|json)$/)
    if (seen.has(path)) {
      assert.equal(seen.get(path),measured,path)
      continue
    }
    seen.set(path,measured)
    const current = sha(await readFile(path))
    const original = execFileSync('git',['show',measuredCommit+':'+path],{maxBuffer:4*1024*1024})
    assert.equal(sha(original),measured,path)
    if(current!==measured) {
      assert.match(path,/^docs\/engine\/(branches|data|model|graph|experiment|microscope|gpu|cpu|meters|capability)\.js$/)
      files[path]={measured,current}
    }
  }
}
// Three later experiments used the v3.0.0 kernel. Validate their own
// measurements independently before recording each changed dependency.
const v3 = { measuredCommit: '546e35d08a59b460d236eb713152fcb68843b171' }
const kernel = 'docs/engine/cpu.js'
const replayInputs = new Set(['docs/engine/branches.js', 'docs/engine/microscope.js'])
const verified = new Map()
for (const name of ['omission', 'transfer', 'routing']) {
  const raw = JSON.parse(await readFile('results/' + name + '.json', 'utf8'))
  for (const [path, measured] of Object.entries(raw.sources)) {
    assert.match(path, /^(docs|research|results)\/[a-zA-Z0-9\/_-]+\.(md|m?js|json)$/)
    if (!verified.has(path)) {
      const original = execFileSync('git', ['show', v3.measuredCommit + ':' + path], { maxBuffer: 32*1024*1024 })
      verified.set(path, sha(original))
      if (path === kernel) v3.cpu = sha(original)
      else if (replayInputs.has(path)) {
        assert.equal(sha(await readFile(path)), files[path].current, path)
        v3.replay ??= {}
        v3.replay[path] = sha(original)
      } else assert.equal(sha(await readFile(path)), sha(original), path)
    }
    assert.equal(verified.get(path), measured, path)
  }
}
assert.ok(v3.cpu && files[kernel])
const output = 'research/source-versions.json'
const report = JSON.stringify({measuredCommit,files,v3},null,2)+'\n'
if(process.argv.includes('--write')) await writeFile(output,report)
else assert.equal(await readFile(output,'utf8'),report)
console.log('Historical inputs checked against git:',seen.size,'v3 inputs:',verified.size,'Changed:',Object.keys(files))
