// Compare the static files served to a first visit with the exact Git
// checkout used for the browser tests. Only the public project is queried.
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { serve } from './serve.mjs'
import assert from 'node:assert/strict'

const git = (...args) => execFileSync('git',args,{encoding:'utf8'}).trim()
const local = process.argv.includes('--local')
const commit = git('rev-parse','HEAD')
if (!local) assert.equal(git('status','--porcelain','--','docs'),'','Commit the tested site before comparing it')
const files = git('ls-files','-z','docs').split('\0').filter(p => p && p!=='docs/.nojekyll')
assert.ok(files.includes('docs/index.html') && files.includes('docs/engine/cpu.js'))
const types = { pdf:/^application\/pdf$/, js:/^(?:text|application)\/javascript$/, html:/^text\/html$/, css:/^text\/css$/, json:/^application\/json$/ }
const server = local ? await serve() : null
const site = server ? 'http://127.0.0.1:'+server.address().port+'/' : 'https://nazeeh111.github.io/First-Weights/'
const manifest = new Map()

async function compare(file) {
  const path = file.slice('docs/'.length)
  assert.match(path,/^[a-zA-Z0-9_-][a-zA-Z0-9_./-]*$/)
  assert.ok(!path.includes('..'))
  const expected = await readFile(file)
  const type = types[path.split('.').at(-1)]
  const routes = path==='index.html'?['',path]:[path]
  for (const route of routes) {
    const url = new URL(route,site)
    const response = await fetch(url,{credentials:'omit',redirect:'error',signal:AbortSignal.timeout(45_000)})
    assert.equal(response.status,200,url.href+' returned '+response.status)
    if (type) assert.match((response.headers.get('content-type')??'').split(';')[0].trim(),type,url.href)
    const bytes = Buffer.from(await response.arrayBuffer())
    assert.ok(expected.equals(bytes),url.href+' differs from '+commit)
    manifest.set(route,{bytes:bytes.length,sha256:createHash('sha256').update(bytes).digest('hex')})
  }
}
try {
  for (let i=0; i<files.length; i+=4) await Promise.all(files.slice(i,i+4).map(compare))
  assert.equal(manifest.size,files.length+1)
  const sorted = [...manifest.keys()].sort().map(k=>[k,manifest.get(k)])
  const summary = {site,commit,files:files.length,requests:manifest.size,
    bytes:sorted.reduce((sum,[,entry])=>sum+entry.bytes,0),
    manifest:createHash('sha256').update(JSON.stringify(sorted)).digest('hex'),
    cpu:manifest.get('engine/cpu.js').sha256,copy:manifest.get('runs/copy.json').sha256}
  console.log((local?'Local lab ':'::notice::Published lab ')+JSON.stringify(summary))
} finally {
  server?.close()
}
