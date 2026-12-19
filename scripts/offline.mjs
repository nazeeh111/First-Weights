// A deterministic, dependency-free packager. Static named ESM imports only.
// Production modules keep their own namespaces. No eval or remote assets.
import { readFile, mkdir, writeFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { posix } from 'node:path'

const source = path => readFile('docs/' + path,'utf8')
const dataURL = async (path, mime) => 'data:' + mime + ';base64,' + (await readFile('docs/assets/' + path)).toString('base64')
const safe = text => text.replaceAll('<','\\u003c')
const mark = await dataURL('mark.svg','image/svg+xml')
const bundle = []
const done = new Set()
const pending = new Set()

async function include(path) {
  if (done.has(path)) return
  assert.ok(!pending.has(path), 'Cyclic dependency at ' + path)
  assert.match(path,/^(lab|engine|study|runs)\/[a-z-]+\.js$/)
  pending.add(path)
  const actual = path === 'lab/source.js' ? await readFile('scripts/file-adapter.js','utf8') : await source(path)
  const imports = /^import\s*\{[^{}]*\}\s+from\s+'([^']+)'/gm
  const links = [...actual.matchAll(imports)]
  assert.equal(links.length, [...actual.matchAll(/^import\b/gm)].length, 'Unsupported module in ' + path)
  assert.doesNotMatch(actual, /import\(|\bimport\.meta\b|^export .* from\s+['"]/m)
  let text = actual.replaceAll('assets/mark.svg', mark)
  const edges = {}
  for (const [, request] of links) {
    const target = posix.normalize(posix.join(posix.dirname(path),request))
    await include(target)
    edges[request] = target
  }
  bundle.push({ path, text, edges })
  pending.delete(path)
  done.add(path)
}

await include('lab/worker.js')
await include('study/worker.js')
await include('lab/app.js')

function launch(entries) {
  const urls = new Map()
  for (const { path,text,edges } of entries) {
    const code = text.replace(/^import\s*\{[^{}]*\}\s+from\s+'([^']+)'/gm, (line, request) => {
      const url = urls.get(edges[request])
      if (!url) throw Error('Missing module for ' + request)
      return line.replace(request,url)
    })
    urls.set(path,URL.createObjectURL(new Blob([code],{type:'text/javascript'})))
  }
  const tag = document.getElementById('offline-lab')
  tag.dataset.training = urls.get('lab/worker.js')
  tag.dataset.study = urls.get('study/worker.js')
  import(urls.get('lab/app.js')).catch(error => {
    const warning = document.getElementById('alert')
    warning.hidden = false
    warning.textContent = 'This browser could not start the offline lab. ' + error.message
  })
}
const js = '(' + launch.toString() + ')(' + safe(JSON.stringify(bundle)) + ')'
const signature = createHash('sha256').update(js).digest('base64')
const csp = "default-src 'none'; script-src 'sha256-" + signature + "' blob:; style-src 'unsafe-inline'; " +
  "worker-src blob:; img-src data:; font-src data:; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'"
const enc = (id, text) => '<script type="application/json" id="' + id + '">' + safe(text) + '</script>'
const resources = []
// Deliberate allowlist. Never sweep local experiments or project work files.
for (const key of ['copy','flags','conflict','sky','summary','history','mechanism','controls','novel']) {
  const text = (await source('runs/' + key + '.json')).trimEnd()
  assert.deepEqual(JSON.parse(safe(text)), JSON.parse(text))
  resources.push(enc('recording-' + key,text))
}
for (const name of ['PublicSans','IBMPlexMono']) {
  resources.push(enc('license-' + name,JSON.stringify(await source('assets/' + name + '-OFL.txt'))))
}
resources.push(enc('license',JSON.stringify(await readFile('LICENSE','utf8'))))
let css = (await source('lab/style.css')) + '\n' + (await source('lab/laboratory.css'))
for (const name of ['PublicSans','IBMPlexMono']) {
  css = css.replace('../assets/' + name + '.ttf',await dataURL(name + '.ttf','font/ttf'))
}
assert.doesNotMatch(css,/url\((?!data:)/)
const html = (await source('index.html'))
  .replace(/  <meta property="og:[^\n]+\n/g,'')
  .replace(/  <link rel="(stylesheet|preload)"[^\n]+\n/g,'')
  .replace('assets/mark.svg',mark)
  .replace(/(<meta http-equiv="Content-Security-Policy" content=")[^"]+/, (_,start) => start + csp)
  .replace('</head>', () => '<style>' + css + '</style>\n</head>')
  .replace('<script type="module" src="lab/app.js"></script>', () =>
    resources.join('\n') + '\n<script id="offline-lab">' + js + '</script>')
assert.doesNotMatch(html, /<script[^>]+\bsrc=/)
assert.ok(html.includes(signature) && html.includes(js))
await mkdir('work',{recursive:true})
const path = 'work/first-weights.html'
await writeFile(path,html)
console.log(path,Buffer.byteLength(html),'bytes,',bundle.length,'JavaScript modules, network connections disabled.')
