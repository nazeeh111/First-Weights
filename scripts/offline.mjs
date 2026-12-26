// A deterministic, dependency-free packager. Static named ESM imports only.
// Production modules keep their own namespaces. No eval or remote assets.
import { readFileSync } from 'node:fs'
import { readFile as readBytes, mkdir, writeFile } from 'node:fs/promises'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { posix } from 'node:path'

// A release build receives the allowed file hashes from the pinned Git tree.
// Refuse unexpected modules before reading them. Never embed an edited file.
const release = process.argv.includes('--release')
const allowed = release ? JSON.parse(readFileSync(0, 'utf8')) : null
async function readFile(path, encoding) {
  if (release) assert.ok(Object.hasOwn(allowed, path), 'Unlisted release input ' + path)
  const bytes = await readBytes(path)
  if (release) assert.equal(createHash('sha256').update(bytes).digest('hex'), allowed[path],
    'Release input changed ' + path)
  return encoding ? bytes.toString(encoding) : bytes
}

const source = path => readFile('docs/' + path,'utf8')
const dataURL = async (path, mime) => 'data:' + mime + ';base64,' + (await readFile('docs/assets/' + path)).toString('base64')
const safe = text => text.replaceAll('<','\\u003c')
const mark = await dataURL('mark.svg','image/svg+xml')
const worksheet = await dataURL('workshop.pdf','application/pdf')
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
  const text = actual.replaceAll('assets/mark.svg', mark).replaceAll('assets/workshop.pdf', worksheet)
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
await include('lab/readout-worker.js')
await include('lab/decoder-worker.js')
await include('lab/text-worker.js')
await include('lab/app.js')

// File URLs have opaque origins. Give each worker a single module containing
// its transitive dependencies, so it need not resolve other blob origins.
function workerSource(entry) {
  const units = new Map()
  const parts = ['"use strict"']
  function visit(path) {
    if (units.has(path)) return units.get(path)
    const mod = bundle.find(m => m.path === path)
    const exports = []
    const text = mod.text.replace(/^import\s*\{([^{}]*)\}\s+from\s+'([^']+)'/gm, (_,labels,request) => {
      const id = visit(mod.edges[request])
      return 'const {' + labels.replaceAll(' as ',':') + '} = ' + id
    }).replace(/^export ((?:async )?function|class|const|let)\s+(\w+)/gm, (_,type,name) => {
      exports.push(name)
      return type + ' ' + name
    })
    assert.doesNotMatch(text,/^(export|import)\s/m,'Unexpected worker declaration in ' + path)
    const id = '$module' + units.size
    units.set(path,id)
    parts.push('const ' + id + ' = (() => {\n' + text + '\nreturn {' + exports.join(',') + '}\n})()')
    return id
  }
  visit(entry)
  return parts.join(';\n')
}
const workers = { classifier:workerSource('lab/text-worker.js'), training:workerSource('lab/worker.js'), study:workerSource('study/worker.js'), readout:workerSource('lab/readout-worker.js'), decoder:workerSource('lab/decoder-worker.js') }
function launch(entries, workers) {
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
  for (const [key, source] of Object.entries(workers)) {
    tag.dataset[key] = URL.createObjectURL(new Blob([source],{ type:'text/javascript' }))
  }
  import(urls.get('lab/app.js')).catch(error => {
    const warning = document.getElementById('alert')
    warning.hidden = false
    warning.textContent = 'This browser could not start the offline lab. ' + error.message
  })
}
const js = '(' + launch.toString() + ')(' + safe(JSON.stringify(bundle)) + ',' + safe(JSON.stringify(workers)) + ')'
const signature = createHash('sha256').update(js).digest('base64')
const csp = "default-src 'none'; script-src 'sha256-" + signature + "' blob:; style-src 'unsafe-inline'; " +
  "worker-src blob:; img-src data:; font-src data:; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'"
const enc = (id, text) => '<script type="application/json" id="' + id + '">' + safe(text) + '</script>'
const resources = []
// Deliberate allowlist. Never sweep local experiments or project work files.
for (const key of ['copy','flags','conflict','sky','summary','history','mechanism','controls','novel','adapters','scale','badges','omission','transfer','routing','decision','selection','vela','velaextra','lunar']) {
  const text = (await source('runs/' + key + '.json')).trimEnd()
  assert.deepEqual(JSON.parse(safe(text)), JSON.parse(text))
  resources.push(enc('recording-' + key,text))
}
for (const name of ['PublicSans','IBMPlexMono']) {
  resources.push(enc('license-' + name,JSON.stringify(await source('assets/' + name + '-OFL.txt'))))
}
resources.push(enc('license',JSON.stringify(await readFile('LICENSE','utf8'))))
let css = (await source('lab/style.css')) + '\n' + (await source('lab/laboratory.css')) + '\n' + (await source('lab/studio.css')) + '\n' + (await source('lab/decisions.css')) + '\n' + (await source('lab/selection.css')) + '\n' + (await source('lab/world.css')) + '\n' + (await source('lab/classifier.css'))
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
if (release) {
  process.stdout.write(html)
} else {
  await mkdir('work',{recursive:true})
  const path = 'work/first-weights.html'
  await writeFile(path,html)
  console.log(path,Buffer.byteLength(html),'bytes,',bundle.length,'JavaScript modules, network connections disabled.')
}
