import http from 'node:http'
import { readFile, realpath } from 'node:fs/promises'
import { dirname, resolve, extname, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const root = resolve(here, '../docs')
const types = { '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.html': 'text/html',
  '.pdf': 'application/pdf', '.svg': 'image/svg+xml', '.ttf': 'font/ttf', '.txt': 'text/plain', '.png': 'image/png', '.jpg': 'image/jpeg' }

export function serve(port = 0, test = false, report, axe=null) {
  return new Promise((resolveServer, reject) => {
    let delayOpening = false, failStartup = false
    const server = http.createServer(async (req, res) => {
      try {
        let path = decodeURIComponent(new URL(req.url, 'http://localhost').pathname)
        if (test && axe && req.method==='GET' && path==='/workflow-axe.js') {
          res.writeHead(200,{'Content-Type':'text/javascript','Cache-Control':'no-store'})
          res.end(axe)
          return
        }
        if(test&&path==='/workflow-fail-startup'){
          failStartup=true
          res.end('OK')
          return
        }
        if(test&&failStartup&&path==='/lab/app.js'){
          failStartup=false
          res.writeHead(503,{'Cache-Control':'no-store'})
          res.end('Missing module fixture')
          return
        }
        if (test && path === '/workflow-delay') {
          delayOpening = true
          res.end('OK')
          return
        }
        if (test && delayOpening && path === '/runs/sky.json') {
          delayOpening = false
          await new Promise(resolve => setTimeout(resolve, 1500))
        }
        if (test && report && req.method === 'POST' && path === '/workflow-report') {
          if (req.headers.origin !== 'http://127.0.0.1:' + server.address().port) throw Error()
          let json = ''
          for await (const chunk of req) {
            json += chunk
            if (json.length > 65536) throw Error()
          }
          const result = JSON.parse(json)
          res.end('OK')
          report(result)
          return
        }
        if (path === '/') path = '/index.html'
        const testFile = test && ['/workflow.html', '/workflow.js', '/decoder-fixture.js'].includes(path)
        const base = testFile ? resolve(here, '../tests') : root
        const real = await realpath(resolve(base, '.' + path))
        const type = types[extname(real)]
        if (!real.startsWith(base + sep) || !type || !['GET', 'HEAD'].includes(req.method)) throw Error()
        const body = await readFile(real)
        res.writeHead(200, { 'Content-Type': type, 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' })
        res.end(body)
      } catch { res.writeHead(404); res.end('Not found') }
    })
    server.on('error', reject)
    server.listen(port, '127.0.0.1', () => resolveServer(server))
  })
}
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const server = await serve(Number(process.argv[2] ?? 4173))
  console.log('First Weights · http://127.0.0.1:' + server.address().port + '/')
}
