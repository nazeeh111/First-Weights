// Open the release file itself with an unmodified file:// origin, without an
// HTTP server or a web security exception. Use a fresh temporary profile.
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { mkdtemp, rm, stat } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { resolve } from 'node:path'
import assert from 'node:assert/strict'

const chrome = [process.env.CHROME_BIN,'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome','/usr/bin/chromium','/usr/bin/chromium-browser',
  'C:/Program Files/Google/Chrome/Application/chrome.exe'].find(p => p && existsSync(p))
if (!chrome) throw Error('Set CHROME_BIN to a recent Chromium executable.')
const path = resolve('work/first-weights.html')
const { size } = await stat(path)
const location = pathToFileURL(path)
location.hash = 'copy/640/B/2/1/swap'
const profile = await mkdtemp(resolve('work/standalone-test-'))
try {
  const {stdout,stderr} = await promisify(execFile)(chrome, ['--headless=new','--disable-extensions','--no-first-run',
    '--no-default-browser-check','--disable-background-networking','--enable-logging=stderr','--user-data-dir=' + profile,
    '--window-size=1280,960','--virtual-time-budget=20000','--dump-dom',location.href],
  {timeout:90000,maxBuffer:2 * size + 2**20})
  const dom = stdout.split('<script type="application/json"')[0]
  const success = dom.includes('id="causality"') && dom.includes('90.5%') && dom.includes('id="step">640<')
  if (!success) {
    for (const line of stderr.split('\n').filter(x => /module|security|blocked|console|uncaught|worker/i.test(x)).slice(-6)) {
      console.error('::error::' + line.slice(0,400).replaceAll('%','%25'))
    }
    console.error('::error::' + [dom.match(/<h1.*?<\/h1>/)?.[0],dom.match(/id="alert".*?<\/div>/)?.[0],
      dom.match(/<main[^>]*>[\s\S]{1,350}/)?.[0],stderr.split('\n').filter(x => /module|security|blocked|console/i.test(x)).slice(-3)
    ].join(' ').replace(/[\r\n]/g,' ').slice(0,800))
  }
  assert.ok(success, 'The local file must load the example, start its worker, restore the final step and swap an activation.')
  console.log('Opened file:// with network-disabled CSP, restored step 640 and predicted C after the swap.')
} finally {
  await rm(profile,{recursive:true,force:true,maxRetries:3}).catch(error => {
    console.warn('Temporary profile cleanup failed:',error.code)
  })
}
