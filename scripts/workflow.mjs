import { spawn } from 'node:child_process'
import { mkdir, mkdtemp, writeFile, rm } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { once } from 'node:events'
import os from 'node:os'
import { accessibilityScript } from './accessibility.mjs'
import { serve } from './serve.mjs'

const chrome = [process.env.CHROME_BIN, '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser',
  'C:/Program Files/Google/Chrome/Application/chrome.exe'].find(p => p && existsSync(p))
if (!chrome) throw Error('Set CHROME_BIN to a recent Chrome or Chromium executable.')
const completed = Promise.withResolvers()
const axe=process.argv.includes('--axe')?await accessibilityScript():null
const server = await serve(0, true, completed.resolve, axe)
const url = 'http://127.0.0.1:' + server.address().port
await mkdir('work', { recursive: true })
const profile = await mkdtemp('work/browser-')
const child = spawn(chrome, [
  '--headless=new', '--disable-extensions', '--no-first-run', '--no-default-browser-check',
  '--disable-background-networking', '--disable-background-timer-throttling', '--window-size=1440,960',
  '--user-data-dir=' + process.cwd() + '/' + profile, url + '/workflow.html' + (axe?'?axe':'')
], { stdio: ['ignore', 'ignore', 'pipe'] })
let last = ''
child.stderr.on('data', chunk => { last = (last + chunk).slice(-1200) })
child.once('error', completed.reject)
child.once('exit', code => completed.reject(Error('Chrome exited ' + code + ' ' + last)))
const timer = setTimeout(() => completed.reject(Error('Browser workflow timed out.')), 850000)
try {
  const report = await completed.promise
  if(axe && !report.accessibility?.length && report.status==='passed')throw Error('Missing accessibility audit.')
  report.device = { cpu: os.cpus()[0]?.model, arch: os.arch(), os: os.platform(), osRelease: os.release(),
    GiB: Math.round(os.totalmem() / 2 ** 30), node: process.version }
  const json = JSON.stringify(report, null, 2) + '\n'
  console.log(json)
  if (process.env.GITHUB_ACTIONS) {
    const annotation = (s) => String(s).replaceAll('%', '%25').replaceAll('\r', '%0D').replaceAll('\n', '%0A')
    if (report.error) console.log('::error::' + annotation([report.error, report.stack, report.checks.slice(-2)].join(' ')))
    const { checks,accessibility,error,stack,...metrics } = report
    if(accessibility)console.log('::notice::Accessibility report '+annotation(JSON.stringify(accessibility)))
    console.log('::notice::Browser report ' + annotation(JSON.stringify({ ...metrics, checkCount: checks.length, commit:process.env.GITHUB_SHA })))
    // Keep each readable receipt below the annotation size limit.
    // Leave space for the summary in the ten annotations retained per step.
    // Keep every name available as the number of workflow checks grows.
    const chunk = Math.max(25,Math.ceil(checks.length/7))
    for (let i = 0; i < checks.length; i += chunk) {
      console.log('::notice::Workflow checks ' + annotation(JSON.stringify({ at:i, names:checks.slice(i,i+chunk) })))
    }
  }
  await writeFile('work/browser.json', json)
  if (report.status !== 'passed') process.exitCode = 1
} finally {
  clearTimeout(timer)
  if (child.exitCode == null && child.signalCode == null) {
    const end = once(child, 'exit')
    child.kill('SIGTERM')
    await end
  }
  server.close()
  await rm(profile, { recursive: true, force: true, maxRetries: 3 })
}
