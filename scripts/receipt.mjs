// Optional maintainer check. Read only a completed GitHub workflow on this
// repository, validate the head and reconstruct named results from the job.
import { execFileSync } from 'node:child_process'
import assert from 'node:assert/strict'
import { mkdir,writeFile } from 'node:fs/promises'

const runId = process.argv[2]
assert.match(runId ?? '',/^\d+$/,'Use node scripts/receipt.mjs RUN_ID [expected SHA]')
const api = path => JSON.parse(execFileSync('gh',['api','repos/nazeeh111/First-Weights/'+path],{encoding:'utf8'}))
const run = api('actions/runs/' + runId)
assert.equal(run.conclusion,'success')
assert.equal(run.name,'First Weights checks')
if (process.argv[3]) assert.equal(run.head_sha,process.argv[3])
const { jobs } = api('actions/runs/' + runId + '/jobs')
const job = jobs.find(j=>j.name==='reproduce')
assert.equal(job.conclusion,'success')
const text = api('check-runs/' + job.id + '/annotations?per_page=100').map(a=>a.message)
const from = prefix => text.filter(s => s.startsWith(prefix)).map(s => JSON.parse(s.slice(prefix.length)))
const [report] = from('Browser report ')
const [accessibility]=from('Accessibility report ')
if(report.axe){
  assert.ok(accessibility?.length>=8)
  for(const state of accessibility)assert.ok(state.passed>0 && !state.violations.length)
  report.accessibility=accessibility
}
const [published] = from('Published lab ')
if (published) {
  assert.equal(published.site,'https://nazeeh111.github.io/First-Weights/')
  assert.equal(published.commit,run.head_sha)
  assert.ok(published.files>0 && published.requests===published.files+1)
  for (const digest of [published.manifest,published.cpu,published.copy]) assert.match(digest,/^[0-9a-f]{64}$/)
}
const [routingReference]=from('Routing reference ')
if (routingReference) {
  assert.equal(routingReference.forwardPasses,120)
  assert.equal(routingReference.probabilities,240)
  assert.ok(routingReference.allWinnersAgree && routingReference.maximumProbabilityError<1e-5)
}
const after=from('After label summary ')
if(after.length){
  const expected=run.event==='workflow_dispatch'?2:1
  assert.equal(after.length,expected)
  for(const item of after){
    assert.deepEqual(item.perSeed.map(r=>r.seed),[42,17,151,411,727,1601])
    assert.equal(item.followUp.trials,40)
    assert.deepEqual(item,after[0])
  }
}
const [decisionReference]=from('Decision reference ')
if(decisionReference){
  assert.equal(decisionReference.optimizerUpdates,54)
  assert.equal(decisionReference.probabilities,100)
  assert.deepEqual(decisionReference.flips,[136,137])
  assert.ok(decisionReference.allWinnersAgree && decisionReference.maximumProbabilityError<1e-5)
}
const [offline] = from('Offline file passed ')
const [studies] = from('Independent training comparison ')
const projections=from('Summary parity ').flat()
const [omission] = from('Omission comparison ')
const [transfer] = from('Transfer comparison ')
const [routing] = from('Routing comparison ')
const [decision]=from('Decision comparison ')
const [selection]=from('Selection comparison ')
const vela=from('Vela transfer ')
if(offline.modelSwitch){
  assert.ok(offline.studio&&vela.length===(run.event==='workflow_dispatch'?2:1))
  for(const row of vela)assert.ok(row.trials===384&&row.novel===32&&row.paired===16&&!row.failures)
}
assert.equal(report.status,'passed')
assert.equal(report.commit,run.head_sha)
assert.ok(report.timings.copy.liveThroughPaintMs < 300000)
assert.ok(offline.liveMs < 300000)
if(offline.classifier){
  assert.ok(offline.classifier.unknownReview && offline.classifier.labels===4 && offline.classifier.prediction==='Billing')
  assert.equal(offline.classifier.confidence,'97.4%')
  assert.ok(report.timings.classifierResumeMs>0)
  if(run.event==='workflow_dispatch'){
    assert(text.some(s=>s.startsWith('Intent replication 15600 decisions')))
  }
}
const checks = []
for (const { at,names } of from('Workflow checks ').sort((a,b)=>a.at-b.at)) {
  assert.equal(at,checks.length)
  checks.push(...names)
}
assert.equal(checks.length,report.checkCount)
assert.ok(checks.includes('restored seed-to-copy run after reload'))
if (run.event === 'workflow_dispatch') {
  assert.ok(studies?.exact && studies?.floats)
  if(decisionReference)assert.ok(decision?.seeds===16 && decision.verifiedForks===144)
  if(offline.selection)assert.ok(selection?.seeds===32 && selection.probes===73728)
  if (offline.routing) assert.ok(routing?.numeric && routing?.discrete && routingReference)
}
const result = { after:after[0],run:run.html_url, job:job.html_url, event:run.event, ...report,checks,offline,studies,omission,transfer,projections,routingReference,routing,decisionReference,decision,selection,vela,published }
const path = 'work/verification-' + runId + '.json'
await mkdir('work',{recursive:true})
await writeFile(path,JSON.stringify(result,null,2)+'\n')
console.log(path,report.commit,checks.length,'checks.',report.timings.copy.liveThroughPaintMs,'ms CPU.',offline.liveMs,'ms file.')
