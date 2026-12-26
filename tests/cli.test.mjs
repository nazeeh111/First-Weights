import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync,spawnSync} from 'node:child_process'
import {randomUUID} from 'node:crypto'
import {readFile,writeFile,mkdir,readdir,unlink,stat} from 'node:fs/promises'
import {join} from 'node:path'
import {runLab} from '../scripts/lab.mjs'
import {save,recover,sha256} from '../docs/engine/archive.js'
import {Laboratory} from '../docs/engine/branches.js'

test('the copying CSV example needs only read access and distinguishes weight and prediction changes',()=>{
  const out=execFileSync(process.execPath,[
    '--permission','--allow-fs-read='+process.cwd(),'examples/branch_metrics_csv.mjs'
  ],{encoding:'utf8'})
  assert.match(out,/1155 CSV rows, 129 shared steps, 513 steps per branch/)
  assert.match(out,/same weights at step 128: yes/)
  assert.match(out,/first step with different weights: 129\n/)
  assert.match(out,/first step with different top guesses: 137, A picks B, B picks H/)
  assert.match(out,/at step 640, branch B has the lower validation loss/)
})

async function files(t) {
  const dir='work/cli-tests'
  await mkdir(dir,{recursive:true})
  const prefix=randomUUID()+'-'
  const owned=new Set()
  t.after(async()=>{
    for(const path of owned) {
      try{await unlink(path)}
      catch(err){if(err.code!=='ENOENT')throw err}
    }
  })
  return name=>{
    const path=join(dir,prefix+name)
    owned.add(path)
    return path
  }
}

const cfg={
  title:'A private trial',texts:{train:'σωπικό🦀😀'.repeat(15),validation:'ωπ😀🦀'.repeat(4)},
  prompt:'σωπ',spec:{seed:7,width:4,heads:2,layers:1,context:4,batch:2},warmup:2,updates:4,
  rateA:.001,rateB:.01,initialRate:.004,privateText:false
}
const cli=(...args)=>JSON.parse(execFileSync(process.execPath,['scripts/lab.mjs',...args],{encoding:'utf8'}))

test('one machine interface takes a private recipe through pause, continuation, fork, replay and CSV',async t=>{
  const file=await files(t)
  const path=file('sample.recipe.json'), short=file('paused.fw.json'), full=file('full.fw.json')
  const fork=file('same.fw.json'), stats=file('stats.csv')
  await writeFile(path,JSON.stringify(cfg))
  const first=cli('train',path,'--to','1','--out',short)
  assert.equal(first.experiment.step,1)
  assert.equal(first.experiment.done,false)
  assert.equal(first.experiment.pair,null)
  assert.equal(first.output.sha256,await sha256(await readFile(short,'utf8')))
  if(process.platform!=='win32')assert.equal((await stat(short)).mode&0o077,0)
  const finish=await runLab(['resume',short,'--out',full])
  assert.ok(finish.experiment.done)
  const original=new Laboratory({...cfg,privateText:true})
  while(!original.done)await original.advance()
  const fullText=await readFile(full,'utf8')
  assert.equal(fullText,await save(original)+'\n')
  const probe=cli('inspect',full,'--step','5','--weight','0','--mute','L1H2')
  assert.equal(probe.probe.step,5)
  assert.equal(probe.weight.index,0)
  assert.equal(probe.muted.delta,probe.muted.probabilities[probe.probe.id]-probe.probe.p)
  assert.equal(typeof probe.probe.top,'number')
  assert.ok(Object.values(probe.probe.probabilities).every(p=>p>=0 && p<=1))
  const testFork=await runLab(['fork',full,'--side','A','--step','4','--updates','2',
    '--rate-a','.002','--rate-b','.002','--out',fork])
  assert.equal(testFork.experiment.pair,2)
  assert.equal(testFork.experiment.winner,'tie')
  const checked=await runLab(['replay',fork])
  assert.equal(checked.replay.mismatch,null)
  const m=await runLab(['metrics',fork,'--out',stats])
  const csv=await readFile(stats,'utf8')
  assert.equal(m.output.bytes,Buffer.byteLength(csv))
  assert.match(csv,/2,1\/A\/2,B,6,/)
  assert.doesNotMatch(JSON.stringify([probe,first,finish,testFork,checked,csv]),/ω|🦀|σωπ|A private trial/)
  assert.equal(await readFile(full,'utf8'),fullText)
})

test('a CLI decision creates an archive only on request and rechecks the selected fingerprint',async t=>{
  const file=await files(t)
  await writeFile(file('private.recipe.json'),JSON.stringify(cfg))
  const source=file('source.fw.json'), out=file('rate.fw.json')
  await runLab(['train',file('private.recipe.json'),'--out',source])
  const check=await runLab(['decide',source,'--side','B','--step','6','--change','4'])
  const result=await runLab(['decide',source,'--step','6','--change','4','--out',out])
  assert.deepEqual(check.decision,result.decision)
  assert.equal(result.experiment.state.B,result.decision.alternative)
  assert.equal(result.experiment.state.A,result.decision.control)
  assert.equal(typeof result.decision.changed,'number')
  assert.doesNotMatch(JSON.stringify(result),/ω|🦀/)
  const {exp}=await recover(await readFile(out,'utf8'))
  assert.equal(exp.active,1)
  assert.deepEqual(exp.pair.treatment,{kind:'once',rate:.001})
  assert.equal(exp.pair.parent.at,1)
  assert.equal((await runLab(['inspect',out,'--pair','1'])).experiment.pair,1)
  await assert.rejects(runLab(['decide',out,'--change','4']),/learning rates/)
  await assert.rejects(runLab(['decide',source,'--step','3','--change','2']),/from 3 to 3/)
})

test('the documented command agrees with the opening film and leaves a machine-readable receipt',()=>{
  const info=cli('describe')
  assert.ok(info.options.decide.includes('change'))
  assert.equal(info.limits.pairs,12)
  const result=cli('decide','copy','--step','137','--side','B','--change','136')
  assert.deepEqual(result.decision.flips,[136,137])
  assert.equal(result.decision.original,'H')
  assert.equal(result.decision.changed,'B')
  assert.equal(result.decision.control,'62f4c033')
  assert.equal(result.decision.alternative,'fc76f58f')
  assert.equal(result.experiment.pairs,1)
})

test('public study addresses train locally and discriminate a negative result without fetching the URL',async()=>{
  const result=await runLab(['case','https://nazeeh111.github.io/First-Weights/#selection/74001/1/2'])
  assert.equal(result.verified,true)
  assert.equal(result.decision.step,155)
  assert.equal(result.decision.original,'A')
  assert.equal(result.decision.changed,'A')
  assert.equal(result.experiment.firstDisagreement,159)
  await assert.rejects(runLab(['case','https://invalid.example/#selection/74001/1/2']),/timing study link/)
  await assert.rejects(runLab(['case','#selection/74001/10/1']),/excluded/)
})

test('outputs cannot overwrite a source, repeated flags and invalid inputs fail without leaking text',async t=>{
  const file=await files(t)
  const path=file('example.recipe.json')
  await runLab(['recipe','sky','--out',path])
  const text=await readFile(path,'utf8')
  await assert.rejects(runLab(['recipe','copy','--out',path]),/already exists/)
  assert.equal(await readFile(path,'utf8'),text)
  assert.ok(!(await readdir('work/cli-tests')).some(name=>name.startsWith('.first-weights-')))
  await assert.rejects(runLab(['inspect','copy','--pair','1','--pair','2']),/duplicate/)
  await assert.rejects(runLab(['train','sky','--to','3.1']),/integer/)
  await assert.rejects(runLab(['train','copy','--out']),/incomplete/)
  await writeFile(file('malformed.json'),'{"oops": PRIVATE-SENTINEL }')
  const bad=spawnSync(process.execPath,['scripts/lab.mjs','train',file('malformed.json')],{encoding:'utf8'})
  assert.equal(bad.status,1)
  assert.equal(bad.stdout,'')
  assert.doesNotMatch(bad.stderr,/PRIVATE-SENTINEL|malformed.json/)
  assert.equal(JSON.parse(bad.stderr).format,'first-weights/cli-1')
})
