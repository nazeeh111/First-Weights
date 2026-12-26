// Reuse browser file slices inside Node. Public, pinned fixtures only.
import { readFile,writeFile } from 'node:fs/promises'
import { openAsBlob } from 'node:fs'
import assert from 'node:assert/strict'
import { planDecoder,runDecoder } from '../docs/engine/decoder.js'
import { features,scoreReadout } from '../docs/engine/readout.js'
import { ReadoutRun } from '../docs/engine/readout-run.js'

const name=process.argv[2]
assert.ok(['compact','pretrained'].includes(name))
const dir='work/'+name+'-base/'
const input='work/decoder-'+name+'.json'
const reference=JSON.parse(await readFile(input,'utf8'))
const lesson=JSON.parse(await readFile('native/lunar.json','utf8'))
const file=filename=>openAsBlob(dir+filename)
const inputs={config:await file('config.json'),tokenizer:await file('tokenizer.json'),weights:await file('model.safetensors')}
async function check(){
  const start=performance.now(),cpu=process.cpuUsage()
  const plan=await planDecoder(inputs,lesson)
  const shape=plan.source.shape
  for(const {text,ids} of reference.encodings)assert.deepEqual(plan.tokenizer.encode(text),ids,'Tokenization of '+JSON.stringify(text))
  const pack=await runDecoder(plan,({title})=>console.log(title))
  const usage=process.cpuUsage(cpu)
  const time=performance.now()-start
  const expected=reference.pack
  const [x,y]=[pack,expected].map(p=>features(p).vectors)
  assert.equal(pack.model.parameters,expected.model.parameters)
  assert.deepEqual(pack.labels,expected.labels)
  assert.deepEqual(pack.subjects,expected.subjects)
  let state=0,logit=0,unchanged=0
  for(const [i,row] of pack.rows.entries()){
    const other=expected.rows[i]
    assert.equal(row.length,other.length)
    state=Math.max(state,...x[i].map((v,k)=>Math.abs(v-y[i][k])))
    logit=Math.max(logit,Math.abs(row.other-other.other),...row.scores.map((v,j)=>Math.abs(v-other.scores[j])))
    // Verify the full-vocabulary winner and the largest frozen competitor.
    assert.equal(row.top[0].id,other.top[0].id)
    assert.equal(row.top[0].text,other.top[0].text)
    unchanged++
  }
  const compare=(rate,steps)=>{
    const aa=new ReadoutRun(pack,{rate})
    const bb=new ReadoutRun(expected,{rate})
    let winners=0,probability=0,peak=0,first=null
    const trace=[]
    for(let step=0;step<=steps;step++){
      aa.train(step);bb.train(step)
      let maximum=0
      for(const side of ['A','B'])for(const i of pack.rows.keys()){
        const answer=run=>scoreReadout(run[side],run.states[side][step],i)
        const u=answer(aa),v=answer(bb)
        if(u.top===v.top)winners++
        const delta=Math.max(Math.abs(u.p-v.p),...u.probs.map((p,j)=>Math.abs(p-v.probs[j])))
        if(delta>maximum)maximum=delta
        if(delta>.005&&!first)first={step,side,i,delta}
      }
      if(maximum>probability){probability=maximum;peak=step}
      if([0,12,32,48,64,96].includes(step))trace.push([step,maximum,aa.trajectory[step].A.metrics.teach.hits,aa.trajectory[step].B.metrics.teach.hits])
    }
    return {rate,probability,peak,first,winners,total:pack.rows.length*2*(steps+1),trace}
  }
  const initialDiff=performance.now()
  const pilot=compare(.3,64)
  console.log('::notice::Decoder sensitivity '+JSON.stringify({size:name,pilot}))
  const selected=compare(.125,96)
  assert.deepEqual(selected.trace.at(-1).slice(-2),[2,2])
  const {winners,total,probability}=selected
  const report={parameters:pack.model.parameters,depth:shape.depth,groups:shape.groups,
    prompts:pack.rows.length,nodes:plan.nodes.length,work:plan.work,encodings:reference.encodings.length,
    hiddenError:state,logitError:logit,probabilityError:probability,unchanged,winners,total,seconds:time/1000,
    cpuSeconds:(usage.user+usage.system)/1e6,trainingSeconds:(performance.now()-initialDiff)/1000,
    selected,modelIdentity:pack.model.identity,weightsHash:reference.weightsHash,node:process.version}
  console.log('::notice::Decoder comparison '+JSON.stringify(report))
  assert.ok(state<.01&&logit<.01&&probability<.005&&winners===total,JSON.stringify(report))
  assert.ok(pilot.trace[0][1]<.001,'Base prediction mismatch')
  await writeFile('work/decoder-'+name+'-browser.json',JSON.stringify(pack),{flag:'wx'})
  await writeFile('work/decoder-'+name+'-verified.json',JSON.stringify(report)+'\n',{flag:'wx'})
}
try{await check()}catch(error){
  console.error('::error::Decoder '+name+' '+String(error).slice(0,640).replace(/[\r\n]+/g,' '))
  process.exitCode=1
}
