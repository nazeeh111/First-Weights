import {inboxHistory,inboxAddress,buildPage} from '../docs/lab/inbox-history.js'
import {moments,gapPlot,scoreTable} from '../docs/lab/after-view.js'
import {followLabel,differences,distance} from '../docs/engine/after-label.js'
import {optimize} from '../docs/engine/model.js'
import {recordedPanel,verifyReplay} from '../docs/lab/inbox-replay.js'
import {messageEvents, progressChart} from '../docs/lab/classifier-view.js'
import {TextSession} from '../docs/engine/text-session.js'
import {test} from 'node:test'
import assert from 'node:assert/strict'
import { mkdir,mkdtemp,writeFile,readFile } from 'node:fs/promises'
import { randomUUID } from 'node:crypto'
import { prepareDataset,parseDataset,datasetJSONL,scoreLabels,csvCell } from '../docs/engine/text-data.js'
import { textRuntime } from '../docs/engine/text-runtime.js'
import { TextTrainer,supervisedBatch,classifierOrder } from '../docs/engine/text-trainer.js'
import { openProject,saveProject } from '../docs/engine/text-project.js'
import { readModel,writeModel,metricsTable,moduleFile,standaloneClassifier,predictedCSV } from '../docs/engine/text-export.js'
import { classifyCLI } from '../scripts/classify.mjs'
import { workspace } from '../docs/engine/cpu.js'
import { sha256 } from '../docs/engine/archive.js'
import { ignoredLabel } from '../docs/engine/data.js'

const settings={width:8,heads:2,context:12,layers:1,batch:3,epochs:4,rate:.015}
const example=[
  ['quiet night','late'],['late tonight','late'],['moon and stars','late'],['night sky','late'],['my quiet room','late'],
  ['bright morning','early'],['new day','early'],['morning sunrise','early'],['up early','early'],['today at dawn','early'],
  ['sunrise today','early','validation'],['at night','late','validation'],
  ['test only word midnight','late','test'],['clear sky at sunrise','early','test']
].map(([text,label,split='train'])=>({text,label,split}))
const tiny=()=>new TextTrainer(example,settings)
const finish=async run=>{while(!run.done)await run.advance();return run}

test('spreadsheets, TSV, JSONL, duplicate and holdout handling',()=>{
  const text='\uFEFFlabel,text\r\n"A","Test, ""yes"""\r\nB,"One\ntwo"\r\nA,Lunch\r\nB,Evening'
  const data=prepareDataset(text)
  assert.equal(data.rows[0].text,'Test, "yes"')
  assert.equal(data.rows[1].text,'One\ntwo')
  assert.equal(data.auto,true)
  assert.deepEqual(prepareDataset(datasetJSONL(data.rows)).sets,data.sets)
  assert.deepEqual(prepareDataset('text\tlabel\na\tX\nb\tX\nc\tY\nd\tY').labels,['X','Y'])
  assert.equal(prepareDataset([...example,example[1]]).duplicates,1)
  assert.throws(()=>prepareDataset([...example,{...example[1],text:'  LaTe   tonight ',split:'test'}]),/overlap/)
  assert.throws(()=>prepareDataset([...example,{...example[1],label:'early'}]),/conflicts/)
  assert.throws(()=>parseDataset('label,text\na,"broken'),/quotation/)
  assert.throws(()=>prepareDataset(example.map(x=>({...x,split:'train'}))),/validation/)
  assert.throws(()=>prepareDataset([{},{},{},{}]),/Example 1/)
  assert.throws(()=>prepareDataset('a,b\none,2'),/column names/)
  assert.equal(csvCell('=1+1'),'"\'=1+1"')
  assert.match(predictedCSV([{text:'+cmd',label:'=x',score:.8,review:false,reason:''}]),/"'\+cmd","'=x"/)
  assert.equal(scoreLabels([0,0,1,1],[0,0,1,0],2).accuracy,.75)
  assert.deepEqual(classifierOrder(4,471,1).sort(),[0,1,2,3])
})

test('one class loss per row and exact final-query gradient including a short batch',()=>{
  const t=tiny(), {spec}=t.recipe
  const batch=supervisedBatch(t.examples().slice(0,2),spec)
  assert.equal(batch.y.filter(v=>v!==ignoredLabel).length,2)
  const reference=workspace(t.plan,Float64Array)
  const w=Float64Array.from(t.state.w)
  const exact=reference(w,batch.x,batch.y,true).gradient.slice()
  for(const tensor of t.plan.weights.tensors){
    let at=tensor.start
    for(let j=at;j<tensor.start+tensor.size;j++)if(Math.abs(exact[j])>Math.abs(exact[at]))at=j
    const h=1e-5
    w[at]+=h
    const up=reference(w,batch.x,batch.y).loss
    w[at]-=2*h
    const down=reference(w,batch.x,batch.y).loss
    w[at]+=h
    assert.ok(Math.abs((up-down)/(2*h)-exact[at])<1e-7,tensor.name)
  }
  const out=t.evaluate('validation')
  for(const {row,top,score} of out.results){
    const p=t.predict(example[row].text)
    assert.equal(top,p.top)
    assert.equal(score,p.score)
  }
})

test('held-out messages, inspection and evaluation never enter training or sampler state',async()=>{
  const t=tiny(), twin=new TextTrainer(example.map(row=>row.split==='train'?row:{...row,text:row.text+' qzqz'}),settings)
  assert.deepEqual(t.recipe.lexicon,twin.recipe.lexicon)
  assert.ok(t.rows[12].matched<t.rows[12].words)
  while(!t.done){
    t.predict('quiet morning',null,true)
    t.evaluate('test')
    await t.advance()
    await twin.advance()
    assert.deepEqual(t.order,twin.order)
    assert.deepEqual(t.state,twin.state)
  }
  assert.throws(()=>t.fork(0,{kind:'omit',row:12}),/Only training/)
  assert.throws(()=>t.fork(t.epoch,{kind:'rate',rate:.01}),/earlier/)
})

test('projects resume inside an epoch and fork with independent optimizer state and identical row order',async()=>{
  const t=tiny()
  for(let i=0;i<6;i++)await t.advance()
  const paused=await saveProject(t)
  const {run}=await openProject(paused)
  assert.deepEqual(t.state,run.state)
  while(!run.done){
    await t.advance()
    await run.advance()
    assert.deepEqual(t.state,run.state)
  }
  assert.deepEqual(t.history,run.history)
  const fork=run.fork(1,{kind:'omit',row:0})
  const original=structuredClone(run.state)
  const equal=run.fork(1,{kind:'rate',rate:settings.rate})
  while(!fork.done){
    assert.deepEqual(fork.order,equal.order)
    await fork.advance()
    await equal.advance()
  }
  assert.deepEqual(original,run.state)
  assert.deepEqual(equal.state,original)
  assert.notDeepEqual(fork.state.w,original.w)
  assert.notEqual(fork.select(1).m.buffer,run.select(1).m.buffer)
  const receipt=await saveProject(fork,run,{epoch:2,testUsed:true,threshold:.7})
  const pair=await openProject(receipt)
  assert.deepEqual(pair.control.state,run.state)
  assert.deepEqual(pair.run.state,fork.state)
  assert.deepEqual(pair.view,{epoch:2,testUsed:true,threshold:.7,algorithm:'transformer'})
  const data=JSON.parse(receipt)
  data.body.runs[0].states[0].w=''
  await assert.rejects(openProject(JSON.stringify(data)),/checksum/)
  data.digest=await sha256(JSON.stringify(data.body))
  await assert.rejects(openProject(JSON.stringify(data)),/parameter count/)
})

test('WebGPU loss before a batch retries from the same state on CPU',async()=>{
  const a=tiny(), b=tiny()
  let calls=0
  await a.enableGPU(async engine=>({close(){},gradient(w,x,y){
    if(calls++)throw Error('Device lost')
    return workspace(engine.plan)(w,x,y,true)
  }}))
  assert.equal(a.backend,'webgpu')
  await a.advance()
  await b.advance()
  assert.equal(a.backend,'cpu')
  assert.deepEqual(a.state,b.state)
  assert.match(a.warning,/GPU stopped/)
  assert.equal(await a.enableGPU(async()=>{throw Error()}),'cpu')
})

test('portable model and generated JS reproduce every label score for unseen messages',async()=>{
  for(const config of [settings,{...settings,heads:3,width:12,layers:2}]){
    const t=await finish(new TextTrainer(example,config))
    for(const algorithm of ['transformer','bayes']){
      const model=t.exportModel(t.best,.67,algorithm)
      const serialized=await writeModel(model)
      const app=await standaloneClassifier(model)
      const module=moduleFile(model)
      const api=await import('data:text/javascript;base64,'+Buffer.from(module).toString('base64'))
      const deploy=await readModel(serialized)
      for(const output of [app,module,serialized])assert.doesNotMatch(output,/my quiet room|test only word midnight/)
      assert.match(app,/connect-src 'none'/)
      for(const text of ['unknown unknown','today at night',...example.map(r=>r.text),'パーティー','early '.repeat(50)]){
        const p=algorithm==='bayes'?t.predictBaseline(text):t.predict(text,t.best)
        const other=deploy.predict(text)
        assert.deepEqual(api.predict(text),other)
        assert.deepEqual(other.probabilities,p.probabilities)
        assert.equal(other.label,p.label)
        assert.ok(Math.abs(other.probabilities.reduce((v,n)=>v+n,0)-1)<1e-12)
      }
      assert.ok(deploy.predict('xxxyyy').review)
      assert.ok(deploy.predict('night '.repeat(40)).review)
      assert.equal(deploy.predict('night zzzyyy zqwzz xzzz',0).reason,'Too few known words')
      assert.equal(deploy.predict('night',1).review,true)
      assert.throws(()=>textRuntime().open({...model,weights:model.weights.slice(1)}))
      await assert.rejects(readModel(serialized.replace('"threshold":0.67','"threshold":0.04')),/checksum/)
    }
    assert.equal(metricsTable(t).trim().split('\n').length,t.history.length+1)
  }
})

test('label strings stay data, including in the offline HTML and module',async()=>{
  const t=await finish(new TextTrainer(example.map(o=>({...o,label:o.label==='late'?'</script><script>nan()':'early'})),settings))
  const app=await standaloneClassifier(t.exportModel(t.best))
  assert.equal((app.match(/<\/script>/g)??[]).length,1)
  assert.equal(app.includes('</script><script>nan()'),false)
  const raw=app.match(/<script>([\s\S]+)<\/script>/)[1]
  const hash=Buffer.from(await sha256(raw),'hex').toString('base64')
  assert.ok(app.includes("'sha256-"+hash+"'"))
})

test('CLI round trip with non-default architecture and local text, never overwriting an artifact',async()=>{
  await mkdir('work',{recursive:true})
  const key=randomUUID()
  const dir=await mkdtemp('work/classify-'+key)
  const src=dir+'/data.jsonl',project=dir+'/out.fwproject.json',model=dir+'/router.fwmodel.json'
  await writeFile(src,datasetJSONL(example))
  await writeFile(dir+'/questions.txt','early morning\npiano concerto')
  const train=['train',src,'--width','8','--heads','2','--context','12','--epochs','2','--out',project]
  const receipt=await classifyCLI(train)
  assert.doesNotMatch(JSON.stringify(receipt),/night|morning|early|late/)
  await assert.rejects(classifyCLI(train),/never replaced/)
  await classifyCLI(['export',project,'--format','model','--out',model])
  await classifyCLI(['predict',model,'--in',dir+'/questions.txt','--out',dir+'/scores.csv'])
  assert.ok((await readFile(dir+'/scores.csv','utf8')).includes('No known words'))
})

test('always-review labels survive projects, both exported algorithms and the offline runtime',async()=>{
  const run=await finish(tiny())
  const session=new TextSession(run)
  for(const algorithm of ['transformer','bayes']){
    const text='night sky'
    const source=session.snapshot({text,epoch:run.best,algorithm}).answer
    const args={threshold:0,reviewLabel:source.label}
    const model=await readModel(await session.artifact({kind:'model',...args}))
    const before=model.predict(text)
    assert.equal(before.review,true)
    assert.equal(before.reason,'Review label')
    const batch=session.batchPredict({...args,lines:[text,'###']})
    assert.deepEqual(batch.results[0],{text,...before})
    const js=await session.artifact({kind:'module',...args})
    const esm=await import('data:text/javascript;base64,'+Buffer.from(js).toString('base64'))
    assert.deepEqual(esm.predict(text),before)
    assert.equal(esm.reviewLabel,source.label)
    const project=await session.artifact({kind:'project',...args})
    const reopened=await TextSession.load({project})
    assert.equal(reopened.view.reviewLabel,source.label)
    assert.equal(reopened.view.algorithm,algorithm)
    assert.deepEqual(reopened.batchPredict({lines:[text],threshold:0}).results[0],batch.results[0])
    const other=await readModel(await session.artifact({kind:'model',threshold:0,reviewLabel:''}))
    assert.equal(other.predict(text).review,false)
    assert.deepEqual(other.predict(text).probabilities,before.probabilities)
    await assert.rejects(()=>session.artifact({kind:'app',threshold:0,reviewLabel:'missing'}),/label/)
    reopened.close()
  }
  session.close()
})

test('message history matches every stored forward pass and jumps only to observed epochs',async()=>{
  const run=await finish(tiny()),session=new TextSession(run)
  const text='night sky'
  const view=session.snapshot({text,epoch:1})
  const rows=view.probes
  assert.deepEqual(rows.map(r=>r.epoch),[...run.states.keys()])
  for(const row of rows){
    const p=run.predict(text,row.epoch)
    assert.equal(row.top,p.top)
    assert.deepEqual(row.probabilities,p.probabilities)
  }
  const points=[
    {epoch:0,top:0,probabilities:[.6,.4]},
    {epoch:3,top:1,probabilities:[.4,.6]},
    {epoch:4,top:0,probabilities:[.95,.05]}]
  const {first,largest}=messageEvents(points)
  assert.equal(first.before.epoch,0)
  assert.equal(first.after.epoch,3)
  assert.equal(largest.after.epoch,4)
  assert.ok(Math.abs(largest.change-.55)<1e-10)
  assert.equal(messageEvents(rows.slice(0,1)).first,null)
  assert.ok(!progressChart(session.metadata(),view,'message').includes('NaN'))
  assert.deepEqual(session.snapshot({text:'other',epoch:0,algorithm:'bayes'}).probes,[])
  assert.deepEqual(session.snapshot({text,epoch:0}).probes,rows)
  assert.deepEqual(session.snapshot({text:''}).probes,[])
  session.close()
})

test('batch attribution replays Adam, isolates every row and rejects unverifiable comparisons',async()=>{
  const run=await finish(tiny())
  const session=new TextSession(run)
  const original=await saveProject(run)
  let scan=0,omissions=0
  const text='bright morning'
  const {report}=await session.trace({text,epoch:2},p=>{
    if(p.phase==='scan')scan++
    if(p.phase==='omit')omissions++
  })
  assert.equal(scan,run.recipe.batches)
  assert.equal(omissions,report.results.length)
  assert.ok(report.matched)
  assert.equal(report.history.length,run.recipe.batches+1)
  assert.equal(report.before.step+1,report.step)
  assert.equal(report.after.step,report.step)
  assert.deepEqual(report.after.probabilities,report.history.find(p=>p.step===report.step).probabilities)
  for(const r of report.results){
    const changed=run.fork(1,{kind:'omit',row:r.row-1})
    while(changed.state.step<report.step)await changed.advance()
    assert.deepEqual(r.probabilities,changed.predict(text,null).probabilities)
    assert.equal(r.flip,r.top!==report.after.top)
    assert.equal(r.delta,r.probabilities[report.after.top]-report.after.probabilities[report.after.top])
  }
  const last=await session.trace({text,epoch:1,step:run.recipe.batches})
  assert.equal(last.report.results.length,1,'test every row in a short last batch')
  await assert.rejects(()=>session.trace({text,epoch:2,step:1}),/Update/)
  await assert.rejects(()=>session.trace({text:'zyxyq',epoch:1}),/recognized word/)
  await assert.rejects(()=>session.trace({text,epoch:1},()=>{throw Error('cancel')}),/cancel/)
  assert.equal(await saveProject(run),original)
  const v=run.select(1).m[3]
  run.select(1).m[3]=1+v
  await assert.rejects(()=>session.trace({text,epoch:1}),/differs/)
  run.select(1).m[3]=v
  run.trace[0].backend='webgpu'
  await assert.rejects(()=>session.trace({text,epoch:1}),/CPU/)
  run.trace[0].backend='cpu'
  assert.equal(await saveProject(run),original)
  await mkdir('work',{recursive:true})
  const folder=await mkdtemp('work/label-trace-')
  await writeFile(folder+'/messages.txt',text+'\n')
  await writeFile(folder+'/original.fwproject.json',original)
  const proof=await classifyCLI(['trace',folder+'/original.fwproject.json','--in',folder+'/messages.txt','--epoch','2','--out',folder+'/check.json'])
  assert.equal(proof.step,report.step)
  const data=await readFile(folder+'/check.json','utf8')
  assert(!data.includes(text)&&!data.includes('late')&&!data.includes('early'))
  assert.deepEqual(JSON.parse(data),report)
  session.close()
})

test('one skipped target returns on its next visit and changes only the specified update',async()=>{
  const run=await finish(tiny())
  const original=await saveProject(run)
  const text='morning night'
  // Choose the single-row end of the first epoch. Its entire data gradient
  // is zero in this update. Adam momentum and weight decay must still run.
  const step=run.recipe.batches
  const row=classifierOrder(run.train.length,run.settings.seed,0).at(-1)+1
  const args={text,step,row}
  const history=[]
  const report=await followLabel(run,args,p=>{if(p.point)history.push(p.point)})
  assert.deepEqual(history,report.points.slice(1))
  assert.deepEqual(report.checked,[4,8,12,16])
  assert.ok(report.nextExposure>step&&report.nextExposure<=2*step)
  const ref=tiny()
  const recurring=run.fork(0,{kind:'omit',row:row-1})
  const empty=new Float64Array(run.recipe.params)
  const normal=tiny()
  for(let i=1;i<=run.state.step;i++){
    await recurring.advance()
    await normal.advance()
    const before=ref.state
    await ref.advance()
    if(i===step){
      const {state}=optimize(before,{gradient:empty,loss:0},{rng:before.rng,offsets:[]},
        ref.settings.rate,ref.plan.weights.tensors,ref.recipe.spec.tuning)
      assert.deepEqual(state,recurring.state)
      assert.notDeepEqual(state.w,before.w)
      ref.state=state
    }
    if(i<step-1)continue
    const point=report.points[i-step+1]
    assert.equal(point.step,i)
    assert.deepEqual(point.original.probabilities,normal.predict(text,null).probabilities)
    assert.deepEqual(point.altered.probabilities,ref.predict(text,null).probabilities)
    if(i<report.nextExposure)assert.deepEqual(recurring.state,ref.state)
    if(i===report.nextExposure)assert.notDeepEqual(recurring.state,ref.state)
    assert.ok(distance(point.original,point.altered)>=0&&distance(point.original,point.altered)<=1)
  }
  assert.deepEqual(report.points[0].original,report.points[0].altered)
  const batchMiss=row===1?2:1
  await assert.rejects(followLabel(run,{...args,row:batchMiss}),/not part/)
  await assert.rejects(followLabel(run,{...args,row:11}),/training row/)
  await assert.rejects(followLabel(run,args,()=>{throw Error('stopped')}),/stopped/)
  const v=run.select(3).v[11]
  run.select(3).v[11]=2
  await assert.rejects(followLabel(run,args),/diverged/)
  run.select(3).v[11]=v
  assert.equal(await saveProject(run),original)
  await mkdir('work',{recursive:true})
  const dir=await mkdtemp('work/one-label-')
  await writeFile(dir+'/message',text)
  await writeFile(dir+'/original',original)
  const answer=await classifyCLI(['follow',dir+'/original','--in',dir+'/message','--step',String(step),'--row',String(row),'--out',dir+'/report'])
  assert.deepEqual(answer.later,report.later)
  const raw=await readFile(dir+'/report','utf8')
  assert.deepEqual(JSON.parse(raw),report)
  for(const name of [...run.labels,text])assert.ok(!raw.includes('"'+name+'"'))
  run.close()
  ref.close()
  normal.close()
  recurring.close()
})

test('later disagreement periods exclude the intervention and can recur',()=>{
  const points=[false,true,true,false,true,true,true,false,true].map((flip,step)=>
    ({step,original:{top:0},altered:{top:Number(flip)}}))
  assert.deepEqual(differences(points,1),{count:5,first:2,last:8,periods:3})
  assert.deepEqual(differences(points,8),{count:0,first:null,last:null,periods:0})
})

test('return from a resumed fork restores the original predictor selection and cursor',async()=>{
  const run=await finish(tiny())
  const session=new TextSession(run)
  session.choose(2,'bayes')
  await session.fork({epoch:1,treatment:{kind:'rate',rate:.004}})
  await finish(session.run)
  session.choose(4,'transformer')
  const archive=await session.artifact({kind:'project'})
  const copy=await TextSession.load({project:archive})
  assert.deepEqual(copy.original().restore,{epoch:2,algorithm:'bayes'})
  assert.equal(copy.control,null)
  assert.equal(copy.view.algorithm,'bayes')
  assert.equal(copy.view.epoch,2)
  assert.deepEqual(run.state,copy.run.state)
  copy.close()
  session.close()
})
test('inbox history links accept only public steps and map the stored control to every omission',async()=>{
  const source=JSON.parse(await readFile('docs/runs/after.json','utf8'))
  assert.deepEqual(inboxAddress('#build/trace/16/20'),{row:16,at:20})
  for(const address of ['#build/trace/16/8','#build/trace/16/193','#build/trace/16/2000','#build/trace/16/20/private',
    '#build/trace/13/114','#build/trace/0114/17','#build/trace/__proto__/12','#build/trace/16/18?name=secret']){
    assert.equal(inboxAddress(address),null)
    assert.equal(buildPage(address),false)
  }
  assert.deepEqual(inboxAddress('#build/trace'),{})
  const trial=recordedPanel().detail.report
  for(const item of trial.results){
    const read=inboxHistory(source,item.row)
    assert.deepEqual(read.points[1].original.probabilities,trial.after.probabilities)
    assert.deepEqual(read.points[1].altered.probabilities,item.probabilities)
    assert.equal(read.points[1].altered.top,item.top)
    assert.equal(read.end,192)
    assert.equal(read.points.length,184)
    assert.deepEqual(differences(read.points,10),read.later)
    const stops=moments(read)
    assert.ok(stops.every(([n],i)=>n>=10&&n<=192&&(!i||n>stops[i-1][0])))
    assert.ok(!/undefined|NaN|Infinity|<script/.test(gapPlot(read.points)))
  }
  const p=inboxHistory(source,16)
  assert.equal(p.later.first,20)
  assert.equal(p.nextExposure,16)
  assert.equal(p.later.count,1)
  assert.deepEqual(moments(p).map(m=>m[0]),[10,16,20,21,34,192])
  const html=scoreTable(p.points[1].original,p.points[1].altered,['<div>','<script>','x','y'])
  assert.ok(html.includes('&lt;div&gt;')&&!html.includes('<script>'))
})

test('the shared step compares the original message and all eight omitted answers',()=>{
  const {detail,labels}=recordedPanel()
  assert.deepEqual(labels,['Account','Billing','Delivery','Returns'])
  const report=structuredClone(detail.report)
  assert.deepEqual(verifyReplay(report),{values:84,max:0})
  report.results[0].probabilities[0]-=.004
  assert.throws(()=>verifyReplay(report),/tolerance/)
  report.results[0].top=2
  assert.throws(()=>verifyReplay(report),/decision/)
})
