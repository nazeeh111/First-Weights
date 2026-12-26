// node research/text-benchmark.mjs work/clinc.json work/new-report.json
import {readFile,writeFile} from 'node:fs/promises'
import {createHash} from 'node:crypto'
import {cpus} from 'node:os'
import assert from 'node:assert/strict'
import {TextTrainer} from '../docs/engine/text-trainer.js'
import {textRuntime} from '../docs/engine/text-runtime.js'
import {scoreLabels} from '../docs/engine/text-data.js'
const [file,out,mode]=process.argv.slice(2)
assert(mode===undefined||mode==='--other')
const other=mode==='--other'
assert(file&&out,'Supply the pinned CLINC data_full.json and a new report path')
const intents=['book_flight','flight_status','lost_luggage','carry_on','book_hotel','car_rental','restaurant_reservation','restaurant_suggestion','directions','traffic']
const hash=bytes=>createHash('sha256').update(bytes).digest('hex')
const raw=await readFile(file)
assert.equal(hash(raw),'36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0')
const all=JSON.parse(raw)
const rows=['train','val','test'].flatMap(split=>all[split].filter(([,y])=>intents.includes(y))
  .map(([text,label])=>({text,label,split:split==='val'?'validation':split})))
const sources={}
for(const name of ['research/text-protocol.md','research/text-benchmark.mjs',...['text-data','text-runtime','text-trainer','graph','cpu','model','data'].map(k=>'docs/engine/'+k+'.js')])
  sources[name]=hash(await readFile(name))
assert.equal(rows.length,1500)
assert.equal(all.oos_test.length,1000)
if(other){
  sources['research/text-review.md']=hash(await readFile('research/text-review.md'))
  assert.equal(all.oos_train.length,100)
  rows.push(...all.oos_train.map(([text])=>({text,label:'Other',split:'train'})))
  intents.push('Other')
}
const runtime=textRuntime()
const report={fileSHA256:hash(raw),sources,device:{cpu:cpus()[0]?.model,node:process.version,os:process.platform,arch:process.arch},
  intents:intents.slice().sort(),columns:['label','winner','score','matched','words','truncated','scoreReview','coverageReview',...(other?['policyReview']:[]),'targetProbability'],runs:[]}
function summarize(data,key){
  const accept=data.slice(0,300).filter(row=>!row[key])
  const good=accept.filter(([a,b])=>a===b).length
  const oos=data.slice(300)
  const rejected=oos.filter(row=>row[key]).length
  return {accepted:accept.length,correct:good,acceptedAccuracy:accept.length?good/accept.length:null,coverage:accept.length/300,
    rejectedOOS:rejected,oosRate:rejected/oos.length}
}
for(const seed of [17,42,151]){
  const start=performance.now(),t0=process.cpuUsage()
  const t=new TextTrainer(rows,{seed})
  assert.deepEqual(t.labels,report.intents)
  assert.deepEqual(t.settings,{context:24,width:24,heads:3,layers:1,batch:8,seed,epochs:16,rate:.006})
  assert.deepEqual(Object.values(t.data.sets).map(ids=>ids.length),[other?1100:1000,200,300])
  assert.equal(t.data.duplicates,0)
  const compiled=performance.now(),t1=process.cpuUsage()
  while(!t.done){
    if(await t.advance())console.log('validation',seed,t.epoch,t.history.at(-1).correct)
  }
  const train=process.cpuUsage(t1)
  const result={seed,params:t.recipe.params,epoch:t.best,steps:t.state.step,validation:t.history,
    setupMs:compiled-start,setupCpuMs:(t1.user-t0.user+t1.system-t0.system)/1000,
    trainAndValidateCpuMs:(train.user+train.system)/1000,trainAndValidateMs:performance.now()-compiled,
    algorithms:{}}
  for(const kind of ['transformer','bayes']){
    const then=performance.now()
    const model=t.exportModel(t.best,.65,kind)
    if(other)model.reviewLabel='Other'
    const api=runtime.open(model)
    const test=t.data.sets.test
    const data=[]
    let loss=0,agreement=0
    for(let j=0;j<1300;j++){
      const text=j<300?rows[test[j]].text:all.oos_test[j-300][0]
      const label=j<300?t.labels.indexOf(rows[test[j]].label):-1
      const pred=api.predict(text),id=t.labels.indexOf(pred.label)
      if(j<300){
        const orig=kind==='bayes'?t.predictBaseline(text):t.predict(text,t.best)
        assert.deepEqual(pred.probabilities,orig.probabilities)
        assert.equal(id,orig.top)
        agreement++
        loss-=Math.log(pred.probabilities[label])
      }
      const scoreReview=!pred.used||pred.truncated||pred.score<.65
      const coverageReview=scoreReview||pred.matched*2<pred.words
      assert.equal(pred.review,coverageReview||(other&&pred.label==='Other'))
      data.push([label,id,pred.score,pred.matched,pred.words,+pred.truncated,+scoreReview,+coverageReview,
        ...(other?[+pred.review]:[]),j<300?pred.probabilities[label]:null])
    }
    const selected=data.slice(0,300)
    const {accuracy,macroF1,correct,matrix}=scoreLabels(selected.map(r=>r[0]),selected.map(r=>r[1]),t.labels.length)
    const item={accuracy,macroF1,loss:loss/300,correct,matrix,agreement,score:summarize(data,6),coverage:summarize(data,7),
      ...(other?{policy:summarize(data,8)}:{}),
      scoreAndVerifyMs:performance.now()-then,modelBytes:Buffer.byteLength(JSON.stringify(model))}
    console.log(seed,kind,JSON.stringify({...item,matrix:undefined}))
    result.algorithms[kind]={...item,data}
  }
  report.runs.push(result)
}
await writeFile(out,JSON.stringify(report)+'\n',{flag:'wx'})
