// Numeric output for private sources. A new file is created only on --out.
// No model path, raw prompt or adapter weights are printed to the terminal.
import {openAsBlob} from 'node:fs'
import {resolve} from 'node:path'
import {integer,requireThat} from '../docs/engine/data.js'
import {ReadoutRun,openLesson,saveLesson,verifyPublic,matchesVela,studioHash,studioRoute,
  lessonLimit} from '../docs/engine/readout-run.js'
import {planDecoder,runDecoder} from '../docs/engine/decoder.js'
import {extraQuestions} from '../docs/lab/verification-set.js'

const base='https://nazeeh111.github.io/First-Weights/'
const decimal=value=>{
  requireThat(/^\d+(\.\d+)?$/.test(value),'Choose an ordinary positive decimal.')
  return Number(value)
}
function ids(text,count){
  const values=text.split(',')
  requireThat(values.length<=12&&values.every(x=>/^[1-9]\d?$/.test(x)),'Use comma-separated one-based answer indices.')
  return values.map(v=>integer(Number(v),1,count,'Target')-1)
}

async function files(path){
  requireThat(path,'Choose a local checkpoint with --base.')
  const file=key=>openAsBlob(resolve(path,key))
  return {config:await file('config.json'),weights:await file('model.safetensors'),tokenizer:await file('tokenizer.json')}
}

export async function teachCli({command,input,flags,number},{format,read,writeNew}){
  const report={format,command,source:'file'}
  if(command==='features'){
    const plan=JSON.parse(await read(input,128*1024))
    const task=await planDecoder(await files(flags.base),plan)
    const pack=await runDecoder(task)
    return {...report,parameters:task.source.parameters,positions:task.nodes.length,prompts:task.last.length,
      output:await writeNew(flags.out,JSON.stringify(pack)+'\n')}
  }
  let run,view,trainNew=false
  const hash=input==='vela'?'#studio':input.startsWith(base)?input.slice(base.length):input
  const route=studioRoute(hash)
  const resource=key=>read(new URL('../docs/runs/'+key+'.json',import.meta.url),lessonLimit)
  if(route){
    run=new ReadoutRun(await verifyPublic(await resource(route.badge?'lunar':'vela'),route.badge),route.config,route.omit)
    if(route.view)run.train(route.view.pass)
    view=run.view(route.view)
    report.source=route.badge?'lunar'+route.badge:'vela'
  }else{
    requireThat(!hash.startsWith('#')&&!input.startsWith('https://'),'Use a public #studio link or a local file.')
    const text=await read(input,lessonLimit)
    const restored=await openLesson(text)
    trainNew=restored.featuresOnly===true
    run=restored.run
    view=restored.view
  }
  const {pack}=run
  const side=flags.side??view.side
  const id=integer(number('question',view.id+1),1,pack.rows.length,'Question')-1
  const goal=command==='adapter'?'step':'to'
  const pass=number(goal,trainNew||(route&&!route.view)?view.steps:view.pass)
  const restart=['rank','seed','rate','momentum','targets','omit'].some(k=>flags[k]!=null)
  if(restart){
    const cfg={...run.config}
    if(flags.rank)cfg.rank=number('rank')
    if(flags.seed)cfg.seed=number('seed')
    if(flags.rate)cfg.rate=decimal(flags.rate)
    if(flags.momentum)cfg.momentum=decimal(flags.momentum)
    if(flags.targets)cfg.targets=ids(flags.targets,pack.labels.length)
    const omit=number('omit',run.omit+1)-1
    run=new ReadoutRun(pack,cfg,omit)
  }
  const pair=run.train(pass)
  const cursor=run.view({side,id,pass,steps:Math.max(view.steps,pass)})
  const first=run.trajectory.slice(0,pass+1).find(x=>x.A.answers[id].top!==x.B.answers[id].top)
  const publicPack=route?!route.badge:await matchesVela(pack)
  if(command==='adapter'){
    const zip=run.export(side,pass,publicPack)
    return {...report,side,step:pass,rank:run.config.rank,output:await writeNew(flags.out,zip)}
  }
  report.lesson={step:pass,side,question:id+1,questions:pack.rows.length,
    frozenParameters:pack.model.parameters,rank:run.config.rank,rate:run.config.rate,seed:run.config.seed,
    momentum:run.config.momentum,omitted:run.omit<0?null:run.omit+1,firstSplit:first?.pass??null}
  for(const key of ['A','B']){
    const {answers,metrics}=pair[key]
    const {top,p,goal}=answers[id]
    const {contributions,margin,base}=run.explain(key,pass,id)
    report[key]={top,p,targetProbability:goal,metrics,baseMargin:base,margin,
      terms:contributions.map(({j,value})=>({example:j+1,value}))}
  }
  if(route)report.url=base+studioHash(run.config,cursor,run.omit,route.badge)
  if(flags.test){
    requireThat(publicPack,'The held-out challenge requires the original public prompts.')
    const models=await extraQuestions(run,await resource('velaextra'),pass,flags.test)
    report.transfer=Object.fromEntries(Object.entries(models).map(([name,{hits,drift,changed}])=>
      [name,{velaCorrect:hits,earthChanged:changed,earthDrift:drift,perSet:16}]))
  }
  if(flags.out)report.output=await writeNew(flags.out,await saveLesson(run,cursor)+'\n')
  return report
}
