#!/usr/bin/env node
// Reuse the browser trainer and artifact formats. Console reports exclude
// raw messages, labels, paths and private model parameters.
import { readFile, stat, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { requireThat, integer } from '../docs/engine/data.js'
import { textBytes, datasetLimit, datasetJSONL, prepareDataset } from '../docs/engine/text-data.js'
import { followLabel } from '../docs/engine/after-label.js'
import { traceEpoch } from '../docs/engine/text-trace.js'
import { TextTrainer } from '../docs/engine/text-trainer.js'
import { openProject, saveProject, projectLimit } from '../docs/engine/text-project.js'
import { standaloneClassifier, metricsTable, moduleFile, readModel, writeModel,
  modelLimit, predictedCSV } from '../docs/engine/text-export.js'
import { inboxCSV } from '../docs/lab/text-sample.js'

const usage=`First Weights · text classifier (Node 22.14+)
  node scripts/classify.mjs sample --out inbox.csv
  node scripts/classify.mjs prepare demo|DATA --out training.examples.jsonl
  node scripts/classify.mjs train demo|DATA --out FILE [--epochs N] [--stop N]
    [--rate R] [--seed N] [--batch N] [--width N] [--heads N] [--layers N] [--context N]
  node scripts/classify.mjs resume PROJECT --out FILE [--stop N]
  node scripts/classify.mjs fork PROJECT --from EPOCH (--rate R | --omit ROW) --out FILE
  node scripts/classify.mjs trace PROJECT --in MESSAGE_FILE --epoch N [--step UPDATE] --out FILE
  node scripts/classify.mjs follow PROJECT --in MESSAGE_FILE --step UPDATE --row ROW --out FILE
  node scripts/classify.mjs evaluate PROJECT [--split validation|test] [--epoch best|last|N]
  node scripts/classify.mjs export PROJECT --format app|module|model|metrics|data --out FILE [--review-label LABEL]
  node scripts/classify.mjs predict MODEL --in LINES --out CSV [--threshold 0.65]
For evaluate and export, --model transformer|bayes selects an algorithm, --branch original|fork
selects a run, and --epoch defaults to best validation loss. Row numbers are one-based
after duplicates are removed. DATA is CSV, TSV or JSONL with text, label and optional split.
PROJECT includes private examples. The app, module and model contain weights and label names.
Output files must be new. The test split is for final scoring only.`
const options={
  sample:['out'],prepare:['out'],train:['out','epochs','stop','rate','seed','batch','width','heads','layers','context'],
  resume:['out','stop'],follow:['in','step','row','out'],trace:['in','epoch','step','out'],fork:['out','from','rate','omit'],evaluate:['branch','epoch','model','split'],
  export:['branch','epoch','model','threshold','format','out','review-label'],predict:['in','out','threshold']
}
function parse(argv){
  const [command,...args]=argv
  requireThat(Object.hasOwn(options,command),'Use --help to list commands.')
  const file=command!=='sample'&&args.shift(),flags=Object.create(null)
  if(command!=='sample')requireThat(file&&!file.startsWith('--'),'Choose a data or model file.')
  for(let i=0;i<args.length;i+=2){
    const s=args[i],key=s.slice(2),val=args[i+1]
    requireThat(s.startsWith('--')&&options[command].includes(key)&&!Object.hasOwn(flags,key)&&
      val&&!val.startsWith('--'),'Check flags, values and duplicates with --help.')
    flags[key]=val
  }
  if(command!=='evaluate')requireThat(flags.out,'Specify a new file using --out.')
  return {command,file,flags}
}
async function input(file,limit){
  try{
    const info=await stat(file)
    requireThat(info.isFile()&&info.size>0&&info.size<=limit,'Check the input size.')
    const bytes=await readFile(file)
    requireThat(bytes.length===info.size,'The file changed while reading.')
    return new TextDecoder('utf-8',{fatal:true}).decode(bytes)
  }catch{throw Error('Choose a nonempty UTF-8 file up to '+limit+' bytes.')}
}
function number(val){
  requireThat(/^(?:\d+(?:\.\d+)?|\.\d+)(?:e-?\d+)?$/i.test(val),'Check the numerical arguments.')
  const v=Number(val)
  requireThat(Number.isFinite(v),'Choose a finite number.')
  return v
}
async function output(path,contents){
  try{await writeFile(path,contents,{flag:'wx',mode:0o600})}
  catch{throw Error('Choose a new output file in a writable folder. Existing files are never replaced.')}
  return textBytes(contents)
}
function summary(score){
  const {accuracy,macroF1,loss,correct,total}=score
  return {accuracy,macroF1,loss,correct,total}
}

export async function classifyCLI(argv){
  const {command,file,flags}=parse(argv)
  const report={format:'first-weights/classify-cli-1',command}
  if(command==='sample')return {...report,bytes:await output(flags.out,inboxCSV)}
  if(command==='prepare'){
    const data=prepareDataset(file==='demo'?inboxCSV:await input(file,datasetLimit))
    const {train,validation,test}=data.sets
    return {...report,rows:data.rows.length,train:train.length,validation:validation.length,test:test.length,
      bytes:await output(flags.out,datasetJSONL(data.rows))}
  }
  if(command==='predict'){
    requireThat(flags.in,'Supply a UTF-8 text file with one message per line using --in.')
    const model=await readModel(await input(file,modelLimit))
    const lines=(await input(flags.in,datasetLimit)).split(/\r?\n/g).map(v=>v.trim()).filter(Boolean)
    requireThat(lines.length>0&&lines.length<=10000,'Use 1 to 10,000 nonempty lines.')
    const threshold=flags.threshold===undefined?model.threshold:number(flags.threshold)
    const rows=lines.map(text=>({text,...model.predict(text,threshold)}))
    return {...report,scored:rows.length,review:rows.filter(row=>row.review).length,
      bytes:await output(flags.out,predictedCSV(rows))}
  }
  let run,control=null,view={}
  if(command==='train'){
    const data=file==='demo'?inboxCSV:await input(file,datasetLimit)
    const settings={}
    for(const key of options.train.slice(1))if(key!=='stop'&&flags[key]!=null)settings[key]=number(flags[key])
    run=new TextTrainer(data,settings)
  }else({run,control,view}=await openProject(await input(file,projectLimit)))
  if(command==='trace'||command==='follow'){
    requireThat(flags.in,'Supply a UTF-8 file with one message using --in.')
    const text=(await input(flags.in,datasetLimit)).trim()
    requireThat(text&&!/[\r\n]/.test(text),'Supply exactly one nonempty message.')
    if(command==='follow'){
      requireThat(flags.step&&flags.row,'Use --step and --row to skip a single training label.')
      const proof=await followLabel(run,{text,step:number(flags.step),row:number(flags.row)})
      return {...report,step:proof.step,end:proof.end,checked:proof.checked,later:proof.later,
        bytes:await output(flags.out,JSON.stringify(proof)+'\n')}
    }
    requireThat(flags.epoch,'Specify the training epoch using --epoch.')
    const proof=await traceEpoch(run,{text,epoch:number(flags.epoch),step:flags.step==null?undefined:number(flags.step)})
    return {...report,step:proof.step,epoch:proof.epoch,first:proof.first,matched:proof.matched,
      omissions:proof.results.length,flips:proof.results.filter(r=>r.flip).length,
      bytes:await output(flags.out,JSON.stringify(proof)+'\n')}
  }
  if(command==='fork'){
    requireThat(!control&&flags.from!=null&&!!flags.omit!==!!flags.rate,'Use --from and either --rate or --omit on a finished original project.')
    control=run
    run=control.fork(number(flags.from),flags.rate?{kind:'rate',rate:number(flags.rate)}:{kind:'omit',row:number(flags.omit)-1})
  }
  if(['train','resume','fork'].includes(command)){
    const end=integer(flags.stop==null?run.settings.epochs:number(flags.stop),1,run.settings.epochs,'Stop epoch')
    requireThat(end>run.epoch,'Choose a later epoch than the saved one.')
    while(run.epoch<end)await run.advance()
    const data=await saveProject(run,control,{...view,epoch:run.epoch})
    return {...report,epochs:run.epoch,steps:run.state.step,best:run.best,parameters:run.recipe.params,
      validation:summary(run.evaluate('validation',run.select(run.best))),bytes:await output(flags.out,data)}
  }
  if(flags.branch==='original'&&control)run=control
  else requireThat(!flags.branch||flags.branch==='original'||flags.branch==='fork'&&control,'Select an available branch.')
  const epoch=flags.epoch==null||flags.epoch==='best'?run.best:flags.epoch==='last'?run.epoch:number(flags.epoch)
  const algorithm=flags.model??'transformer'
  requireThat(['transformer','bayes'].includes(algorithm),'Use transformer or bayes.')
  const state=run.select(epoch)
  if(command==='evaluate'){
    const split=flags.split??'validation'
    requireThat(['validation','test'].includes(split),'Use validation or test.')
    const result=run.evaluate(split,state)
    return {...report,algorithm,split,epoch:algorithm==='bayes'?null:epoch,
      ...summary(algorithm==='bayes'?result.baseline:result),
      ...(split==='test'?{note:'Repeated evaluation of these rows is not a fresh test.'}:{})}
  }
  const kind=flags.format
  let data
  if(kind==='metrics')data=metricsTable(run)
  else if(kind==='data')data=datasetJSONL(run.data.rows)
  else{
    const model=run.exportModel(epoch,flags.threshold==null?view.threshold:number(flags.threshold),algorithm)
    if(flags['review-label']||view.reviewLabel)model.reviewLabel=flags['review-label']??view.reviewLabel
    requireThat(['app','model','module'].includes(kind),'Choose app, model, module, data or metrics.')
    data=kind==='app'?await standaloneClassifier(model):kind==='module'?moduleFile(model):await writeModel(model)
  }
  return {...report,kind,bytes:await output(flags.out,data)}
}

if(process.argv[1]&&pathToFileURL(resolve(process.argv[1])).href===import.meta.url){
  const args=process.argv.slice(2)
  if(!args.length||args[0]==='--help')console.log(usage)
  else try{console.log(JSON.stringify(await classifyCLI(args),null,2))}
  catch(error){
    console.error(error instanceof SyntaxError||error instanceof TypeError||error instanceof DOMException?
      'Could not read this input. Check the data or project format.':error.message)
    process.exitCode=1
  }
}
