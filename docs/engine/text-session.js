import {traceAvailability,traceEpoch} from './text-trace.js'
import { TextTrainer } from './text-trainer.js'
import { saveProject, openProject } from './text-project.js'
import { textRuntime } from './text-runtime.js'
import { standaloneClassifier, metricsTable, moduleFile, writeModel, predictedCSV } from './text-export.js'
import { requireThat, integer } from './data.js'
import { datasetJSONL } from './text-data.js'

const tokenizer=textRuntime()
const simple=({correct,total,accuracy,loss,macroF1})=>({correct,total,accuracy,loss,macroF1})

export class TextSession {
  constructor(run,control=null,view={}){
    this.run=run
    this.control=control
    this.view={epoch:run.epoch,threshold:.65,algorithm:'transformer',testUsed:false,reviewLabel:'',...view}
    this.probes=new WeakMap()
    this.reports=new WeakMap()
  }
  static async load({rows,settings,project}){
    if(project!==undefined){
      const {run,control,view}=await openProject(project)
      return new TextSession(run,control,view)
    }
    return new TextSession(new TextTrainer(rows,settings))
  }
  close(){
    this.run.close()
    this.control?.close()
  }
  report(run,epoch,split='validation'){
    const state=run.select(epoch)
    if(!this.reports.has(state))this.reports.set(state,{})
    const cache=this.reports.get(state)
    return cache[split]??=run.evaluate(split,state)
  }
  metadata(){
    const {run}=this
    const {settings,recipe,data}=run
    const {params,batches,steps,stride}=recipe
    const {labels,counts,duplicates,sets,auto}=data
    return {settings,params,batches,steps,stride,labels,counts,duplicates,auto,
      vocabulary:recipe.lexicon.length,rows:data.rows.length,
      train:sets.train.length,validation:sets.validation.length,test:sets.test.length,
      shortened:sets.train.filter(i=>run.rows[i].truncated).length,
      treatment:run.treatment,reviewLabel:this.view.reviewLabel,threshold:this.view.threshold,testUsed:this.view.testUsed}
  }
  // The worker yields between bounded groups of updates. Pause stops sending
  // groups, so an in-flight update commits either completely or not at all.
  async advance({fast=false}={}){
    const {run}=this
    const start=performance.now()
    let n=0
    while(!run.done&&n++<32){
      if(await run.advance())break
      if(performance.now()-start>=(fast?110:34))break
    }
    if(run.done)run.close()
    return {done:run.done,batch:run.batch,step:run.state.step}
  }
  choose(epoch,algorithm){
    this.run.select(epoch)
    requireThat(['transformer','bayes'].includes(algorithm),'Choose a model.')
    this.view.epoch=epoch
    this.view.algorithm=algorithm
  }
  trajectory(message){
    const series=[]
    for(const [epoch,state] of this.run.states){
      let row=this.probes.get(state)
      if(!row||row.message!==message){
        const {top,probabilities}=this.run.predict(message,epoch)
        row={message,point:{epoch,top,probabilities}}
        this.probes.set(state,row)
      }
      series.push(row.point)
    }
    return series
  }
  snapshot({text='',epoch,algorithm='transformer',live=false,explain=false}={}){
    const {run,control}=this
    const index=epoch??run.epoch
    this.choose(index,algorithm)
    const report=this.report(run,index)
    const current=live?null:index
    const bayes=algorithm==='bayes'
    const predict=value=>bayes?run.predictBaseline(value):run.predict(value,current)
    const answer=bayes?run.predictBaseline(text,explain):run.predict(text,current,explain)
    const words=tokenizer.words(text)
    // The horizontal coordinate is an actual prefix length, never a
    // synthetic frame. Include the rightmost prefix even for long messages.
    const lengths=[]
    for(let i=0;i<Math.min(11,words.length);i++){
      const value=words.length<=11?i+1:1+Math.round(i*(words.length-1)/10)
      lengths.push(value)
    }
    const prefixes=lengths.map(length=>{
      const p=length===words.length?answer:predict(words.slice(0,length).join(' '))
      return {length,word:words[length-1],probabilities:p.probabilities,top:p.top,
        matched:p.matched,words:p.words,truncated:p.truncated,used:p.used}
    })
    const point=run.history[index]
    const reference=control?.states.has(index)?control.predict(text,index):null
    const latest=run.history.at(-1)
    const probes=words.length&&!bayes?this.trajectory(text):[]
    return {index,live,algorithm,traceLimit:traceAvailability(run),answer,prefixes,probes,best:run.best,available:[...run.states.keys()],
      trained:run.epoch,batch:run.batch,step:run.state.step,done:run.done,history:run.history,
      orderStep:point.step,backend:run.trace.at(-1)?.backend??run.backend,warning:run.warning,
      baseline:simple(report.baseline),validation:simple(report),point,reference,
      original:control?.history[index],prior:control?.history,latest}
  }
  async trace(options,progress){
    const report=await traceEpoch(this.run,options,progress)
    const examples=report.results.map(r=>this.run.data.rows[r.row-1])
    return {report,examples}
  }
  async fork({epoch,treatment}){
    requireThat(!this.control,'Return to the original before trying a new change.')
    const next=this.run.fork(epoch,treatment)
    this.view.original={epoch:this.view.epoch,algorithm:this.view.algorithm}
    this.control=this.run
    this.run=next
    this.reports=new WeakMap()
    this.choose(epoch,'transformer')
    return this.metadata()
  }
  original(){
    requireThat(this.control,'Open a fork first.')
    this.run.close()
    this.run=this.control
    this.control=null
    const restore=this.view.original??{epoch:this.run.best,algorithm:'transformer'}
    delete this.view.original
    this.choose(restore.epoch,restore.algorithm)
    return {...this.metadata(),restore}
  }
  review({split='validation',wrong=false,from=0,expected,predicted}={}){
    requireThat(['validation','test'].includes(split),'Choose validation or test.')
    const {run,view}=this
    if(split==='test'){
      requireThat(run.done&&run.data.sets.test.length,'Finish training before checking the reserved test rows.')
      view.testUsed=true
    }
    const report=this.report(run,view.epoch,split)
    const score=view.algorithm==='bayes'?report.baseline:report
    const filtered=score.results.filter(r=>(!wrong||r.expected!==r.top)&&
      (expected==null||r.expected===expected)&&(predicted==null||r.top===predicted))
    integer(from,0,filtered.length,'Page')
    const rows=filtered.slice(from,from+40).map(row=>({...row,text:run.data.rows[row.row].text}))
    const {results,baseline,...metrics}=score
    return {rows,from,count:filtered.length,metrics,split}
  }
  trainingRows({from=0,query=''}={}){
    const {data}=this.run
    const q=query.trim().toLowerCase()
    const list=data.sets.train.filter(i=>!q||data.rows[i].text.toLowerCase().includes(q))
    integer(from,0,list.length,'Page')
    return {from,count:list.length,rows:list.slice(from,from+40).map(i=>({...data.rows[i],row:i}))}
  }
  async artifact({kind,threshold=this.view.threshold,reviewLabel=this.view.reviewLabel}){
    const {run,view}=this
    requireThat(Number.isFinite(threshold)&&threshold>=0&&threshold<=1,'Use a review threshold from 0 to 100%.')
    requireThat(!reviewLabel||run.labels.includes(reviewLabel),'Select a label for review.')
    view.reviewLabel=reviewLabel
    view.threshold=threshold
    if(kind==='project')return saveProject(run,this.control,view)
    if(kind==='data')return datasetJSONL(run.data.rows)
    if(kind==='metrics')return metricsTable(run)
    const model=run.exportModel(view.epoch,threshold,view.algorithm)
    if(reviewLabel)model.reviewLabel=reviewLabel
    if(kind==='model')return writeModel(model)
    if(kind==='module')return moduleFile(model)
    requireThat(kind==='app','Choose an export format.')
    return standaloneClassifier(model)
  }
  batchPredict({lines,threshold,reviewLabel=this.view.reviewLabel}){
    const {run,view}=this
    requireThat(Array.isArray(lines)&&lines.length<=50,'Process up to 50 messages at a time.')
    const model=tokenizer.open({...run.exportModel(view.epoch,threshold,view.algorithm),reviewLabel})
    const results=lines.map(text=>({text,...model.predict(text)}))
    return {results,csv:predictedCSV(results)}
  }
}
