import { channelTrace } from '../engine/channel.js'
import { extraQuestions } from './verification-set.js'
import { ReadoutRun,openLesson,saveLesson,verifyPublic,matchesVela } from '../engine/readout-run.js'
import { requireThat } from '../engine/data.js'

let lesson,shared=false,linkable=false,badge
async function request(type,options){
  if(['public','open','configure'].includes(type)){
    let run,view
    if(type==='open'){
      const restored=await openLesson(options.text)
      run=restored.run
      view=restored.view
    }else{
      const pack=type==='public'?await verifyPublic(options.text,options.badge):lesson.pack
      run=new ReadoutRun(pack,options.config,options.omit)
      run.train(options.view?.pass??0)
      view=run.view(options.view)
    }
    lesson=run
    if(type!=='configure'){
      linkable=type==='public'
      badge=linkable?options.badge:null
      shared=linkable?!badge:await matchesVela(run.pack)
    }
    const {pack,indices,config,omit,A,B,trajectory}=run
    // The view needs prompts and scores only. Keep the vectors and weights
    // on the worker for the lifetime of the lesson.
    const rows=pack.rows.map(({prompt,length,subject,role,scores,top,other})=>({prompt,length,subject,role,scores,top,other}))
    return {shared,linkable,badge,pack:{name:pack.name,model:pack.model,subjects:pack.subjects,labels:pack.labels,rows},
      indices,config,omit,trajectory,view,scales:{A:A.scale,B:B.scale},guards:B.basis}
  }
  requireThat(lesson,'Open a lesson before training.')
  const {side,pass,id,omit}=options
  if(type==='train'){
    lesson.train(pass)
    return lesson.trajectory.slice(options.start,pass+1)
  }
  if(type==='challenge'){
    requireThat(shared,'This check only works on the public lesson.')
    return extraQuestions(lesson,options.text,pass,options.method)
  }
  if(type==='channels')return channelTrace(lesson,options)
  if(type==='read')return lesson.explain(side,pass,id)
  if(type==='without')return lesson.without(side,pass,omit)
  if(type==='save')return saveLesson(lesson,options)
  if(type==='export')return lesson.export(side,pass,shared)
  throw Error('Unknown lesson command.')
}
self.onmessage=async({data:{type,id,options}})=>{
  try {
    const value=await request(type,options)
    self.postMessage({id,value},value instanceof Uint8Array?[value.buffer]:[])
  } catch(err) {
    // JSON.parse messages can echo arbitrary private text.
    self.postMessage({id,error:err instanceof SyntaxError?'Use a valid UTF-8 First Weights lesson or feature file.':err.message})
  }
}
self.postMessage({type:'started'})
