import { TextSession } from '../engine/text-session.js'
import { requireThat } from '../engine/data.js'

let session
async function command(type,o){
  if(type==='prepare'){
    const next=await TextSession.load(o)
    if(o.testUsed)next.view.testUsed=true
    const meta=next.metadata()
    const snapshot=next.snapshot({text:o.prompt,...next.view})
    session?.close()
    session=next
    return {meta,snapshot}
  }
  requireThat(session,'Open a training dataset first.')
  switch(type){
    case 'start':{
      if(o.backend==='webgpu')await session.run.enableGPU()
      else session.run.close()
      return {backend:session.run.backend,warning:session.run.warning}
    }
    case 'pause': session.run.close();return true
    case 'advance':{
      const {done}=await session.advance(o)
      return session.snapshot({text:o.text,epoch:done?session.run.best:session.run.epoch,live:!done})
    }
    case 'inspect':return session.snapshot(o)
    case 'review':return session.review(o)
    case 'rows':return session.trainingRows(o)
    case 'data':return session.run.data.rows
    case 'fork':return session.fork(o)
    case 'original':return session.original()
    case 'export':return session.artifact(o)
    case 'predict':return session.batchPredict(o)
    default:throw Error('Unknown model action.')
  }
}
let queue=Promise.resolve()
self.onmessage=({data:{type,id,options}})=>{
  queue=queue.then(async()=>{
    try{self.postMessage({id,value:await command(type,options)})}
    catch(e){
      const unsafe=e instanceof SyntaxError||e instanceof TypeError||e instanceof DOMException
      self.postMessage({id,error:unsafe?'Could not read this input. Check the format and try again.':e.message})
    }
  })
}
self.postMessage({type:'started'})
