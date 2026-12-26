import { followLabel } from '../engine/after-label.js'
import { TextSession } from '../engine/text-session.js'
import { requireThat } from '../engine/data.js'

let session,cancelTrace=false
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
    case 'follow':{
      // Runs in an isolated worker. Send real observations in small groups,
      // so a device that trains quickly doesn't flood the rendering thread.
      let last=0,points=[]
      return followLabel(session.run,o,({step,start,end,point})=>{
        if(point)points.push(point)
        if(performance.now()-last<60&&step!==end)return
        self.postMessage({type:'following',step,start,end,points})
        points=[]
        last=performance.now()
      })
    }
    case 'trace':{
      cancelTrace=false
      let last=0
      return session.trace(o,async info=>{
        if(performance.now()-last>35||info.value===info.total){
          last=performance.now()
          self.postMessage({type:'tracing',...info})
          await new Promise(resolve=>setTimeout(resolve,0))
        }
        requireThat(!cancelTrace,'Stopped the analysis. The original is unchanged.')
      })
    }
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
  if(type==='cancelTrace'){cancelTrace=true;self.postMessage({id,value:true});return}
  queue=queue.then(async()=>{
    try{self.postMessage({id,value:await command(type,options)})}
    catch(e){
      const unsafe=e instanceof SyntaxError||e instanceof TypeError||e instanceof DOMException
      self.postMessage({id,error:unsafe?'Could not read this input. Check the format and try again.':e.message})
    }
  })
}
self.postMessage({type:'started'})
