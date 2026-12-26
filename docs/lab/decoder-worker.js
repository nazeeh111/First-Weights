import { planDecoder, runDecoder } from '../engine/decoder.js'
import { requireThat } from '../engine/data.js'

let task
async function command(type,{files,lesson}){
  if(type==='plan'){
    task=await planDecoder(files,lesson)
    const {shape,parameters}=task.source
    return {shape,parameters,prompts:task.last.length,positions:task.nodes.length,work:task.work,
      tokens:task.plan.labels.map(x=>x.id)}
  }
  requireThat(type==='measure'&&task,'Select and check your model first.')
  const pack=await runDecoder(task,
    data=>self.postMessage({type:'progress',...data}),
    sample=>self.postMessage({type:'sample',sample}))
  task=null
  return JSON.stringify(pack)
}
self.onmessage=async({data:{type,options,id}})=>{
  try{self.postMessage({id,value:await command(type,options)})}
  catch(error){
    task=null
    const message=error instanceof Error&&!(error instanceof SyntaxError)&&!(error instanceof DOMException)?
      error.message:'Could not read a model file. Select it again and leave the original unchanged.'
    self.postMessage({id,error:message})
  }
}
self.postMessage({type:'started'})
