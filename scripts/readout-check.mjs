// Build the same two PEFT files as Studio and retain the predictions needed
// to verify both optimizers and the exported adapters against a full decoder.
import {mkdir,readFile,writeFile} from 'node:fs/promises'
import {ReadoutRun,verifyPublic,lessonSteps} from '../docs/engine/readout-run.js'

const publicText=await readFile('docs/runs/vela.json','utf8')
const pinned=await verifyPublic(publicText)
const dir='work/readout-check'
await mkdir(dir,{recursive:true})
async function measure(pack,prefix){
  const run=new ReadoutRun(pack)
  run.train(lessonSteps)
  const result={settings:run.config,steps:lessonSteps}
  for(const side of ['A','B']){
    const zip=run.export(side,lessonSteps,true)
    await writeFile(dir+'/'+prefix+side+'.zip',zip,{flag:'wx'})
    const {output}=run.states[side][0]
    result[side]={initial:[...output],scale:run[side].scale,history:run.trajectory.map(pair=>{
      const {metrics,gradient,answers}=pair[side]
      return {loss:metrics.teach.loss,gradient,
        rows:answers.map((a,id)=>({logits:run.explain(side,pair.pass,id).logits,probs:a.probs,top:a.top,p:a.p,rest:a.rest}))}
    })}
  }
  await writeFile(dir+'/'+prefix+'.json',JSON.stringify(result),{flag:'wx'})
}
await measure(pinned,'public')
if(process.argv.includes('--fresh'))await measure(JSON.parse(await readFile('work/vela.json','utf8')),'fresh')
