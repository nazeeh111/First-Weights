// A project contains private examples and full optimizer states. Deployment
// artifacts intentionally take a different path through exportModel().
import { sha256 } from './archive.js'
import { integer, rate, requireThat } from './data.js'
import { textBytes } from './text-data.js'
import { TextTrainer, packFloats, classifierOrder } from './text-trainer.js'

export const projectFormat='first-weights/training-project-1'
export const projectLimit=64*1024*1024

function encode(state){
  return {step:state.step,w:packFloats(state.w),m:packFloats(state.m),v:packFloats(state.v)}
}
function decode(raw,run,step){
  const count=run.recipe.params
  const out={step,rng:run.state.rng}
  requireThat(raw?.step===step,'Missing or misplaced training step.')
  for(const key of ['w','m','v']){
    const text=raw[key]
    requireThat(typeof text==='string'&&text.length===4*Math.ceil(count*4/3),'Incorrect parameter count.')
    const bytes=atob(text)
    requireThat(bytes.length===count*4,'A checkpoint has the wrong size.')
    const view=new DataView(Uint8Array.from(bytes,c=>c.charCodeAt(0)).buffer)
    const a=out[key]=new Float32Array(count)
    for(let i=0;i<count;i++){
      a[i]=view.getFloat32(i*4,true)
      requireThat(Number.isFinite(a[i])&&(key!=='v'||a[i]>=0),'Invalid weights or optimizer buffers.')
    }
  }
  return out
}

function archive(run){
  return {epoch:run.epoch,batch:run.batch,totalLoss:run.totalLoss,history:run.history,
    best:run.best,trace:run.trace,treatment:run.treatment,
    states:[...run.states].map(([epoch,state])=>({epoch,...encode(state)})),
    partial:run.batch?encode(run.state):null}
}

function settingsFor(view,run,control=null){
  const algorithm=view.algorithm??'transformer'
  requireThat(['bayes','transformer'].includes(algorithm),'Check the chosen classifier.')
  const threshold=view.threshold??.65
  requireThat(Number.isFinite(threshold)&&threshold>=0&&threshold<=1,'Invalid review threshold.')
  const epoch=view.epoch??run.epoch
  run.select(epoch)
  const reviewLabel=view.reviewLabel??''
  requireThat(reviewLabel===''||run.labels.includes(reviewLabel),'Choose an existing label for review.')
  const result={algorithm,threshold,epoch,testUsed:view.testUsed===true,...(reviewLabel?{reviewLabel}:{})}
  if(control&&view.original){
    const previous=view.original
    requireThat(Number.isInteger(previous.epoch)&&control.states.has(previous.epoch)&&
      ['transformer','bayes'].includes(previous.algorithm),'Invalid original model selection.')
    result.original={epoch:previous.epoch,algorithm:previous.algorithm}
  }
  return result
}

export async function saveProject(run,control=null,view={}){
  const runs=control?[control,run]:[run]
  requireThat(!!control===!!run.treatment,'Include the original run when saving a fork.')
  if(control)requireThat(control.done&&JSON.stringify(control.data.rows)===JSON.stringify(run.data.rows)&&
    JSON.stringify(control.settings)===JSON.stringify(run.settings),'The fork and original need the same data and architecture.')
  const body={rows:run.data.rows,settings:run.settings,runs:runs.map(archive),view:settingsFor(view,run,control)}
  const text=JSON.stringify({format:projectFormat,digest:await sha256(JSON.stringify(body)),body})
  requireThat(textBytes(text)<=projectLimit,'Project exceeds 64 MiB. Export the selected model instead.')
  return text
}

function finite(n){return Number.isFinite(n)&&n>=0}
function restore(raw,rows,settings,parent){
  const run=new TextTrainer(rows,settings)
  const {batches,stride}=run.recipe
  const {epochs,batch,seed}=run.settings
  const at=integer(raw.epoch,0,epochs,'Epoch')
  const partial=integer(raw.batch,0,at===epochs?0:batches-1,'Batch')
  requireThat(finite(raw.totalLoss)&&(partial>0||raw.totalLoss===0),'Invalid running loss.')
  requireThat(Array.isArray(raw.history)&&raw.history.length===at+1&&
    Array.isArray(raw.states)&&raw.states.length<=at+1,'Incomplete training history.')
  if(parent){
    const t=raw.treatment
    requireThat(t&&parent.done&&t.epoch<epochs&&parent.states.has(t.epoch)&&t.epoch<=at,'Invalid fork point.')
    if(t.kind==='rate')run.treatment={kind:'rate',epoch:t.epoch,rate:rate(t.rate)}
    else {
      requireThat(t.kind==='omit'&&Number.isInteger(t.row)&&rows[t.row]?.split==='train','Invalid omitted example.')
      run.treatment={kind:'omit',epoch:t.epoch,row:t.row}
    }
  }else requireThat(raw.treatment===null,'Missing original run.')
  run.history=raw.history.map((row,i)=>{
    const {epoch,step,loss,accuracy,correct,trainLoss,macroF1,norm,change}=row
    requireThat(i===epoch&&step===i*batches&&[loss,accuracy,macroF1,norm,change].every(finite)&&
      Number.isInteger(correct)&&correct/run.data.sets.validation.length===accuracy&&accuracy<=1&&macroF1<=1&&
      (i?finite(trainLoss):trainLoss===null),'Invalid measured history.')
    return {epoch,step,loss,accuracy,macroF1,trainLoss,correct,norm,change}
  })
  run.best=integer(raw.best,at>0?1:0,at,'Best epoch')
  requireThat(raw.states.length<=Math.ceil(epochs/stride)+3,'Too many checkpoints for this model.')
  const states=new Map()
  for(const entry of raw.states){
    const epoch=integer(entry.epoch,0,at,'Snapshot')
    requireThat(!states.has(epoch),'Two snapshots have the same epoch.')
    const state=decode(entry,run,epoch*batches)
    const expected=epoch===0?run.state:parent&&epoch<=run.treatment.epoch?parent.select(epoch):null
    if(expected)for(const key of ['w','m','v']){
      requireThat(state[key].every((v,i)=>v===expected[key][i]),'The shared weights or optimizer states disagree.')
    }
    states.set(epoch,state)
  }
  requireThat(states.has(0)&&states.has(run.best)&&states.has(at),'The initial, best or most recent state is missing.')
  run.states=states
  run.epoch=at
  run.batch=partial
  run.optimized=batch*partial
  run.totalLoss=raw.totalLoss
  run.order=classifierOrder(run.train.length,seed,at)
  run.state=partial?decode(raw.partial,run,at*batches+partial):run.select(at)
  requireThat(Array.isArray(raw.trace)&&raw.trace.length<=run.state.step,'Invalid device history.')
  if(run.state.step)requireThat(raw.trace[0]?.start===1,'Missing training backend.')
  run.trace=raw.trace.map(({start,backend},i)=>{
    integer(start,1,run.state.step,'Device change')
    requireThat(['cpu','webgpu'].includes(backend)&&(!i||start>raw.trace[i-1].start),'Invalid device transition.')
    return {start,backend}
  })
  for(const epoch of new Set([run.best,at])){
    const measured=run.evaluate('validation',run.select(epoch))
    const saved=run.history[epoch]
    requireThat(measured.correct===saved.correct&&Math.abs(measured.loss-saved.loss)<1e-5,
      'Validation scores for the restored weights disagree with the saved project.')
  }
  return run
}

export async function openProject(text){
  requireThat(typeof text==='string'&&text.length<=projectLimit&&textBytes(text)<=projectLimit,'Choose a project up to 64 MiB.')
  let file
  try{file=JSON.parse(text)}catch{throw Error('Could not read the project JSON.')}
  requireThat(file?.format===projectFormat&&file.body,'Choose a First Weights training project.')
  const {body,digest}=file
  requireThat(digest===await sha256(JSON.stringify(body)),'Project checksum mismatch. Keep the previous file.')
  requireThat(Array.isArray(body.rows)&&Array.isArray(body.runs)&&[1,2].includes(body.runs.length),
    'A training project needs examples and one or two runs.')
  const original=restore(body.runs[0],body.rows,body.settings,null)
  const control=body.runs.length===2?original:null
  const run=control?restore(body.runs[1],body.rows,body.settings,control):original
  return {run,control,view:settingsFor(body.view,run,control)}
}
