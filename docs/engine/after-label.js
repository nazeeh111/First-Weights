// Compare two temporary copies. Only the loss of one message at one step
// changes. Neither trajectory replaces the user's saved trainer.
import {integer,requireThat} from './data.js'
import {traceAvailability} from './text-trace.js'

function equalState(left,right){
  return left.step===right.step&&left.rng===right.rng&&['w','m','v'].every(key=>
    left[key].length===right[key].length&&left[key].every((v,i)=>Object.is(v,right[key][i])))
}

function measure(model,text){
  const {top,probabilities,used}=model.predict(text,null)
  requireThat(used,'Use a message with at least one recognized word.')
  requireThat(probabilities.every(p=>Number.isFinite(p)&&p>=0&&p<=1)&&
    Math.abs(probabilities.reduce((a,b)=>a+b,0)-1)<1e-5,'Invalid probability in the replay.')
  return {top,probabilities}
}

export function distance(a,b){
  return a.probabilities.reduce((v,p,i)=>v+Math.abs(p-b.probabilities[i]),0)/2
}

export function differences(points,step){
  const changed=points.filter(p=>p.step>step&&p.original.top!==p.altered.top)
  return {count:changed.length,first:changed[0]?.step??null,last:changed.at(-1)?.step??null,
    periods:changed.filter((p,i)=>!i||changed[i-1].step+1!==p.step).length}
}

// Always stop on a saved epoch, so the ordinary history can be checked.
// Bound compute even when users open a large classifier with many epochs.
export function followEnd(run,epoch){
  const {batches,work}=run.recipe
  const count=Math.min(Math.floor(256/batches),Math.floor(1.2e9*run.settings.epochs/work))
  const limit=epoch-1+count
  return Math.max(0,...[...run.states.keys()].filter(n=>n<=limit))*batches
}

export async function followLabel(run,{text,step,row},progress=()=>{}){
  const blocked=traceAvailability(run)
  requireThat(!blocked,blocked)
  const {batches}=run.recipe
  integer(step,1,run.state.step,'Update')
  integer(row,1,run.data.rows.length,'Training row')
  const epoch=Math.ceil(step/batches)
  const begin=epoch-1
  requireThat(run.states.has(begin)&&run.states.has(epoch),'Choose an update between saved epochs.')
  const end=followEnd(run,epoch)
  requireThat(end>=step,'This paired replay exceeds the compute limit.')
  const index=run.data.sets.train.indexOf(row-1)
  requireThat(index>=0,'Choose a training row.')
  const original=run.fork(begin,{kind:'rate',rate:run.settings.rate})
  let altered
  try{
    const target=original.order.indexOf(index)
    requireThat(target>=0&&Math.floor(target/run.settings.batch)+1+begin*batches===step,
      'That row is not part of this update.')
    altered=run.fork(begin,{kind:'omit',row:row-1})
    const points=[],checked=[]
    const sample=()=>({step:original.state.step,original:measure(original,text),altered:measure(altered,text)})
    let nextExposure=null
    while(original.state.step<end){
      const current=original.state.step+1
      requireThat(original.epoch===altered.epoch&&original.batch===altered.batch&&
        original.state.step===altered.state.step,'The two copies lost their place in the run.')
      const lo=original.batch*run.settings.batch
      const batch=original.order.slice(lo,lo+run.settings.batch)
      requireThat(batch.every((v,i)=>v===altered.order[i+lo]),'The two copies have different message order.')
      if(current===step){
        requireThat(batch.includes(index)&&equalState(original.state,altered.state),
          'Different weights or Adam moments before the requested intervention.')
        points.push(sample())
      }else if(current>step&&nextExposure===null&&batch.includes(index))nextExposure=current
      await original.advance()
      await altered.advance()
      // The selected message occurs once in this permutation. Restore its
      // supervision before the next step. Retain both changed moment vectors.
      if(current===step)altered.treatment=null
      if(!original.batch&&run.states.has(original.epoch)){
        requireThat(equalState(original.state,run.select(original.epoch)),
          'The unchanged model diverged from its saved checkpoint. No comparison published.')
        checked.push(current)
      }
      if(current>=step)points.push(sample())
      await progress({step:current,start:begin*batches,end,point:current>=step?points.at(-1):null})
    }
    requireThat(checked.at(-1)===end,'The final control checkpoint was not verified.')
    return {format:'first-weights/after-label-1',row,step,end,checked,nextExposure,
      later:differences(points,step),points}
  }finally{
    original.close()
    altered?.close()
  }
}
