// One isolated question: keeping the batch and its denominator fixed, did
// removing a single label alter this update enough to change the winner?
import {effectiveRate,integer,requireThat} from './data.js'

function sameState(a,b){
  return a.step===b.step&&a.rng===b.rng&&['w','m','v'].every(key=>
    a[key].length===b[key].length&&a[key].every((v,i)=>Object.is(v,b[key][i])))
}

function reading(run,text){
  const {top,probabilities,used}=run.predict(text,null)
  requireThat(used,'Type a message with a recognized word before tracing a step.')
  return {step:run.state.step,top,probabilities}
}

function change(a,b){
  return b.probabilities.reduce((sum,p,i)=>sum+Math.abs(p-a.probabilities[i]),0)/2
}

export function traceAvailability(run){
  if(!run.done)return 'Finish training to inspect individual updates.'
  if(run.treatment)return 'Return to the original model to inspect an update.'
  if(run.trace.some(t=>t.backend!=='cpu'))return 'This exact replay needs a run trained entirely on CPU.'
  const {work,batches}=run.recipe
  if(batches>96||work/run.settings.epochs*(run.settings.batch+1)>1.2e9)
    return 'This run exceeds the single-update replay budget. Try fewer examples or a smaller model.'
  return ''
}

function updateDetail(run){
  const {loss,norm,clip,change,largest}=run.updates
  const tensor=run.plan.weights.tensors.find(t=>t.start<=largest.index&&largest.index<t.start+t.size)
  return {loss,norm,clip,change,largest:{...largest,tensor:tensor.name,offset:largest.index-tensor.start},
    rate:effectiveRate(run.settings.rate,run.state.step,run.recipe.spec.tuning)}
}

export async function traceEpoch(run,{text,epoch,step},progress=()=>{}){
  const reason=traceAvailability(run)
  requireThat(!reason,reason)
  integer(epoch,1,run.epoch,'Epoch')
  const begin=epoch-1
  requireThat(run.states.has(begin)&&run.states.has(epoch),'This needs two consecutive retained epochs.')
  const expected=run.select(epoch)
  if(step!=null)integer(step,run.select(begin).step+1,expected.step,'Update')
  const scan=run.fork(begin,{kind:'rate',rate:run.settings.rate})
  const history=[reading(scan,text)]
  let first=null,biggest=null,chosen=null
  const {batches}=run.recipe
  const rowIds=cursor=>cursor.order.slice(cursor.batch*cursor.settings.batch,(cursor.batch+1)*cursor.settings.batch)
    .map(i=>cursor.data.sets.train[i])
  try{
    while(scan.epoch<epoch){
      const state=scan.state,rows=rowIds(scan)
      await scan.advance()
      const before=history.at(-1),after=reading(scan,text)
      history.push(after)
      const magnitude=change(before,after)
      const point={before,after,state,rows,magnitude,update:updateDetail(scan)}
      if(!first&&before.top!==after.top)first=point
      if(!biggest||magnitude>biggest.magnitude)biggest=point
      if(after.step===step)chosen=point
      await progress({phase:'scan',value:history.length-1,total:batches})
    }
    // Check Adam moments and initialization/sampler state as well as weights.
    requireThat(sameState(scan.state,expected),'Replay differs from the saved checkpoint. No intervention reported.')
    const {before,after,state,rows,update}=chosen??first??biggest
    const results=[]
    for(const row of rows){
      // An epoch is a permutation of the training set. This row appears
      // exactly once. Stop immediately after its step and verify the entire
      // incoming state against the unchanged replay before applying it.
      const trial=run.fork(begin,{kind:'omit',row})
      try{
        while(trial.state.step<before.step){
          await trial.advance()
          if(trial.batch%8===0)await progress({phase:'omit',value:results.length,total:rows.length})
        }
        requireThat(sameState(state,trial.state)&&rowIds(trial).every((id,i)=>id===rows[i]),
          'The omitted row would start from a different batch or optimizer state.')
        await trial.advance()
        const result=reading(trial,text)
        const delta=result.probabilities[after.top]-after.probabilities[after.top]
        results.push({row:row+1,expected:run.rows[row].target,top:result.top,delta,
          probabilities:result.probabilities,flip:result.top!==after.top,gradientNorm:trial.updates.norm})
        await progress({phase:'omit',value:results.length,total:rows.length})
      }finally{trial.close()}
    }
    return {format:'first-weights/label-trace-1',epoch,step:after.step,before,after,history,update,results,
      first:first?.after.step??null,biggest:biggest.after.step,matched:true}
  }finally{scan.close()}
}
