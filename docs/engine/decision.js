// A separate history for each possible intervention date. The endpoint,
// optimizer starting state, sampler and subsequent recipe stay fixed.
import { integer, effectiveRate, requireThat } from './data.js'
import { Laboratory, batchFor, stepFor } from './branches.js'
import { fingerprint, lastState, sides, validPrompt } from './experiment.js'
import { save } from './archive.js'

export const maxWindow = 16
export function windowSize(params, batch, context) {
  // One control pass plus N(N+1)/2 alternate updates. Bound work and
  // retained prior states before running a scan on larger custom models.
  const perStep = Math.max(1, params * batch * context)
  return Math.max(1, Math.min(maxWindow, Math.floor(Math.sqrt(160000000/perStep))))
}

function setup(exp,{side,step,prompt}) {
  const { engine, pair } = exp
  requireThat(pair && sides.includes(side),'Select a trained branch.')
  const other=side==='A'?'B':'A'
  const corpus=pair.treatment?.kind==='corpus'
  requireThat(corpus || (!pair.treatment && pair.rateA!==pair.rateB),
    'Choose a comparison of two learning rates or two training texts.')
  const base=pair[side].rows[0].step
  const at=integer(step,base+1,base+pair[side].rows.length-1,'Step after the fork')-base
  const requested=windowSize(engine.plan.weights.count,engine.spec.batch,engine.spec.context)
  let n=0
  while(n<at && n<requested && pair[side].rows[at-n].backend==='cpu') n++
  requireThat(n>0,'Select a CPU step after the fork. A GPU transition cannot be replayed here.')
  const text=validPrompt(prompt??pair.prompt)
  return {pair,engine,side,other,step,at,base,n,corpus,text,requested}
}

function verifyState(a,b) {
  requireThat(a.step===b.step && a.rng===b.rng && ['w','m','v'].every(k=>
    a[k].length===b[k].length && a[k].every((x,i)=>Object.is(x,b[k][i]))),
    'The control differs from the saved checkpoint. No comparison was kept.')
}

function verifyOrder(actual,row) {
  const offsets=row.update.offsets
  requireThat(actual.length===offsets.length && actual.every((x,i)=>x===offsets[i]),
    'Training windows differ. No comparison was kept.')
}

function measure(engine,state,ids) {
  const {top,probs}=engine.forward(state,ids)
  let second=top===0?1:0
  for(let i=0;i<probs.length;i++) if(i!==top && probs[i]>probs[second]) second=i
  return {step:state.step,hash:fingerprint(state),top,second,probs}
}

export async function decisionScan(exp, options, progress) {
  const {pair,engine,side,other,step,at,base,n,corpus,text,requested}=setup(exp,options)
  const ids=engine.data.encode(text).slice(-engine.spec.context)
  const first=at-n+1, original=pair[side].rows
  const states=[await exp.seek(side,first-1)]
  const baseline=[measure(engine,states[0],ids)]
  const total=n+n*(n+1)/2
  const rows=[]
  let updates=0
  const advance=async (prior,s,i)=>{
    const move=await stepFor(engine,prior,pair['rate'+s],pair[s],i)
    verifyOrder(move.update.offsets,original[i])
    updates++
    if(progress)await progress({updates,total,completed:rows.length})
    return move.state
  }
  // First reconstruct every unedited transition, independently of the
  // saved endpoint. Do not attribute an effect unless the control matches.
  for(let t=first;t<=at;t++){
    const state=await advance(states.at(-1),side,t)
    const point=measure(engine,state,ids)
    requireThat(point.hash===original[t].hash && (text!==pair.prompt || point.top===original[t].top),
      'An original training step could not be reconstructed.')
    baseline.push(point)
    states.push(state)
  }
  verifyState(states.at(-1),await exp.seek(side,at))
  const result=baseline.at(-1)
  const rate=(s,t)=>effectiveRate(pair['rate'+s],base+t,engine.spec.tuning)
  for(let t=first;t<=at;t++){
    const prior=states[t-first]
    let state=prior
    const trace=[]
    let firstChange=null
    for(let i=t;i<=at;i++){
      state=await advance(state,i===t?other:side,i)
      if(i===1) verifyState(state,await exp.seek(other,1))
      requireThat(state.rng===states[i-first+1].rng,'Replay consumed a different random stream.')
      const point=measure(engine,state,ids)
      if(firstChange===null && point.top!==baseline[i-first+1].top) firstChange=point.step
      trace.push({step:point.step,top:point.top,p:point.probs[result.top]})
    }
    const end=measure(engine,state,ids)
    const row={step:base+t,prior:baseline[t-first].hash,originalRate:rate(side,t),changedRate:rate(other,t),
      firstChange,trace,end,flipped:end.top!==result.top,delta:end.probs[result.top]-result.probs[result.top]}
    if(corpus) {
      const before=batchFor(engine,prior.rng,pair[side],t)
      const after=batchFor(engine,prior.rng,pair[other],t)
      const different=(a,b)=>a.reduce((count,v,i)=>count+Number(v!==b[i]),0)
      row.batch={targets:before.y.length,changedInputs:different(before.x,after.x),changedTargets:different(before.y,after.y)}
    }
    rows.push(row)
  }
  return {format:'first-weights/decision-1',pair:exp.active,step,side,other,base,
    prompt:text,vocab:[...engine.vocab],kind:corpus?'batch':'rate',seed:engine.spec.seed,
    rows,baseline,result,updates,requested,from:base+first,flips:rows.filter(row=>row.flipped).map(row=>row.step)}
}

// Build a real child comparison in a separate experiment. Its parent paths
// are read only. Commit just the completed pair after verification and the
// archive size check, so cancellation cannot strand a partially added fork.
export async function keepDecision(exp, options, { progress, observe, prepare }={}) {
  const {pair,side,other,step,at,base,n,corpus,text}=setup(exp,options)
  const change=integer(options.change,step-n+1,step,'Changed step')
  const start=change-base-1
  const count=at-start
  const parent=exp.active
  const original=pair['rate'+side]
  const treatment=corpus?
    {kind:'once',A:pair.treatment[side],B:pair.treatment[other]}:
    {kind:'once',rate:pair['rate'+other]}
  const next=new Laboratory(exp.config)
  next.stem=exp.stem
  next.pairs=exp.pairs.slice()
  next.active=parent
  next.checkBudget()
  await next.fork(side,start,{prompt:text,rateA:original,rateB:original,updates:count,treatment})
  if(observe)observe(next)
  let reference=await exp.seek(side,start)
  for(let j=1;j<=count;j++) {
    const s=j===1?other:side
    const alternative=await stepFor(exp.engine,reference,pair['rate'+s],pair[s],start+j)
    reference=alternative.state
    const [a,b]=await next.advance()
    const previous=pair[side].rows[start+j]
    verifyOrder(a.update.offsets,previous)
    verifyOrder(b.update.offsets,previous)
    requireThat(a.hash===previous.hash,'Control did not reproduce the source branch.')
    verifyState(lastState(next.pair.B),reference)
    if(observe)observe(next)
    if(progress)await progress({updates:j,total:count})
  }
  verifyState(lastState(next.pair.A),await exp.seek(side,at))
  if(options.expected!=null) requireThat(fingerprint(reference)===options.expected,'The selected result has changed.')
  if(prepare)await prepare(next)
  await save(next)
  if(progress)await progress({updates:count,total:count})
  requireThat(exp.pair===pair && exp.pairs.length===next.pairs.length-1,'Experiment changed during replay.')
  exp.active=exp.pairs.push(next.pair)-1
  return exp.pair
}
