// One model, unmodified sampling, plus two disposable counterfactual states
// per branch date. No gradient from a test prompt ever enters an optimizer.
import { Laboratory } from './branches.js'
import { lastState, fingerprint } from './experiment.js'
import { integer, requireThat } from './data.js'

const identical=(a,b)=>a.length===b.length && a.every((v,i)=>Object.is(v,b[i]))

export async function dateStudy(config,prompts,checkpoint) {
  requireThat(Array.isArray(prompts) && prompts.length===24 && new Set(prompts).size===24,
    'Use the 24 matched evaluation prompts.')
  const exp=new Laboratory(config)
  const {engine}=exp
  integer(config.updates,32,32,'Post-fork updates')
  requireThat(!config.treatment && config.warmup===128 && config.rateA===.001 && config.rateB===.005,
    'Use the registered copying recipe.')
  const inputs=prompts.map(p=>{
    const ids=engine.data.encode(p)
    requireThat(ids.length===7 && !ids.includes(0),'Unknown test input.')
    return ids
  })
  const steps=[]
  const initial=fingerprint(lastState(exp.stem))
  for(let step=1;step<=160;step++) {
    const before=exp.pair && lastState(exp.pair.B)
    const [a,b]=await exp.advance()
    if(checkpoint)await checkpoint(step)
    if(step<=128)continue
    const stateA=lastState(exp.pair.A)
    const stateB=lastState(exp.pair.B)
    const {state:repeat,update}=await engine.step(before,config.rateB)
    const {state:changed,update:borrowed}=await engine.step(before,config.rateA)
    requireThat([a.update,b.update,borrowed].every(u=>identical(u.offsets,update.offsets)) &&
      [stateA,stateB,changed].every(s=>s.step===step && s.rng===repeat.rng),
      'The training order changed.')
    for(const k of ['w','m','v']){
      requireThat(identical(repeat[k],stateB[k]),'An unchanged replay drifted.')
      if(step===129)requireThat(identical(changed[k],stateA[k]),'The first small update differs from A.')
    }
    requireThat(identical(changed.m,stateB.m) && identical(changed.v,stateB.v),'The pre-rate Adam state drifted.')
    const row={step,prior:fingerprint(before),a:a.hash,b:b.hash,changed:fingerprint(changed),offsets:update.offsets,
      topA:[],topB:[],topChanged:[],p:[],alternative:[],gap:[]}
    for(const ids of inputs) {
      const first=engine.forward(stateA,ids)
      const original=engine.forward(stateB,ids)
      const alternate=engine.forward(changed,ids)
      const {top,probs}=original
      const rival=Math.max(...probs.filter((p,i)=>i!==top))
      row.topA.push(first.top)
      row.topB.push(top)
      row.topChanged.push(alternate.top)
      row.p.push(probs[top])
      row.alternative.push(alternate.probs[top])
      row.gap.push(probs[top]-rival)
    }
    steps.push(row)
  }
  return {seed:engine.spec.seed,initial,steps}
}
