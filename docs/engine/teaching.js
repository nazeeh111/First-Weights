// Trace one answer through the actual decoder, then replay the same optimizer
// transaction with one term of the loss set to zero. All results are read-only.
import { integer, effectiveRate, requireThat } from './data.js'
import { labelsFor } from './branches.js'
import { fingerprint, validPrompt } from './experiment.js'
import { optimize, probabilities } from './model.js'
import { transition } from './microscope.js'

function inspectToken(engine, state, ids, target) {
  const { a, plan, probs, top, logits } = engine.forward(state, ids)
  const width = plan.spec.width
  const offset = plan.last + (plan.time - 1) * width
  const hidden = Array.from(a.slice(offset, offset + width))
  const max = Math.max(...logits)
  const loss = Math.log(logits.reduce((s,x)=>s+Math.exp(x-max),0)) + (max-logits[target])
  return { top, p: probs[target], win: probs[top], probs, hidden, loss }
}

// Small, exact probes for the moving display. Do not run another optimizer
// step. The prefix has the same position numbers and causal mask as the batch.
export function teachingSignal(engine, old, state, example, ignored = false) {
  const ids = example.slice(0,-1), target = example.at(-1)
  const before = inspectToken(engine, old, ids, target)
  const after = inspectToken(engine, state, ids, target)
  const { n, vocab, weights } = engine.plan
  const slope = ignored ? 0 : (before.p - 1) / n
  const change = before.hidden.map((_,j) => {
    const index = weights.readout + j*vocab + target
    return state.w[index] - old.w[index]
  })
  return { target, count: n, ignored, loss: before.loss, slope, hidden: before.hidden,
    contribution: before.hidden.map(h=>h*slope), change,
    from: before.p, to: after.p, first: before.top, last: after.top }
}

const equalState = (a,b) => a.step === b.step && a.rng === b.rng &&
  ['w','m','v'].every(f=>a[f].length===b[f].length && a[f].every((v,j)=>Object.is(v,b[f][j])))

const score = ({top,p,win,loss}) => ({top,p,win,loss})

// Rank the pre-update readout gradients by their alignment with the requested
// probe. This only proposes targets. Never display it as an intervention.
function scores(engine, batch, result, probe, focus) {
  const { n, vocab, last, spec:{width} } = engine.plan
  const { logits, a } = result
  const resultRows = []
  for (let i=0; i<n; i++) {
    const target = batch.y[i]
    const row = logits.subarray(i*vocab,(i+1)*vocab)
    const max = Math.max(...row)
    const loss = Math.log(row.reduce((s,v)=>s+Math.exp(v-max),0)) + (max-row[target])
    const probs = probabilities(row)
    let hiddenDot = 0, residualDot = 0
    for(let j=0;j<width;j++) hiddenDot += a[last+i*width+j]*probe.hidden[j]
    for(let j=0;j<vocab;j++) residualDot +=
      (probs[j]-Number(j===target))*(probe.probs[j]-Number(j===focus))
    resultRows.push({ target, p:probs[target], loss, alignment:hiddenDot*residualDot })
  }
  return resultRows
}

// Keep all full-sized buffers inside this short-lived closure in the worker.
// The CPU gradient and tape are scratch views, so copy any values we retain.
export async function prepareTeaching(exp, side, at, prompt, focus) {
  const { engine } = exp
  const { spec, vocab: size, weights, n } = engine.plan
  const { old, state, batch, row, rate } = await transition(exp,side,at)
  const ids = engine.data.encode(validPrompt(prompt)).slice(-spec.context)
  const chosen = integer(focus ?? engine.forward(state,ids).top, 0, size-1, 'Probe answer')
  const prior = inspectToken(engine,old,ids,chosen)
  const actual = inspectToken(engine,state,ids,chosen)
  const { track } = exp.locate(side,at)
  const applied = exp.pairs.find(p=>p.A===track || p.B===track)?.treatment
  const original = engine.cpu(old.w,batch.x,labelsFor(batch),true)
  const control = optimize(old,original,batch,rate,weights.tensors,spec.tuning)
  const matched = row.backend === 'cpu' && equalState(control.state,state)
  requireThat(row.backend !== 'cpu' || matched,'This update did not replay exactly.')
  const gradient = original.gradient.slice()
  const table = scores(engine,batch,original,prior,chosen)
  const first = key=>table.reduce((best,r,i)=>Math.abs(r[key])>Math.abs(table[best][key])?i:best,0)
  const summary = {
    at, side, step:state.step, backend:row.backend, prompt, focus:chosen,
    prior:score(prior), actual:score(actual), count:n, table,
    rate:effectiveRate(rate,state.step,spec.tuning), peak:rate, clip:row.update.clip,
    matched, originalHash:fingerprint(state), controlHash:fingerprint(control.state),
    offsets:batch.offsets, inputs:Array.from(batch.x), omit:batch.omit ?? null,
    surprise:first('loss'), aligned:first('alignment'),
    canFork:matched && !!exp.pair && !applied, canOmit:matched && batch.omit == null,
    canScan:n*n*weights.count <= 500000000
  }
  function omit(i) {
    integer(i,0,n-1,'Target')
    requireThat(summary.canOmit,'Select an unmasked CPU update.')
    const labels = labelsFor({...batch,omit:i})
    const result = engine.cpu(old.w,batch.x,labels,true)
    const outcome = optimize(old,result,batch,rate,weights.tensors,spec.tuning)
    requireThat(outcome.state.rng===state.rng && outcome.update.offsets.every((x,k)=>x===row.update.offsets[k]),
      'The control and masked step used different batches.')
    const probe = score(inspectToken(engine,outcome.state,ids,chosen))
    return { ...outcome, probe, hash:fingerprint(outcome.state), gradient:result.gradient }
  }
  function select(slot) {
    const i = integer(slot,0,n-1,'Target')
    const start = Math.floor(i/spec.context)*spec.context
    const example = [...batch.x.slice(start,i+1),batch.y[i]]
    const signal = teachingSignal(engine,old,state,example,i===batch.omit)
    const experiment = summary.canOmit ? omit(i) : null
    const alternative = experiment && inspectToken(engine,experiment.state,example.slice(0,-1),batch.y[i])
    const channels = signal.hidden.map((h,k)=>{
      const index = weights.readout+k*size+batch.y[i]
      return { index, before:old.w[index], after:state.w[index], gradient:gradient[index],
        alternate:experiment?.state.w[index], masked:experiment?.gradient[index] }
    })
    return { slot:i, signal, example, channels, masked:experiment && { probe:experiment.probe,
      hash:experiment.hash, clip:experiment.update.clip, training:score(alternative) } }
  }
  function measure(i) {
    const { probe,hash } = omit(i)
    return { ...probe,hash }
  }
  return { summary, select, measure }
}
