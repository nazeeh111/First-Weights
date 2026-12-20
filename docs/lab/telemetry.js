// Derived views only. Never feed these values back to optimization, sampling
// or replay. The underlying forward workspace is reused on the very next call.
import { requireThat } from '../engine/data.js'
import { workspace } from '../engine/cpu.js'
import { argmax, probabilities } from '../engine/model.js'
import { teachingSignal } from '../engine/teaching.js'
import { trainingExample } from '../engine/branches.js'

export const visibleTokens = 12

// Apply the model's own final RMS normalization and vocabulary projection
// at a selected depth. Intermediate estimates are a diagnostic (logit lens).
export function project(plan, a, offset) {
  const { spec: { width }, time, vocab, weights } = plan
  const base = offset + (time - 1) * width
  let square = 0
  for (let i = 0; i < width; i++) square += a[base+i] ** 2
  const inv = 1 / Math.sqrt(1e-5 + square / width)
  const logits = new Float32Array(vocab)
  for (let j = 0; j < vocab; j++) {
    let value = 0
    for (let i = 0; i < width; i++)
      value += Math.fround(a[base+i] * inv) * a[weights.readout + i*vocab+j]
    logits[j] = value
  }
  const top = argmax(logits)
  return { top, confidence: probabilities(logits)[top] }
}

// Eight-bit display values only. The sign is preserved around code 128.
// Bounded pooling keeps the message size independent of corpus and step count.
function raster(rows, cols, read, maxRows, maxCols, gain) {
  const w = Math.min(cols,maxCols), h = Math.min(rows,maxRows)
  const cells = new Uint8Array(w*h)
  for (let y=0; y<h; y++) {
    const r1 = Math.floor(y*rows/h), r2 = Math.floor((y+1)*rows/h)
    for (let x=0; x<w; x++) {
      const c1 = Math.floor(x*cols/w), c2 = Math.floor((x+1)*cols/w)
      let sum = 0
      for (let r=r1; r<r2; r++) for (let c=c1; c<c2; c++) sum += read(r,c)
      cells[y*w+x] = 128 + Math.round(127 * Math.tanh(gain * sum / ((r2-r1)*(c2-c1))))
    }
  }
  return { w, h, pixels:btoa(String.fromCharCode(...cells)) }
}

export function weightRaster(state, tensor) {
  const { start, rows, cols } = tensor
  return raster(rows, cols, (r,c) => state.w[start + r*cols+c], 32,32,3)
}

function extract(plan, a, withWeights) {
  const { time, spec: { width, heads }, streams, attention, weights } = plan
  const n = Math.min(time,visibleTokens), from = time-n
  const layers = streams.map((offset, i) => {
    const stripe = raster(n,width,(r,c) => a[offset+(from+r)*width+c],n,32,1)
    const peek = project(plan,a,offset)
    if (i === 0) return { stripe, ...peek }
    const scores = attention[i-1].scores
    // Entry [q, k] reads from key k into query q. Left-truncated keys
    // retain their original probability mass. We never renormalize a crop.
    const matrices = Array.from({length:heads},(_,head) => {
      const rows = []
      for (let q=from;q<time;q++) {
        const start = scores + (head*time+q)*time
        for (let k=from;k<=q;k++) rows.push(a[start+k])
      }
      return rows
    })
    return { stripe, ...peek, matrices }
  })
  return { layers, from, n, weights: withWeights ? weights.tensors.map(t => weightRaster({w:a},t)) : null }
}


// Replay just the affected suffix on a copy of the unedited inference tape.
// The original activation intervention remains the reference. Validate its
// source values and all next-token logits before drawing this second view.
export function patchedFlow(engine,state,prompt,edit,answer) {
  const { plan,ids,a }=engine.forward(state,engine.data.encode(prompt))
  const { width, heads }=plan.spec
  const site=plan.attention[edit.layer].values
  const split=plan.forward.findIndex(op=>op.name==='attend' && op.args[3]===site)
  const index=site+answer.position*width+edit.head*(width/heads)+(edit.channel??0)
  requireThat(split>=0 && answer.original.every((v,k)=>a[index+k]===v),'Head output did not replay.')
  const tape=a.slice()
  tape.set(answer.replacement,index)
  const run=workspace({...plan,forward:plan.forward.slice(split+1)})
  const output=run(tape,ids)
  const last=output.logits.subarray(-engine.vocab.length)
  requireThat(answer.logits.every((v,k)=>v===last[k]),'Edited network did not reproduce its output.')
  return extract(plan,output.a,false)
}

export function mutedProbe(engine,state,prompt,edit) {
  return engine.probe(state,prompt,edit,(plan,a)=>extract(plan,a,false))
}

export function capture(engine, state, prompt, track, i, withWeights = true, old = null, ignored = false) {
  const probe = engine.probe(state, prompt, null, (plan,a) => extract(plan,a,withWeights))
  const { update, valid, step } = track.rows[i]
  const stats = { step, valid }
  if (update) {
    const { norm, clip, change, loss, byTensor, largest } = update
    Object.assign(stats, { norm, clip, change, loss, byTensor, largest,
      example: trainingExample(engine, track, i) })
    if (old && old.step + 1 === step) {
      stats.signal = teachingSignal(engine,old,state,stats.example,ignored)
      const prior = engine.forward(old,engine.data.encode(prompt))
      stats.previous = {top:prior.top,probs:prior.probs}
    }
  }
  probe.stats = stats
  return probe
}

// The recording and live worker use the same feature projection. Include
// no token dictionary or private corpus in the frame itself.
export function snapshot(engine, state, prompt, track, i, old, ignored) {
  const { top, probs, attention, flow, stats } = capture(engine,state,prompt,track,i,true,old,ignored)
  return { step:state.step, top, probs, attention:attention.flat(), flow, stats }
}
