import { sameRow } from './verification.js'
import { sha256 } from './archive.js'

// Browsers may differ in the last bit of a reported logarithm. This second
// digest covers the actual state of training, independently of scalar metrics.
// It commits to every stored float32 checkpoint, the fingerprint, sampled
// offsets and predictions of every intervening step, and the full recipe.
export function trajectoryDigest({ version, config, vocab, stem, pairs }) {
  function track({ rows, saved }) {
    const discrete = rows.map(({ step, hash, top, correct, total, backend, update }) =>
      [step, hash, top, correct, total, backend, update?.offsets, update?.largest.index])
    return [discrete, saved]
  }
  return sha256(JSON.stringify([version, config, vocab, track(stem), pairs.map(p => [
    p.parent, p.prompt, p.limit, p.rateA, p.rateB, p.treatment, track(p.A), track(p.B)
  ])]))
}

// Available on demand after the trajectory digest matches. Keep the public
// recording separate from the live run. Do not deserialize it into the engine.
export async function measurementReport(exp,text,expected) {
  if (!expected || typeof text!=='string' || text.length>32*1024*1024) throw Error('Missing recording or size limit exceeded.')
  const {digest,body} = JSON.parse(text)
  if (digest!==expected || await sha256(JSON.stringify(body))!==expected) throw Error('Recording checksum mismatch.')
  if (exp.pairs.length!==1 || body.pairs.length!==1) throw Error('Use a single public comparison.')
  const groups = ['Validation loss','Top probability','Training loss','Gradient and clipping','Weight changes']
    .map(name=>({name,count:0,different:0,maximum:0}))
  let checked=0, outside=0, first=null
  function compare(group,live,recorded) {
    if (!Number.isFinite(live) || !Number.isFinite(recorded)) throw Error('Invalid recorded measurement.')
    const entry=groups[group]
    entry.count++
    if (live!==recorded) entry.different++
    entry.maximum=Math.max(entry.maximum,Math.abs(live-recorded))
  }
  for(const side of ['shared','A','B']){
    const path=side==='shared'?exp.stem:exp.pairs[0][side]
    const ref=side==='shared'?body.stem:body.pairs[0][side]
    if (path.rows.length!==ref.rows.length) throw Error('Different timeline lengths.')
    for (const [i,row] of path.rows.entries()){
      const other=ref.rows[i]
      checked++
      if(!sameRow(row,other)) {
        if(!first) first={side,step:row.step}
        outside++
      }
      compare(0,row.valid,other.valid)
      compare(1,row.confidence,other.confidence)
      if (!i) continue
      const a=row.update, b=other.update
      compare(2,a.loss,b.loss)
      compare(3,a.norm,b.norm)
      compare(3,a.clip,b.clip)
      compare(3,a.largest.gradient,b.largest.gradient)
      compare(4,a.change,b.change)
      compare(4,a.largest.before,b.largest.before)
      compare(4,a.largest.after,b.largest.after)
      for (const [k,d] of a.byTensor.entries()) compare(4,d,b.byTensor[k])
    }
  }
  return {checked,groups,outside,first}
}
