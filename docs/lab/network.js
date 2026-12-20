import { button, esc, fmt, pct, num, token, icon } from './ui.js'
import { layout } from '../engine/graph.js'

// Attention carries values from each source column to each query in the
// next row. Draw all causal edges. Use a different emphasis for the final
// query, which is the one producing the next-token distribution.
function links(matrix, n, selected) {
  const x = i => (i + 0.5)*100
  const paths = []
  const pinned = selected != null && selected >= 0 && selected < n
  for (let q = 0; q < n; q++) {
    for (let k = 0; k <= q; k++) {
      const p = matrix[q*(q+1)/2+k]
      const focus = q === n-1
      const marked = selected === k
      const path = `M${x(k)},0 C${x(k)},56 ${x(q)},44 ${x(q)},100`
      // Focus the readout, retaining quieter context paths until one input
      // is pinned. Width is linear in attention, with a hairline floor.
      const opacity = marked ? .6+.4*p : pinned ? (focus ? .16 : .04) : focus ? .28+.72*Math.sqrt(p) : .035+.12*Math.sqrt(p)
      const line = .5 + (focus || marked ? 9 : 3)*p
      paths.push(`<g opacity="${fmt(opacity)}" class="${focus ? 'query-path' : ''} ${marked ? 'pinned-path' : ''}">
        <path d="${path}" stroke-width="${fmt(line,2)}"/>
        ${(pinned ? marked : focus) && p > .075 ? `<path d="${path}" class="carrier" pathLength="100" stroke-width="${fmt(Math.min(2.5,line),2)}"
          style="--delay:${fmt(-(1+k*.163+q*.337),2)}s"/>` : ''}
      </g>`)
    }
  }
  return `<svg viewBox="0 0 ${100*n} 100" class="weave" aria-hidden="true" preserveAspectRatio="none">${paths.join('')}</svg>`
}

// Each colored cell is a signed, quantized value, never a random texture.
function canvas(raster, label, offset = null, bars = false) {
  const { w, h, pixels } = raster
  return `<canvas data-map="${pixels}" data-row="${offset ?? -1}" width="${bars?w*5:w}" height="${bars?49:offset == null ? h : 1}"
    ${bars?'data-bars="'+w+'"':''} ${offset!=null?'aria-hidden="true"':'role="img" aria-label="'+esc(label)+'"'}></canvas>`
}
export function drawMaps(root) {
  for (const el of root.querySelectorAll('canvas[data-map]')) {
    const ctx = el.getContext('2d')
    if (!ctx) continue
    const pixels = atob(el.dataset.map)
    const channels = Number(el.dataset.bars)
    const start = Math.max(0,Number(el.dataset.row))*(channels||el.width)
    if (channels) {
      // The zero line and sign carry the same information without color.
      // Scale once to the display encoding, never to each row's maximum.
      const mid = (el.height-1)/2
      ctx.fillStyle = '#11191f'
      ctx.fillRect(0,0,el.width,el.height)
      ctx.fillStyle = '#56646e'
      ctx.fillRect(0,mid,el.width,1)
      for (let j=0;j<channels;j++) {
        const v=pixels.charCodeAt(start+j)-128
        if(!v)continue
        const h=Math.ceil(mid*Math.abs(v)/127)
        ctx.fillStyle=v>=0?'#85ead2':'#ff9e79'
        ctx.fillRect(j*5,v>=0?mid-h:mid+1,4,h)
      }
      continue
    }
    const output = ctx.createImageData(el.width,el.height)
    const heat = el.height === 1 ? 1.4 : 1.1
    for (let i=0;i<el.width*el.height;i++) {
      const value = pixels.charCodeAt(start+i)-128
      const level = Math.min(1,heat*Math.abs(value)/127)
      const tone = value >= 0 ? [100,239,207] : [255,133,92]
      for (let j=0;j<3;j++) output.data[i*4+j] = 29 + 5*j + (tone[j]-29-5*j)*level
      output.data[i*4+3] = 255
    }
    ctx.putImageData(output,0,0)
  }
}

function headSelect(layer, count, lens) {
  const active = layer === lens.layer
  // For a layer that is not selected, display its first head.
  const chosen = active ? lens.head : 0
  const letters = Array.from({length:count}, (_,head) => {
    const label = `Layer ${layer+1}, head ${head+1}`
    return button('head', String(head+1), null, chosen === head ? 'shown' : '',
      `data-layer="${layer}" data-head="${head}" aria-label="${label}" title="${label}" aria-pressed="${active && lens.head===head}"${count>2?' tabindex="'+(chosen===head?0:-1)+'"':''}`)
  }).join('')
  return `<div class="layer-name ${active?'current':''}"><span>Layer ${layer+1}</span><div ${count>2?'role="toolbar" data-roving':'role="group"'} aria-label="Heads on layer ${layer+1}">${letters}</div></div>`
}

function peek(row, vocab, final) {
  const title = final ? 'Final prediction' : 'Intermediate estimate using the final vocabulary projection'
  return `<div class="peek${final?' final':''}" title="${title}"><span class="sr-only">${title} </span><bdi>${token(vocab[row.top])}</bdi><span>${pct(row.confidence)}</span></div>`
}

export function network(probe, ids, vocab, lens, spec, enabled, edit) {
  const { layers, n, from } = probe.flow
  const last = ids.length-1
  const selected = lens.position == null ? null : lens.position - from
  const columns = layers.slice(1).map((row,layer) => {
    const active = lens.layer===layer
    const head = active ? lens.head : 0
    const weights = row.matrices[head]
    const render = Array.from({length:n},(_,j)=>{
      const weight = weights[(n-1)*n/2+j]
      const key = token(vocab[ids[from+j]])
      const altered = edit?.layer===layer && edit.head===head && (edit.kind==='head' || (edit.position??last)===from+j)
      const flag = altered ? ' edit-site'+(edit.donor!=null?' swapped':'') : ''
      const name = (altered?'Head output edited here. ':'')+`${key}, position ${1+from+j}. Layer ${layer+1} head ${head+1}, attention ${pct(weight)}`
      return `<span class="strand-end${j===n-1?' last':''}${flag}" title="${name}">
        ${canvas(row.stripe,'Layer '+(layer+1)+' activity at position '+(from+j+1),j,true)}
      </span>`
    }).join('')
    return `<div class="stream-layer ${active?'focused':''}">
      ${headSelect(layer,spec.heads,lens)}
      <div class="layer-mix">${links(weights,n,selected)}<div class="stream-nodes">${render}</div></div>
      ${peek(row,vocab,layer===spec.layers-1)}</div>`
  }).join('')
  const weights = layers[lens.layer+1].matrices[lens.head].slice((n-1)*n/2)
  const strongest = weights.indexOf(Math.max(...weights))
  const head = 'L'+(lens.layer+1)+'H'+(lens.head+1)
  const shares = Array.from(weights,(p,j)=>{
    const label = p>0 && p<.005 ? '&lt;1%' : Math.round(100*p)+'%'
    const strong = j===strongest ? ' peak' : ''
    return `<span class="share${strong}" title="${head} · Position ${from+j+1} · ${pct(p)}">
      <span>${label}</span><i style="width:${100*p}%"></i></span>`
  }).join('')
  const inputs = ids.slice(from).map((id, j) => {
    const text = token(vocab[id])
    const title = `Position ${from+j+1} · ${text}${j+from===last?' · Last input':''} · ${head} attention ${pct(weights[j])}`
    return `<button type="button" data-action="point" class="token-node ${j+from === last?'query':''}" data-at="${j+from}"
      title="${title}" aria-label="${title}" aria-pressed="${selected===j}" ${n>=3?'tabindex="'+(j===(selected>=0 && selected!=null?selected:0)?0:-1)+'"':''} ${enabled?'':'disabled'}>
      <bdi class="${text.length>1?'long':''}">${text}</bdi>${canvas(layers[0].stripe,'Embedding at position '+(from+j+1),j)}</button>`
  }).join('')
  return `<div class="network-scroll">
    <div class="network" style="--n:${n};--depth:${spec.layers}">
      <div class="stream-input"><span class="network-key">Input${from ? ` <small>Last ${n}</small>` : ''}</span>
        <div class="stream-nodes" ${n>=3?'role="toolbar" data-roving aria-label="Pin an input to trace its paths"':''}>${inputs}</div><span class="network-key estimate${edit?' scope-output':''}" title="At each layer, read the last position through the final output weights">Guess</span></div>
      <div class="input-measures" aria-hidden="true">
        <span title="Share of attention from the last input on the selected head">${head}</span>
        <div class="stream-nodes">${shares}</div><span>Attn.</span>
      </div>
      ${columns}
    </div>
  </div>`
}

function shortName(name) {
  const last = name.split('.').at(-1)
  return ({query:'Q',key:'K',value:'V',attention:'Out',expand:'Up',contract:'Down',token:'Token',position:'Position',readout:'Output'})[last] ?? last
}

export function atlas(before, spec, vocab, interactive) {
  const { weights } = before.flow, { change, byTensor, norm, loss, clip } = before.stats
  const { count,tensors } = layout(spec,vocab.length)
  const layers = [...Array(spec.layers+1)].map((_,j)=>({name:j?'Layer '+j:'Shared',items:[]}))
  const max = Math.max(1e-15,...(byTensor||[]))
  tensors.forEach((t,i) => {
    const layer = Number(t.name.match(/^block(\d+)\./)?.[1]??0)
    const delta = byTensor?.[i]
    const label = t.name+' · '+t.rows+' × '+t.cols+(delta == null?'':' · change '+fmt(delta,5))
    const pooled = weights[i].w!==t.cols || weights[i].h!==t.rows
    const content = `${canvas(weights[i],label)}
      <span>${shortName(t.name)}${pooled?'*':''}</span>
      <i style="--updated:${delta==null ? 0 : 100*delta/max}%"></i>`
    layers[layer].items.push(interactive ? button('matrix',content,null,'tensor-spot',
      `data-index="${t.start}" aria-label="Inspect ${label}" title="${label}"`) :
      `<div class="tensor-spot" title="${label}">${content}</div>`)
  })
  return `<div class="atlas">
    <div class="atlas-groups">${layers.map(group=>`<div class="matrix-row"><span>${group.name}</span>${group.items.join('')}</div>`).join('')}</div>
    <div class="matrix-values">
    ${loss == null ? `<span>${num(count)} weights · no update at this checkpoint</span>` :
      `<span>Batch loss <b>${fmt(loss)}</b></span><span>Gradient norm <b>${fmt(norm)}</b></span><span>Clip ×<b>${fmt(clip,2)}</b></span><span>‖Δw‖ <b>${fmt(change,4)}</b></span>`}
    </div>
    <div class="matrix-key"><span>−</span> <span>+</span> Signed weights · bars show relative update size${weights.some((w,i)=>w.w!==tensors[i].cols||w.h!==tensors[i].rows)?' · * pooled':''}</div>
  </div>`
}

// Full unit-width distributions keep token positions in vocabulary order.
// No renormalization of a top-k subset. The second row is the prior state.
function spectrum(probe,vocab,answer) {
  const prior=probe.stats?.previous
  const choice=probe.top
  const sorted=probe.probs.map((p,id)=>id).sort((a,b)=>probe.probs[b]-probe.probs[a])
  const second=sorted[1]
  const parts=(values,top,past)=>values.map((p,id)=>{
    const glyph=token(vocab[id])
    const cls=(id===top?'leading ':'')+(id===answer?'desired':'')
    const title=(past?'Previous step · ':'')+glyph+' · '+fmt(100*p,3)+'%'
    return past?`<em title="${title}" style="width:${100*p}%" class="${cls}"></em>`:
      `<i class="${cls}" style="width:${100*p}%" title="${title}"><bdi>${glyph}</bdi></i>`
  }).join('')
  const attr=sorted.map(id=>token(vocab[id])+' '+pct(probe.probs[id])).join(', ')
  return `<div class="distribution-band">
    <div class="contenders all-tokens" role="img" aria-label="Next-token probabilities. ${attr}">
      <div class="now">${parts(probe.probs,choice,false)}</div>
      ${prior?`<div class="earlier">${parts(prior.probs,prior.top,true)}</div>`:''}
    </div>
    <div class="race-caption"><span>All tokens · 100%</span><span>Runner-up <bdi>${token(vocab[second])}</bdi> <code>${pct(probe.probs[second])}</code></span></div>
  </div>`
}

export function distributionStrip(probe, vocab, target) {
  const answer = target && vocab.indexOf(target.answer)
  if(vocab.length<=12)return spectrum(probe,vocab,answer)
  const prior=probe.stats?.previous
  const order = probe.probs.map((p,i)=>i).sort((a,b)=>probe.probs[b]-probe.probs[a])
  const top = order.slice(0,Math.min(order.length,4))
  if (answer > 0 && !top.includes(answer)) top[top.length-1] = answer
  return `<div class="contenders" role="group" aria-label="Next token probabilities">${top.map(id=>
    `<div title="${prior?'Previous step '+pct(prior.probs[id])+' → '+pct(probe.probs[id]):pct(probe.probs[id])}" class="${id===probe.top?'winning ':''}${id===answer?'targeted':''}">
      <bdi>${token(vocab[id])}</bdi><span><i style="width:${100*probe.probs[id]}%"></i>${prior?`<em style="left:${100*prior.probs[id]}%"></em>`:''}</span><code>${pct(probe.probs[id])}</code>
    </div>`).join('')}</div>`
}

export const modelHelp = `<p>Read the network from top to bottom. Each column is a position in the prompt. A thicker line means the destination reads more from that source. Select an input to follow its paths.</p>
<h3>One head per layer</h3>
<p>Choose a head number to focus on it. The other layers show their first head. The percentages under Input are the selected head’s attention from the final position. They are rounded separately. Brighter lines end at the last position, where the next token is predicted. Only the last 12 inputs are drawn on long prompts. Attention to omitted inputs is still included in the computation.</p>
<h3>What is the model thinking?</h3>
<p>The narrow strips show the signed embeddings. Each layer’s bars show its output activations. Mint above the center means positive. Coral below means negative. Wide vectors are averaged into 32 bins. The value colors are compressed with tanh for legibility.</p>
<p>The guess after each layer uses the final normalization and output weights on that layer’s residual stream. Early guesses are estimates known as a logit lens. Only the bottom row is the model’s prediction.</p>
<h3>Weights</h3>
<p>Choose Weights to see every parameter matrix, with large ones averaged into at most 32 × 32 cells. The bar under each matrix measures the length of its weight change relative to the largest matrix update on that step. Select one after pausing to inspect its gradients.</p>
<h3>One update</h3>
<p>Open Update to follow the final target of the first training row. The blue or orange branch label identifies the model. The test prompt remains separate. The bars show the selected answer’s contribution to its output gradient and the weight changes from all answers together. Each row is scaled to its own maximum.</p>
<p>Trace update lets you choose any target and replay the update with its loss skipped. A shift in the predicted token can reveal a close contest between two wrong answers.</p>
<p>For a small vocabulary, the whole strip is 100%. Each letter gets its share in vocabulary order. The thin strip underneath shows the previous training step. For a larger vocabulary, white ticks show the previous values for the listed tokens. P tracks the chance of the target on the original test prompt. The tiles show the latest guesses, with filled tiles for correct answers. Select a tile after pausing to inspect that step.</p>
<p>When an edit changes the network, the label switches to After edit. Show original brings back the untouched activations. Numbers always shows the original checkpoint. Attention alone cannot establish what caused a prediction.</p>`
