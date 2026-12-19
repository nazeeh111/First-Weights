import { probabilities } from '../engine/model.js'
import { chip, select, fmt, pct, button } from './ui.js'

export function scoreMath(logits, target, temperature) {
  const probs = probabilities(logits,temperature)
  const high = Math.max(...logits)
  const adjusted = logits.map(v => (v-high)/temperature)
  const denominator = adjusted.reduce((sum,x) => sum + Math.exp(x),0)
  const numerator = Math.exp(adjusted[target])
  const loss = Math.log(denominator) - adjusted[target]
  return { probs,high,numerator,denominator,loss }
}

export function mathRows(items, target, temperature) {
  return ['A','B'].map(side => {
    const p = items[side].after ?? items[side].before
    const { probs,high,numerator,denominator,loss } = scoreMath(p.logits,target,temperature)
    const n = x => x > 0 && x < .001 ? x.toExponential(2) : fmt(x,4)
    return `<div class="math-row ${side}"><span>${chip(side)} ${items[side].after ? 'edited' : 'original'}</span>
      <code>exp((${fmt(p.logits[target],3)} − ${fmt(high,3)}) / ${fmt(temperature,2)})</code>
      <code>${n(numerator)} / ${n(denominator)}</code>
      <span class="math-mass"><i style="width:${probs[target]*100}%"></i><b>${pct(probs[target])}</b></span>
      <code>${fmt(loss,4)} nats</code></div>`
  }).join('')
}

export function mathPanel(data, items, lens) {
  const index = lens.tokenId ?? items[lens.side].before.top
  const t = lens.temperature ?? 1
  const name = id => data.vocab[id] === ' ' ? '␣' : data.vocab[id] === '\n' ? '↵' : data.vocab[id] || 'UNK'
  return `<details id="score-math" ${lens.mathOpen ? 'open' : ''}><summary>From a score to a probability and loss</summary>
    <p>Pick a possible next character. Softmax compares its score with all ${data.vocab.length} scores, after subtracting the largest for stability. The final column is the loss if the character is correct.</p>
    <div class="math-controls">
      ${select('tokenId','Character',data.vocab.map((_,i)=>[i,name(i) + ' · ' + i]),index,'id="math-token"')}
      <label>Temperature <output id="temperature-result">${fmt(t,2)}</output>
        <input id="temperature" type="range" min="0.1" max="3" step="0.05" value="${t}"></label>
      ${button('neutral','Reset to 1','undo','link')}
    </div>
    <div id="math-rows">${mathRows(items,index,t)}</div>
    <p class="small">At 1 the probabilities match the inspector. Lower temperatures concentrate mass on high scores. This worksheet leaves the model and sampling controls unchanged. Loss is −ln(probability), computed before rounding.</p>
  </details>`
}
