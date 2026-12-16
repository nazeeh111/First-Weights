import { button, iconButton, icon, fmt, num, signed, pct, seconds, esc, chip, fullPrompt,
  choices, token, select, number, field } from './ui.js'
import { distribution, heatmap } from './chart.js'

export function header(page, data, busy, hidden) {
  const origin = { recorded: 'Recorded', live: 'Live run', restored: 'Restored' }[data?.source]
  const lab = page === 'lab'
  return `<div class="brand"><img src="assets/mark.svg" alt=""><strong>First Weights</strong></div>
  <span class="divider"></span><span class="crumb">${lab ? esc(data?.config.title || 'Transformer lab') :
    ({ new: 'New experiment', study: 'Research', files: 'Files', guide: 'Field guide' })[page]}</span>
  ${lab && data ? '<span class="state">' + icon(data.source === 'recorded' ? 'clock' : 'cpu') + origin + '</span>' : ''}
  <div class="actions">
    ${lab && data ? `<span class="local" title="Training runs on this device">${icon('cpu')}${data.backend === 'cpu' ? 'CPU' : 'WebGPU'}</span>
      ${busy ? '' : iconButton('save', 'Save on this device', 'save') + iconButton('export', 'Export experiment', 'export')}
      ${busy ? button('stop', 'Stop worker', 'close', 'secondary') :
        data.source === 'recorded' ? button('reproduce', 'Reproduce live', 'play', 'primary') :
        button('fork', 'Fork here', 'fork', 'primary', !data.pairs.length ? 'disabled' : '')}` :
      button('lab', 'Experiment', 'lab', 'secondary')}
  </div>`
}

export function navigation(page) {
  return `<a class="mark" href="#lab" data-action="lab" aria-label="First Weights"><img alt="" src="assets/mark.svg"></a>
  <nav>${[['lab', 'Experiment'], ['new', 'New run'], ['study', 'Research'], ['files', 'Files'], ['guide', 'Guide']]
    .map(([id, text]) => `<button data-action="${id}" title="${text}" aria-label="${text}"
     ${page === id ? 'aria-current="page"' : ''}>${icon(id)}<span>${text}</span></button>`).join('')}</nav>
  <a class="repo" href="https://github.com/nazeeh111/First-Weights" rel="noopener" target="_blank" aria-label="Source on GitHub" title="Source on GitHub">
  ${icon('external')}</a>`
}

const stat = (title, value) => `<span class="stat">${title} <b>${value}</b></span>`

function wager(data) {
  const pair = data.pairs[data.active]
  return `<section class="wager">
    <div class="intro"><span class="phone-source">Recorded CPU experiment · The color of the sky</span><h1>Which branch will learn faster?</h1>
    <p>One transformer, copied at step ${pair.base}. Both copies see the same text in the same order. Only the learning rate changes.</p></div>
    <div class="race">
      <div class="plot-panel">
        <div class="spread"><h2>Shared training</h2><span class="small">Held-out loss · lower is better</span></div>
        <div id="plot"></div>
      </div>
      <div class="junction" aria-hidden="true"></div>
      <div class="pick">
        ${['A', 'B'].map(side => `<button class="pick-row ${side}" data-action="guess${side}">
          ${chip(side)}<span><span>Learning rate</span><strong>${pair['rate' + side]}</strong></span>
          <span class="choose">Pick ${side} ${icon('arrow')}</span></button>`).join('')}
      </div>
    </div>
    <div class="race-foot">
      <span>Faster means lower average loss on unseen text over the next ${pair.limit} steps.</span>
      ${button('reveal', 'Show results ' + icon('arrow'), null, 'link')}
    </div>
  </section>`
}

function verdict(data, busy) {
  const p = data.pairs[data.active], v = data.timeline.verdict
  if (busy) return ['Training on this device', 'Step ' + (data.timeline.base + data.timeline.end) + ' of ' +
    ((p?.base ?? data.config.warmup) + (p?.limit ?? data.config.updates)) + ' · ' + seconds(data.elapsed)]
  if (!v?.done) return [p ? 'Matched branches' : 'Shared training', p ?
    'Both branches start from the same weights and optimizer at step ' + p.base + '.' :
    'Train from random weights to the fork at step ' + data.config.warmup + '.']
  const title = v.winner === 'tie' ? 'The branches tied' : 'Branch ' + v.winner + ' learned faster'
  const prefix = data.guess ? 'You picked ' + data.guess + '. ' : ''
  return [title, prefix + 'Mean held-out loss over ' + v.n + ' paired steps was ' + fmt(v.meanA) + ' for A and ' +
    fmt(v.meanB) + ' for B. Lower is better.']
}

export function livePanel(data, busy, pos, metric, playing) {
  const { base, end, verdict: v, A, B } = data.timeline
  const p = data.pairs[data.active], at = base + pos
  const [title, message] = verdict(data, busy)
  const done = data.done
  const info = s => metric === 'confidence' ? pct(s[at].confidence) : fmt(s[at].valid)
  return `<div class="intro spread">
    <div><span class="phone-source">${data.source === 'recorded' ? 'Recorded' : data.source === 'restored' ? 'Restored' : 'Live run'} · ${data.backend === 'cpu' ? 'CPU' : 'WebGPU'}</span><h1>${title}</h1><p>${message}</p></div>
    <div class="actions">
      ${busy ? button('pause', 'Pause', 'pause', 'primary') :
        !done ? button('step', 'One step', 'next', 'secondary') + button('train', 'Train', 'play', 'primary') :
          data.source === 'recorded' ? button('fork', 'Fork here', 'fork', 'secondary') : ''}
    </div>
    </div>
    <section class="timeline">
      <div class="spread plot-heading">
        <div class="tabs">${choices([['loss', 'Held-out loss'], ['confidence', 'Top probability']], metric)}</div>
        <div class="legend" id="legend">
          ${p ? [A, B].map((series, j) => {
            const s = j ? 'B' : 'A'
            return `<span><i class="swatch ${s}"></i>${s} · ${p['rate' + s]} <b class="mono">${info(series)}</b></span>`
          }).join('') : 'Shared · ' + info(A)}
        </div>
      </div>
      <div id="plot"></div>
      <div class="transport">
        <div class="actions">${iconButton('prev', 'Previous step', 'prev', at <= 0 || busy ? 'disabled' : '')}
        ${iconButton('play', playing ? 'Pause replay' : 'Play replay', playing ? 'pause' : 'play', busy || end === -base ? 'disabled' : '')}
        ${iconButton('next', 'Next step', 'next', pos >= end || busy ? 'disabled' : '')}</div>
        <label class="scrub"><span>Step <b class="mono" id="step">${at}</b> / ${base + end}</span>
          <input id="scrub" aria-label="Training step" type="range" min="0" max="${base + end}" value="${at}" ${busy ? 'disabled' : ''}></label>
        ${v?.first ? button('first', 'First disagreement · ' + (v.first + base), 'target', 'secondary', busy ? 'disabled' : '') :
          '<span class="small">' + (done ? 'No disagreement on this prompt' : p ? 'No disagreement yet' : 'Before fork') + '</span>'}
      </div>
    </section>`
}

export function viewer(data, hidden, pos, metric, playing, busy) {
  const p = data.pairs[data.active]
  return `<div id="top">${hidden ? wager(data) : livePanel(data, busy, pos, metric, playing)}</div>
    <div id="comparison" class="meta">
      ${data.pairs.length > 1 ? select('pair', 'Comparison', data.pairs.map((r, i) =>
        [i, '#' + (i + 1) + (r.parent ? ' from #' + (r.parent.pair + 1) + r.parent.side + ' · step ' + r.base : ' · original')]), data.active,
      'id="pair" ' + (busy ? 'disabled' : '')) : ''}
      ${stat('Parameters', num(data.params))}${stat('Context', data.config.spec.context + ' characters')}
      ${stat('Seed', data.config.spec.seed)}
      ${stat('Data', data.builtIn ? 'Color sentences' : 'Local text')}
      ${p && !hidden ? stat('Fork', 'Step ' + p.base) : ''}
      ${!hidden && data.elapsed ? stat('Training', seconds(data.elapsed)) : ''}
      ${button('settings', 'Run details', 'controls', 'link')}
    </div>
    <div id="inspector">${busy ? '<p>Training continues in a worker. Pause to inspect a checkpoint.</p>' :
      '<p role="status">Reading the selected weights…</p>'}</div>`
}

function strip(probe, vocab, prompt) {
  const truncated = [...prompt].length > probe.ids.length
  return `<div class="tokens" aria-label="Input tokens">${truncated ? '<span>…</span>' : ''}
    ${probe.ids.map(id => '<bdi title="Token ' + id + '">' + token(vocab[id]) + '</bdi>').join('')}
    ${icon('arrow')}<bdi class="prediction">${token(vocab[probe.top])}</bdi></div>`
}

function forkPreview(data, item, prompt) {
  const { vocab } = data
  const probe = item.before
  return `<section class="before lower">
    <div><div class="spread"><h2>Next character at the fork</h2>${button('guide', 'How it works', 'guide', 'link')}</div>
      ${strip(probe, vocab, prompt)}
      <div class="small spread"><span>Most likely characters</span><span>Probability</span></div>
      ${distribution(probe, vocab, 'shared')}
    </div>
    <div>
      <div class="spread"><h2>Inside the checkpoint</h2><span class="small">Step ${item.row.step}</span></div>
      <p>Each column is one character’s learned vector. Color shows the sign of each weight.</p>
      ${heatmap(item, data, 'shared')}
    </div>
  </section>`
}

function effectCard(item, side, vocab, intervention) {
  const probe = item.after ?? item.before
  const id = item.before.top
  const diff = probe.probs[id] - item.before.probs[id]
  return `<section class="branch">
    <div class="spread">
      <h3>${chip(side)} Branch ${side}</h3>
      <div class="winner">${item.after ? '<span class="small">After change</span>' : ''}<bdi>${token(vocab[probe.top])}</bdi><strong>${pct(probe.probs[probe.top])}</strong></div>
    </div>
    ${intervention ? (item.after ? `<p>Effect on original pick <bdi class="mono">${token(vocab[id])}</bdi> · ${signed(100 * diff, Math.abs(diff) < 0.0001 ? 4 : 2)} percentage points</p>` :
      '<p>No update at this checkpoint to undo.</p>') : ''}
    ${distribution(probe, vocab, side)}
    <details><summary>All ${vocab.length} scores and probabilities</summary>
      <div class="small spread"><span>Token</span><span>Probability · logit</span></div>
      ${distribution(probe, vocab, side, true)}</details>
    <details><summary>Where the winning score came from</summary>
    <p>Each residual term’s contribution to the winning logit, using the final normalization scale. This decomposition describes the prediction.</p>
    ${probe.components.map(c => `<div class="spread line"><span>${c.name}</span><span class="mono">${signed(c.value, 4)}</span></div>`).join('')}
    <div class="spread line"><strong>Logit</strong><span class="mono">${signed(probe.logits[probe.top], 4)}</span></div>
    </details></section>`
}

function attention(item, vocab, side) {
  const p = item.before
  return `<section><h3>${chip(side)} Attention to the prompt</h3>
    ${p.attention.map((heads, layer) => heads.map((weights, head) => `
      <div class="attn"><span class="small">Layer ${layer + 1} · head ${head + 1}</span>
      <div class="attn-row ${side}">${weights.map((v, i) => `<div title="Position ${i + 1} · ${pct(v)}">
      <i style="height:${Math.max(1, v * 88)}px"></i><bdi>${token(vocab[p.ids[i]])}</bdi>
      <small>${fmt(100 * v, 0)}%</small></div>`).join('')}</div>
    </div>`).join('')).join('')}
    </section>`
}

function updatePanel(item, side, data) {
  const u = item.row.update
  if (!u) return `<section><h3>${chip(side)} Starting state</h3><p>This is the starting checkpoint, before the first update on this branch.</p>${heatmap(item, data, side)}</section>`
  const biggest = u.largest, tensors = data.tensors
  const tensor = tensors.find(t => biggest.index >= t.start && biggest.index < t.start + t.size)
  const index = biggest.index - tensor.start
  const delta = biggest.after - biggest.before
  return `<section><div class="spread"><h3>${chip(side)} Largest weight change</h3><span class="mono">${signed(delta, 6)}</span></div>
    <p>Adam moved <code>${tensor.name}[${Math.floor(index / tensor.cols)}, ${index % tensor.cols}]</code> from ${fmt(biggest.before, 6)} to ${fmt(biggest.after, 6)}. Its raw gradient was ${signed(biggest.gradient, 6)}.</p>
    <p>First example · ${fullPrompt(item.sample.map(i => data.vocab[i] || '�').join(''))}</p>
    ${[['Batch loss before update', fmt(u.loss)], ['Gradient norm', fmt(u.norm)], ['Clip multiplier', fmt(u.clip)],
      ['Update norm', fmt(u.change)], ['Held-out loss after update', fmt(item.row.valid)]].map(([k, v]) =>
        `<div class="spread line"><span>${k}</span><span class="mono">${v}</span></div>`).join('')}
    <details><summary>Movement by tensor</summary>${u.byTensor.map((v, i) =>
      `<div class="spread line"><span>${tensors[i].name}</span><span class="mono">${fmt(v, 5)}</span></div>`).join('')}</details>
    ${heatmap(item, data, side)}</section>`
}

export function inspector(data, items, options) {
  const { hidden, pos, tab, prompt, intervention } = options
  if (hidden) return forkPreview(data, items.A, prompt)
  const { vocab, timeline } = data, step = pos + timeline.base
  const pair = data.pairs[data.active]
  const fixed = pair?.prompt ?? data.config.prompt
  const atFirst = timeline.verdict?.first === pos && prompt === fixed
  const a = items.A.before, b = items.B.before
  const sky = data.builtIn && prompt === 'the sky is '
  const status = pos <= 0 ? 'Shared checkpoint' : atFirst ? 'First disagreement' :
    a.top === b.top ? 'Same top character' : 'Different top characters'
  const sides = ['A', 'B']
  const muteChoices = [['off', 'No intervention'], ['weight', 'Undo largest weight change']]
  if (pos > 0 && items.A.row.backend === 'cpu') muteChoices.push(['rate', 'Swap rates for this update'])
  for (let l = 0; l < data.config.spec.layers; l++) for (let h = 0; h < data.config.spec.heads; h++) {
    muteChoices.push([l + '-' + h, 'Mute layer ' + (l + 1) + ' · head ' + (h + 1)])
  }
  const target = intervention?.kind === 'head' ? intervention.layer + '-' + intervention.head : intervention?.kind || 'off'
  let body = ''
  if (tab === 'tokens') body = `
    <div class="intervention">${select('effect', 'Test a change', muteChoices, target, 'id="effect"')}
    ${intervention ? button('undo', 'Undo', 'undo', 'secondary') : ''}
    <span>${intervention?.kind === 'rate'
      ? 'Only this step uses the other rate. Each model keeps its own history, batch and optimizer.'
      : intervention ? 'Only the displayed predictions change. The timeline and saved weights stay intact.'
        : 'Try a change on copies. The saved weights stay intact.'}</span></div>
    <div class="lower">${sides.map(s => effectCard(items[s], s, vocab, intervention)).join('')}</div>`
  if (tab === 'attention') body = `<p>These are the original attention weights at the last character. A large weight alone cannot explain a prediction. Use “Test a change” in Next token to measure a head’s effect.</p>
    <div class="lower">${sides.map(s => attention(items[s], vocab, s)).join('')}</div>`
  if (tab === 'update') body = `<p>Both branches draw from the same offsets. A gradient measures how loss changes with a weight. Adam scales it using past gradients before applying the learning rate.</p>
    <div class="lower">${sides.map(s => updatePanel(items[s], s, data)).join('')}</div>`
  if (tab === 'generate') body = `
    <p>Generate from this step with a separate random stream, or compare greedy continuations up to the first different character.</p>
    <form id="sample-form" class="fields compact">
    ${number('count', 'Characters', 60, 1, 256)}
    ${number('temperature', 'Temperature', 0.8, 0.05, 5, 'any')}
    ${number('sampleSeed', 'Sampling seed', 1234, 0, 4294967295)}
    <button class="primary">Generate both</button>${button('compare', 'Find first difference', 'target', 'secondary')}</form>
    <div id="generated" role="status"></div>`
  const previous = atFirst && pos > 0 ? data.vocab[timeline.A[step - 1].top] : null
  return `<section class="analysis">
      <div class="spread"><h2>${status} · step ${step}</h2>
      ${atFirst ? button('prev', 'Last agreement', 'prev', 'link') : ''}</div>
      <div class="readout">
        <div class="prompt-line"><span>After</span>${fullPrompt(prompt)}${icon('arrow')}
        ${sides.map(s => `<span class="answer">${chip(s)}<bdi>${token(vocab[items[s].before.top])}</bdi></span>`).join('')}
        ${button('prompt', 'Edit prompt', null, 'link')}</div>
        ${previous != null ? `<p>Both predicted <bdi class="mono">${token(previous)}</bdi> one step earlier. Only the learning rate changed between branches.</p>` : ''}
        ${sky ? `<p>In these sentences the sky is <strong>blue</strong>. ${a.top === b.top
          ? (vocab[a.top] === 'b' ? 'Both branches picked the correct first letter.' : 'Neither picked the first letter yet.')
          : (vocab[a.top] === 'b' || vocab[b.top] === 'b' ? 'Only branch ' + (vocab[a.top] === 'b' ? 'A' : 'B') + ' picked the first letter.' : 'Both missed the first letter.')}
          ${pos < timeline.end ? button('last', 'Go to step ' + (timeline.base + timeline.end), 'end', 'link') : ''}</p>` : ''}
        ${prompt !== fixed ? '<p>The timeline marks disagreement on the original prompt. ' + button('resetPrompt', 'Use original', 'undo', 'link') + '</p>' : ''}
        ${[...prompt].length > a.ids.length ? '<p>Only the last ' + a.ids.length + ' characters fit the context.</p>' : ''}
        ${a.ids.includes(0) ? '<p>Unseen characters map to UNK.</p>' : ''}
      </div>
      <div class="tabs">${choices([['tokens', 'Next token'], ['attention', 'Attention'], ['update', 'Weight update'], ['generate', 'Generate']], tab)}</div>
      ${body}
      <details><summary>Check the match</summary>
        <p>Offsets are zero-based starting positions in the training split. The state ID covers the weights, optimizer moments, sampler and step.</p>
        ${sides.map(s => `<div class="line spread"><span>${s} · ${items[s].row.backend ?? 'start'} · ${items[s].row.update?.offsets.join(', ') ?? 'no batch'}</span><code>${items[s].hash}</code></div>`).join('')}
      </details>
    </section>`
}
