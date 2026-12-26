import { available } from './decision-view.js'
import { controls } from './transport.js'
import { button, iconButton, icon, fmt, num, signed, pct, seconds, esc, chip, fullPrompt,
  choices, token, select, number, field } from './ui.js'
import { distribution, heatmap } from './chart.js'

import { mathPanel } from './softmax.js'
import { causalPanel } from './causality.js'
import { spark, scoreAt, catalogue, guided, stageTitle, playbackBar, stageBody, customStage, metadata } from './stage.js'
import { attentionPanel, editStatus, weightPanel, updateGroups, testsPanel, examplesPanel } from './inspectors.js'

function navigation(page) {
  return `<nav id="rail" aria-label="Laboratory">${[['lab', 'Lab'], ['build','Build model'], ['studio', 'Teach 1.7B'], ['new', 'New run'], ['lora', 'LoRA'], ['study', 'Research'], ['files', 'Files'], ['guide', 'Guide']]
    .map(([id, text]) => `<button data-action="${id}" title="${text}" aria-label="${text}"
      ${page === id ? 'aria-current="page"' : ''}>${icon(id)}<span>${id==='studio'?'Teach<span class="v-scale"> 1.7B</span>':id==='build'?'Build<span class="model-word"> model</span>':text}</span></button>`).join('')}</nav>`
}

export function header(page, data, busy, hidden, movie) {
  const origin = { recorded: 'Recorded', live: 'Live', restored: 'Restored' }[movie ? 'recorded' : data?.source]
  const lab = page === 'lab'
  const ready = lab && !movie && !!data
  return `<div class="header-inner">
    <a class="brand" href="#lab" data-action="lab"><img src="assets/mark.svg" alt=""><strong>First Weights</strong></a>
    ${navigation(page === 'findings' || page==='selection' ? 'study' : page)}
    <div class="actions">
    ${lab && (data || movie) ? `<span class="state"><i></i>${origin} · ${movie || data.backend === 'cpu' ? 'CPU' : 'WebGPU'}</span>
      <span class="sr-only">${esc(movie?.config.title || data.config.title)}</span>
      ${ready && !busy ? iconButton('save', 'Save on this device', 'save') + iconButton('export', 'Export experiment', 'export') : ''}
      ${busy ? button('pause', 'Pause', 'pause', 'primary') + iconButton('stop', 'Stop worker and discard unsaved changes', 'close') :
        movie || data.source === 'recorded' ? button('reproduce', 'Train live', 'play', movie?.hidden?'secondary':'primary', 'title="Reproduce live from random weights on this device"') :
        !data.done ? button('train','Resume','play','primary') : button('fork', 'Fork here', 'fork', 'primary', !data.pairs.length ? 'disabled' : '')}` :
      '<a class="secondary" href="https://github.com/nazeeh111/First-Weights" rel="noopener" target="_blank">GitHub ' + icon('external') + '</a>'}
    </div>
  </div>`
}

export function stageActions(data) {
  return (data.source === 'recorded' ? button('share', 'Share', 'share', 'link') +
    button('fork', 'Fork here', 'fork', 'secondary') :
    (data.match ? button('share', 'Share', 'share', 'link') : !data.done && data.pairs.length ? button('fork','Fork here','fork','secondary') : '') + button('design', 'Experiment design', 'guide', 'link'))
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
  const clock = data.readings?.id === 'clock'
  let title = v.winner === 'tie' ? 'The branches tied' : 'Branch ' + v.winner + (p.treatment || clock ? ' had lower loss' : ' learned faster')
  let prefix = data.guess ? 'You picked ' + data.guess + '. ' : ''
  if (clock) {
    const a = data.readings.A.points.at(-1), b = data.readings.B.points.at(-1)
    const summary = s => s.other.correct + '/15 practiced and ' + s.main.correct + '/10 ' +
      (data.edits?.length ? 'probe sums' : 'unseen sums')
    if (summary(a) === summary(b)) {
      prefix += title + ' on the validation windows. '
      title = 'Both scored ' + summary(a)
    } else prefix += 'At step ' + a.step + ', A solved ' + summary(a) + '. B solved ' + summary(b) + '. '
  }
  return [title, prefix + (data.edits?.length ? 'Mean validation loss over ' : 'Mean held-out loss over ') + v.n + ' paired steps was ' + fmt(v.meanA) + ' for A and ' +
    fmt(v.meanB) + ' for B. Lower is better.']
}

export function livePanel(data, busy, pos, metric, playing) {
  const { base, end, verdict: v, A, B } = data.timeline
  const p = data.pairs[data.active], at = base + pos
  const [title, message] = verdict(data, busy)
  const done = data.done
  const probes = data.readings
  const challenge = probes && ['main','other'].includes(metric)
  const metrics = [['loss', data.edits?.length ? 'Validation loss' : 'Held-out loss'],['confidence','Top probability']]
  if (probes) {
    metrics.push(['main',probes.label])
    if (probes.other) metrics.push(['other',probes.other])
  }
  const info = s => {
    if (challenge) {
      const point = scoreAt(probes, s === A ? 'A' : 'B', at)
      const reading = point?.[metric]
      return reading ? reading.correct + '/' + reading.total + ' @ ' + point.step : '—'
    }
    return metric === 'confidence' ? pct(s[at].confidence) : fmt(s[at].valid)
  }
  return `
    <div class="intro spread">
    <div><span class="phone-source">${data.source === 'recorded' ? 'Recorded' : data.source === 'restored' ? 'Restored' : 'Live run'} · ${data.backend === 'cpu' ? 'CPU' : 'WebGPU'}</span><h1>${title}</h1><p>${message}</p></div>
    <div class="actions">
      ${!busy && available(data,at)?button('decide','Replay one change','undo','secondary'):''}
      ${busy ? controls(false,true,true,v?.first) :
        !done ? button('step', 'One step', 'next', 'secondary') + (p?button('fork','Fork here','fork','secondary'):'') :
          data.source === 'recorded' ? button('fork', 'Fork here', 'fork', 'secondary') : ''}
    </div>
    </div>
    <section class="timeline">
      <div class="spread plot-heading">
        <div class="tabs">${choices(metrics, metric)}</div>
        <div class="legend" id="legend">
          ${p ? [A, B].map((series, j) => {
            const s = j ? 'B' : 'A'
            return `<span><i class="swatch ${s}"></i>${s} · ${p['rate' + s]} <b class="mono">${info(series)}</b></span>`
          }).join('') : 'Shared · ' + info(A)}
        </div>
      </div>
      ${challenge ? `<div class="challenge-curve">${spark(probes,base + end,base,at,false,false,metric)}
        <div class="spread small"><span>0</span><span>Correct answers · sampled every ${probes.interval} steps</span><span>${base + end}</span></div></div>` : '<div id="plot"></div>'}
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

function keptHistory(pair,treatment) {
  if(pair?.treatment!=='once')return ''
  const original=pair.parent?'parent branch '+pair.parent.side:'the original'
  return `<div id="new-history" role="region" aria-label="Alternative history" tabindex="-1">
    <strong>Changed one ${treatment?.rate==null?'batch':'learning rate'} at step ${pair.base+1}</strong>
    <p>A replays ${original}. B changes only that step.</p>
    ${pair.parent?button('parentPair','Return to parent','undo','secondary'):''}</div>`
}

export function viewer(data, hidden, pos, metric, playing, busy, lens, field, edit) {
  if (guided(data)) return `${stageTitle(data.lesson, busy ? '' : stageActions(data), busy,data.config.prompt)}
    <div id="spotlight">${stageBody(data, pos, lens, null, data.config.prompt, null, busy)}</div>
    <div id="top" tabindex="-1">${playbackBar(data, pos, playing, busy, field, lens, edit)}</div>
    <div id="compare-meta">${busy ? '' : metadata(data)}</div>
    <div id="map-area"></div>
    <div id="inspector" tabindex="-1">${busy ? '<p>Pause to inspect weights or save the run.</p>' : '<p role="status">Restoring this step…</p>'}</div>`

  const p = data.pairs[data.active]
  return `<div class="legacy-top spread">${data.source === 'recorded' ? catalogue(data.lesson, busy) :
    '<h2>' + esc(data.config.title) + '</h2>' + button('lessons','Recordings','lab','link', busy ? 'disabled' : '')}${!hidden && data.source === 'recorded' ? button('share', 'Share', 'share', 'link') : ''}</div>
    ${hidden||busy?'':keptHistory(p,data.treatment)}
    ${hidden?'':'<div id="labScope">'+customStage(data,pos,lens,null,p?.prompt ?? data.config.prompt,null,busy)+'</div>'}<div id="top" tabindex="-1">${hidden ? wager(data) : livePanel(data, busy, pos, metric, playing)}</div>
    ${data.edits?.length ? `<p class="edit-warning">Branch${data.edits.length === 1 ? '' : 'es'} ${data.edits.join(' and ')} inherited edited training data. Test and validation prompts may now have appeared in training.</p>` : ''}
    ${data.readings?.id === 'clock' ? `<p class="task-line">Add on a five-hour clock. Compare the 15 practiced sums with the 10 ${data.edits?.length ? 'probe' : 'held-out'} sums. A lower loss over the whole text can still hide wrong answers. ${button('tests','Inspect sums','target','link',busy ? 'disabled' : '')}</p>` : ''}
    <div id="comparison" class="meta">
      ${data.pairs.length > 1 ? select('pair', 'Comparison', data.pairs.map((r, i) =>
        [i, '#' + (i + 1) + (r.parent ? ' from #' + (r.parent.pair + 1) + r.parent.side + ' · step ' + r.base : ' · original')]), data.active,
      'id="pair" ' + (busy ? 'disabled' : '')) : ''}
      ${stat('Parameters', num(data.params))}${stat('Context', data.config.spec.context + ' characters')}
      ${stat('Seed', data.config.spec.seed)}
      ${stat('Data', data.builtIn ? 'Color sentences' : data.readings?.id === 'clock' ? 'Clock sums' : data.lesson === 'copy' ? 'Loops' : 'Local text')}
      ${p && !hidden ? stat('Fork', 'Step ' + p.base) : ''}
      ${!hidden && data.elapsed ? stat('Training', seconds(data.elapsed)) : ''}
      ${button('settings', 'Run details', 'controls', 'link')}${button('keys','Keyboard','keys','link')}
    </div>
    ${hidden ? '' : '<div id="map-area"></div>'}
    <div id="inspector" tabindex="-1">${busy ? '<p>Training continues in a worker. Pause to inspect a checkpoint.</p>' :
      '<p role="status">Reading the selected weights…</p>'}</div>`
}

function strip(probe, vocab, prompt) {
  const truncated = [...prompt].length > probe.ids.length
  return `<div class="tokens" role="group" aria-label="Input tokens">${truncated ? '<span>…</span>' : ''}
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
    ${intervention && (!intervention.side || intervention.side === side) ? (item.after ? `<p>Effect on original pick <bdi class="mono">${token(vocab[id])}</bdi> · ${signed(100 * diff, Math.abs(diff) < 0.0001 ? 4 : 2)} percentage points</p>` :
      '<p>No update at this checkpoint to undo.</p>') : ''}
    ${distribution(probe, vocab, side)}
    <details><summary>All ${vocab.length} scores and probabilities</summary>
      <div class="small spread"><span>Token</span><span>Probability · logit</span></div>
      ${distribution(probe, vocab, side, true)}</details>
    ${probe.components ? `<details><summary>Where the winning score came from</summary>
    <p>Each residual term’s contribution to the winning logit, using the final normalization scale. This decomposition describes the prediction.</p>
    ${(probe.components || []).map(c => `<div class="spread line"><span>${c.name}</span><span class="mono">${signed(c.value, 4)}</span></div>`).join('')}
    <div class="spread line"><strong>Logit</strong><span class="mono">${signed(probe.logits[probe.top], 4)}</span></div>
    </details>` : ''}</section>`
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
  const { hidden, pos, tab, prompt, intervention, lens } = options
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
  const focus = items[lens.side]
  const lesson = guided(data)
  const comparison = pair?.treatment === 'once' ? 'B changed one '+(data.treatment?.rate==null?'batch':'rate')+' at step '+(pair.base+1)+'. The remaining recipe matched A.' :
    pair?.treatment === 'omit' ? 'B ignored one target on the first update. Both branches saw the same text.' :
    pair?.treatment === 'example' ? 'One training example changed on B at the first update.' :
    pair?.treatment ? 'Only the training text changed between branches.' :
      pair?.rateA === pair?.rateB ? 'Both learning rates are equal.' : 'Only the learning rate changed between branches.'
  const muteChoices = [['off', 'No intervention'], ['weight', 'Undo largest weight change']]
  if (pos > 0 && !pair?.treatment && items.A.row.backend === 'cpu') muteChoices.push(['rate', 'Swap rates for this update'])
  for (let l = 0; l < data.config.spec.layers; l++) for (let h = 0; h < data.config.spec.heads; h++) {
    muteChoices.push([l + '-' + h, 'Mute layer ' + (l + 1) + ' · head ' + (h + 1)])
  }
  if (intervention?.side) {
    const what=intervention.kind==='activation'?'Activation edit':intervention.kind==='head'?'Muted head':'Weight edit'
    muteChoices.unshift(['current',what+' · branch '+intervention.side])
  }
  const target = intervention?.side ? 'current' : intervention?.kind === 'head' ? intervention.layer + '-' + intervention.head : intervention?.kind || 'off'
  let body = ''
  if (tab === 'tokens') body = `
    <div class="intervention">${select('effect', 'Test a change', muteChoices, target, 'id="effect"')}
    ${button('patch', 'Patch an activation', 'fork', 'secondary')}
    <span>${intervention?.kind === 'rate'
      ? 'Only this step uses the other rate. Each model keeps its own history, batch and optimizer.'
      : intervention ? 'Only the displayed predictions change. The timeline and saved weights stay intact.'
        : 'Try a change on copies. The saved weights stay intact.'}</span></div>
    <div class="lower">${sides.map(s => effectCard(items[s], s, vocab, intervention)).join('')}</div>
    ${mathPanel(data,items,lens)}`
  if (tab === 'attention') body = attentionPanel(data, focus, lens)
  if (tab === 'changes') body = updateGroups(data, focus, lens)
  if (tab === 'tests') body = testsPanel(data, items, lens)
  if (tab === 'examples') body = examplesPanel(data, focus, lens)
  if (tab === 'update') body = weightPanel(data, focus, lens) +
    `<details><summary>Largest movements and embedding matrices</summary>
    <div class="lower">${sides.map(s => updatePanel(items[s], s, data)).join('')}</div></details>`
  if (tab === 'generate') body = `
    <p>Generation uses the unedited checkpoint. Temporary changes are cleared when you open this tab. Sample with a separate random stream or compare greedy continuations up to their first disagreement.</p>
    <form id="sample-form" class="fields compact">
    ${number('count', 'Characters', 60, 1, 256)}
    ${number('temperature', 'Temperature', 0.8, 0.05, 5, 'any')}
    ${number('sampleSeed', 'Sampling seed', 1234, 0, 4294967295)}
    <button class="primary">Generate both</button>${button('compare', 'Find first difference', 'target', 'secondary')}</form>
    <div id="generated" role="status"></div>`
  const previous = atFirst && pos > 0 ? data.vocab[timeline.A[step - 1].top] : null
  return `${lesson ? causalPanel(data, items, lens, step, intervention) : ''}<section class="analysis" tabindex="-1" aria-label="Inspect this checkpoint">
      <div class="spread"><h2>${status} · step ${step}</h2>
      ${atFirst ? button('prev', 'Last agreement', 'prev', 'link') : ''}</div>
      <div class="readout">
        <div class="prompt-line"><span>${intervention ? 'Before edits · after' : 'After'}</span>${fullPrompt(prompt)}${icon('arrow')}
        ${sides.map(s => `<span class="answer">${chip(s)}<bdi>${token(vocab[items[s].before.top])}</bdi></span>`).join('')}
        ${button('prompt', 'Edit prompt', null, 'link')}</div>
        ${previous != null ? `<p>Both predicted <bdi class="mono">${token(previous)}</bdi> one step earlier. ${comparison}</p>` : ''}
        ${sky ? `<p>In these sentences the sky is <strong>blue</strong>. ${a.top === b.top
          ? (vocab[a.top] === 'b' ? 'Both branches picked the correct first letter.' : 'Neither picked the first letter yet.')
          : (vocab[a.top] === 'b' || vocab[b.top] === 'b' ? 'Only branch ' + (vocab[a.top] === 'b' ? 'A' : 'B') + ' picked the first letter.' : 'Both missed the first letter.')}
          ${pos < timeline.end ? button('last', 'Go to step ' + (timeline.base + timeline.end), 'end', 'link') : ''}</p>` : ''}
        ${prompt !== fixed ? '<p>The timeline marks disagreement on the original prompt. ' + button('resetPrompt', 'Use original', 'undo', 'link') + '</p>' : ''}
        ${[...prompt].length > a.ids.length ? '<p>Only the last ' + a.ids.length + ' characters fit the context.</p>' : ''}
        ${a.ids.includes(0) ? '<p>Unseen characters map to UNK.</p>' : ''}
      </div>
      ${lesson ? `<details class="criteria"><summary>How to read the timeline and the two scores</summary>
        <p>Each point is a fresh test on a fixed set. A marker requires at least 75% correct at three consecutive samples, spaced ${data.readings.interval} steps apart. It marks the first qualifying sample. Changes in between are unresolved. A single right answer can occur much earlier.</p>
        <p>${sides.map(s => {
          const r = data.readings[s].onset
          return s + (r ? ' first qualified at step ' + r.step + ', confirmed at ' + r.confirmed + '.' : ' has no sustained crossing in this run.')
        }).join(' ')} The first disagreement checks the original prompt after every paired step.</p>
        <p>The winner has lower mean validation loss over all paired updates. It can differ from the leader on a particular prompt or test set.</p>
      </details>` : ''}
      <div class="tabs">${choices([['tokens', 'Next token'], ['attention', 'Attention'], ['update', 'Weights'], ['changes', 'Isolate update'],
        ['examples', 'Training examples'], ...(data.readings ? [['tests', 'Tests']] : []), ['generate', 'Generate']], tab)}</div>
      ${editStatus(data, items, intervention)}
      ${body}
      <details><summary>Check the match</summary>
        <p>Offsets are zero-based starting positions in the training split. The state ID covers the weights, optimizer moments, sampler and step. ${comparison}</p>
        ${sides.map(s => `<div class="line spread"><span>${s} · ${items[s].row.backend ?? 'start'} · ${items[s].row.update?.offsets.join(', ') ?? 'no batch'}</span><code>${items[s].hash}</code></div>`).join('')}
      </details>
    </section>`
}
