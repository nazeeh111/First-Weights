
import { stories } from '../runs/frames.js'
import { lessons, expectedFor, recipe } from './lessons.js'
import { button, icon, iconButton, fmt, pct, esc, chip, token, seconds, num, select, fullPrompt, signed } from './ui.js'

export const tracks = ['A', 'B']
export const guided = data => !!data && !!data.readings && ['copy', 'flags', 'conflict'].includes(data.lesson) &&
  !data.config.tests && data.active === 0

const copy = {
  title: 'When does it learn to copy?',
  lead: 'Watch a tiny transformer learn from random weights. Can it finish a loop it’s never seen before?',
  wager: 'Which branch learns faster?',
  why: 'At step 128 we copy the model. Same letters, same order. Only the learning rate changes.',
  judge: 'Lower average loss on unseen text wins.',
  labels: ['Smaller updates', 'Larger updates'],
  short: ['Rate 0.001', 'Rate 0.005']
}
const flags = {
  title: 'Can it keep the old rule?',
  lead: 'The model learned a code. Now a different cue introduces a new code. Watch which answers survive.',
  wager: 'Which keeps the old code?',
  why: 'At step 112 both start the second lesson. A still sees the old code about half the time. B only sees the new one.',
  judge: 'Lower mean loss on the old code wins.',
  labels: ['Mixed practice', 'New code only'],
  short: ['Reminders', 'No reminders']
}
const conflict = {
  title: 'When does new evidence win?',
  lead: 'One cue gets two incompatible answers. Follow the model as the evidence changes.',
  wager: 'Which keeps the first answer?',
  why: 'At step 112 both continue on the same cues. A keeps seeing the original labels. B gets the opposite labels.',
  judge: 'Lower mean loss on the old code wins.',
  labels: ['Original labels', 'Reversed labels'],
  short: ['Original labels', 'Reversed labels']
}
export const scenarios = { copy, flags, conflict }
export const isFeature = key => Object.hasOwn(scenarios, key)
const short = { copy: 'Copying', flags: 'Forgetting', conflict: 'Contradiction', sky: 'Sky colors' }

export function catalogue(active, disabled = false) {
  return `<nav class="catalogue" aria-label="Experiments">${Object.keys(lessons).map((key, i) =>
    button('lesson', '<span>0' + (i + 1) + '</span>' + short[key], null, '', 'data-key="' + key +
      '" aria-pressed="' + (key === active) + '" title="' + esc(lessons[key].description) + '" ' + (disabled ? 'disabled' : ''))).join('')}</nav>`
}

export function lens(spec) {
  return { layer: spec.layers - 1, head: 0, side: 'B', position: null, channel: 0, index: null, focus: null, mask: 15 }
}

// This small projection contains measured frames only. No future readings
// appear in the DOM while the player is waiting for a prediction.
export function movieFor(key) {
  const { frames, config, readings, vocab, params, score } = stories[key]
  const { spec } = recipe(key)
  return { key, frames, config: { ...config, spec }, index: frames.findIndex(f => f.step === config.warmup),
    readings, vocab, params, score, hidden: true, guess: null, running: false, waiting: false }
}

export function stageTitle(key, actions, disabled = false) {
  const lesson = scenarios[key]
  return `<div class="stage-title">
    <div class="spread">${catalogue(key, disabled)}<div class="actions">${actions}</div></div>
    <h1>${lesson.title}</h1><p>${lesson.lead}</p></div>`
}

export function headButtons(spec, lens) {
  return `<div class="head-buttons" role="group" aria-label="Attention head">${Array.from({ length: spec.layers }, (_, layer) =>
    Array.from({ length: spec.heads }, (_, head) => button('head', 'L' + (layer + 1) + 'H' + (head + 1), null, '',
      'data-layer="' + layer + '" data-head="' + head + '" aria-label="Layer ' + (layer + 1) + ', head ' + (head + 1) +
      '" aria-pressed="' + (lens.layer === layer && lens.head === head) + '"')).join('')).join('')}</div>`
}

export function sideButtons(selected) {
  return `<div class="side-buttons" role="group" aria-label="Inspect branch">${tracks.map(s =>
    button('side', 'Branch ' + s, null, s, 'data-side="' + s + '" aria-pressed="' + (s === selected) + '"')).join('')}</div>`
}

// Each arch starts at the last input, with endpoint and stroke determined by
// that head's softmax row. The little moving marks indicate the read direction.
function arcs(weights, ids, vocab, selected, enabled) {
  const n = ids.length
  const x = j => 100 * j + 50
  const last = x(n - 1)
  const span = n * 100
  const strongest = weights.indexOf(Math.max(...weights))
  const curves = weights.map((p, i) => {
    const self = i === n - 1
    const h = 12 + 104 * ((n - 1 - i) / Math.max(1, n - 1)) ** .64
    const path = self ? `M${last} 119 c65 -54 37 -108 0 -48 q-20 32 0 48` :
      `M${last} 119 C${last} ${119 - h * 1.3},${x(i)} ${119 - h * 1.3},${x(i)} 119`
    const width = 1 + 7.5 * Math.sqrt(p)
    return `<g class="${i === selected ? 'focus-arc' : ''}" opacity="${i === selected ? 1 : .17 + Math.sqrt(p) * .83}">
      <path d="${path}" pathLength="100" vector-effect="non-scaling-stroke" stroke-width="${width}"/>
      ${p > .03 ? `<path class="pulse" d="${path}" pathLength="100" vector-effect="non-scaling-stroke" stroke-width="${Math.min(2.2, width)}" style="animation-delay:-${i * .47}s"/>` : ''}
    </g>`
  }).join('')
  const label = weights.map((w, j) => (j + 1) + ' ' + token(vocab[ids[j]]) + ' ' + pct(w)).join(', ')
  return `<div class="arc-map" style="--n:${n};--compact:${Math.max(1, n / 7)}">
    <svg class="arches" viewBox="0 0 ${span} 120" preserveAspectRatio="none" role="img" aria-label="Attention at the last token. ${label}">${curves}</svg>
    <div class="letters">${ids.map((id, j) => {
      const p = weights[j]
      const title = 'Position ' + (j + 1) + ' · ' + token(vocab[id]) + ' · ' + pct(p)
      const glyph = token(vocab[id])
      return `<button type="button" data-action="point" data-at="${j}" title="${title}" aria-label="${title}"
       aria-pressed="${j === selected}" style="--mass:${Math.sqrt(p)}" class="letter ${j === strongest ? 'strongest' : ''} ${j === n - 1 ? 'query' : ''}" ${enabled ? '' : 'disabled'}>
        <bdi class="${glyph.length > 1 ? 'long' : ''}">${glyph}</bdi><small>${p > 0 && p < .005 ? '&lt;1' : Math.round(100 * p)}%</small>
      </button>`
    }).join('')}</div></div>`
}

function explanation(key, prompt, target) {
  if (key === 'copy' && target?.source != null) {
    const motif = [...prompt].slice(0, target.size)
    return 'The loop ' + fullPrompt(motif.join('')) + ' repeats. After ' +
      fullPrompt(motif[target.key]) + ' comes ' + fullPrompt(target.answer) + '.'
  }
  if (key === 'flags' && target) return 'The ' + (prompt.startsWith('0') ? 'old' : 'new') + ' code maps ' +
    fullPrompt(prompt) + ' to ' + fullPrompt(target.answer) + '.'
  if (key === 'conflict' && target) return 'The old label is ' + fullPrompt(target.answer) + '. The new one is ' + fullPrompt(target.alternative) + '.'
  return 'Each arc shows how strongly the last character attends to an input.'
}

function topReadout(probe, vocab, old, target) {
  const t = target && vocab.indexOf(target.answer)
  const winner = probe.top
  const delta = old && old.probs[winner]
  const showTarget = target && t > 0 && (t !== winner || old)
  return `<div class="prediction-line">
    <span class="caption">${old ? 'After edit' : 'Next token'}</span>
    ${old ? '<span class="was">' + token(vocab[old.top]) + '</span>' + icon('arrow') : ''}
    <bdi>${token(vocab[winner])}</bdi>
    <strong>${pct(probe.probs[winner])}</strong>
    ${showTarget ? `<span class="p-target">${token(vocab[t])} &nbsp;${old ? pct(old.probs[t]) + ' → ' : ''}${pct(probe.probs[t])}</span>` :
      old ? '<span class="p-target">' + signed((probe.probs[winner] - delta) * 100, 2) + ' pp</span>' : ''}
  </div>`
}

export function signal({ key, spec, vocab, prompt, before, after, lens, enabled, step, shared, edit, film }) {
  const { layer, head, side, position } = lens
  const ids = before.ids ?? [...prompt].slice(-spec.context).map(c => Math.max(0, vocab.indexOf(c)))
  const weights = Array.isArray(before.attention[0][0]) ? before.attention[layer][head] : before.attention[layer * spec.heads + head]
  const target = expectedFor(key, prompt)
  const selected = position ?? weights.indexOf(Math.max(...weights))
  const pinned = position != null && ids[selected] != null
  const explain = pinned ? 'The final ' + fullPrompt(vocab[ids.at(-1)] || 'UNK') + ' puts ' + pct(weights[selected]) +
    ' of this head’s attention on position ' + (selected + 1) + '.' : explanation(key, prompt, target)
  return `<section class="signal ${shared ? 'shared' : side}">
    <div class="spread signal-head"><span class="caption"><i></i>${after ? 'Original attention' : 'Attention'}<span class="optional"> · ${shared ? 'Shared' : 'Branch ' + side}</span></span>${headButtons(spec, lens)}</div>
    <div class="arc-viewport"><div class="arc-inner" style="--slots:${ids.length}">${arcs(weights, ids, vocab, selected, enabled)}</div></div>
    <div class="spread signal-caption"><span>${explain}</span>
    ${film ? button('aboutHeads', 'Read the arcs', 'guide', 'link') : '<div class="actions">' +
        (key === 'copy' && prompt === 'BEACHBE' ? button('why','Why this letter?', 'target', 'link') : '') +
        button('prompt', 'Edit prompt', null, 'link') + '</div>'}</div>
    <div class="base-strip">${topReadout(after || before, vocab, after ? before : null, target)}
      ${!film ? (after ? button('undo', 'Restore', 'undo', 'secondary') :
        '<div class="actions">' + button('mute', 'Mute head', null, 'secondary') +
        (key === 'copy' && prompt === 'BEACHBE' ? button('swap', 'Swap signal', 'fork', 'secondary') : button('patch', 'Patch', 'fork', 'secondary')) + '</div>')
        : `<div class="small">Step <strong class="mono">${step}</strong></div>`}
    </div>
    ${after ? `<div class="edit-line">${describeEdit(edit)} · Prediction only. Checkpoint intact.</div>` : ''}
  </section>`
}

export function describeEdit(e) {
  const head = 'L' + (e.layer + 1) + 'H' + (e.head + 1)
  if (e.kind === 'head') return 'Muted ' + head + ' at all positions'
  if (e.kind === 'activation') {
    const locus = e.stage === 'head' ? head : 'L' + (e.layer + 1) + ' ' + (e.stage === 'mlp' ? 'feed-forward' : 'residual')
    return locus + ' · ' + (e.position == null ? 'last position' : 'position ' + (e.position + 1)) +
      (e.channel != null ? ', channel ' + (e.channel + 1) : '') + (e.donor != null ? ' from ' + fullPrompt(e.donor) : ' set to ' + e.value)
  }
  if (e.kind === 'weight') return e.index == null ? 'Restored largest weight change' : 'Weight ' + e.index + ' set to ' + e.value
  return 'Other learning rate on this step'
}

function wager(key, config) {
  const lesson = scenarios[key]
  return `<section class="wager-panel">
    <div><span class="caption">Your prediction</span><h2>${lesson.wager}</h2><p>${lesson.why}</p></div>
    <div class="guess-options">${tracks.map((s, i) => button('guess' + s,
      chip(s) + '<b>' + lesson.labels[i] + '</b>' + (key === 'copy' ? '<code>' + config['rate' + s] + '</code>' : '') + icon('arrow'),
      null, 'guess ' + s)).join('')}</div>
    <div class="wager-bottom"><span class="small">${lesson.judge}</span>
    ${button('reveal', 'Watch without picking', 'play', 'link')}</div>
  </section>`
}

export function scoreAt(readings, side, step) {
  return readings[side].points.findLast(p => p.step <= step)
}

function scorePanel({ key, config, step, readings, lens, score, guess, end, busy, film, vocab, a, b, edited, elapsed, status }) {
  const shared = step <= config.warmup
  const line = scenarios[key]
  const chosen = lens.side
  const selected = scoreAt(readings, chosen, step)
  const ready = !film && !busy && score?.done
  const note = !ready ? (shared ? (step === 0 ? 'Starting from random weights' : 'Learning together') : 'Training two branches') :
    score.winner === 'tie' ? 'Both branches tied' : 'Branch ' + score.winner + (key === 'copy' ? ' learned faster' : ' kept the old code better')
  return `<section class="score-panel">
    <div class="spread"><span class="caption">${ready ? 'Result' : 'Step ' + step + ' / ' + end}</span>
    ${guess ? '<span class="small">You picked ' + esc(guess) + '</span>' : busy ? '<span class="small">' + seconds(elapsed) + '</span>' : ''}</div>
    <h2>${note}</h2>
    <p>${ready ? 'Mean ' + (key === 'copy' ? 'held-out' : 'old-code') + ' loss was ' + fmt(score.meanA) + ' for A and ' +
      fmt(score.meanB) + ' for B. Lower wins.' : shared ? 'The two branches start with identical weights and optimizer at step ' + config.warmup + '.' : line.judge}</p>
    <div class="scores">
      <div class="score-label"><span>Inspect</span><span>Next</span><span>${readings.label}</span><span>${readings.other}</span></div>
      ${tracks.map((s, j) => {
        const point = scoreAt(readings, s, step)
        const probe = j && b ? b : a
        const score = field => !point?.[field] ? '—' : point[field].correct + '<small>/' + point[field].total + '</small>'
        return button('side', '<span>' + chip(s) + '<small>' + (key === 'copy' ? 'Rate ' + config['rate' + s] : line.short[j]) + '</small></span><bdi>' +
          token(vocab[probe.top]) + '</bdi><span>' + score('main') + '</span><span>' + score('other') + '</span>',
          null, 'score ' + s, 'data-side="' + s + '" aria-label="Inspect branch ' + s + '" aria-pressed="' + (s === chosen) + '"')
      }).join('')}
    </div>
    <div class="score-foot small">${edited ? 'Unedited scores' : 'Correct answers'} · step ${selected?.step ?? 0}
      ${film || busy ? '' : button('tests', 'See tests', 'target', 'link')}</div>
    ${status || ''}
  </section>`
}

export function spark(readings, max, fork, step, hidden, film, field) {
  const x = j => (j / Math.max(1, max)) * 1000
  const y = p => 98 - 94 * p[field].correct / p[field].total
  const points = s => readings[s].points.filter(p => p.step <= (hidden ? fork : film ? step : max))
  const trace = (rows, color) => {
    if (!rows.length) return ''
    return `<polyline class="trace ${color}" points="${rows.map(p => x(p.step) + ',' + y(p)).join(' ')}"/>`
  }
  const shared = points('A').filter(p => p.step <= fork)
  const stroke = (s, row) => {
    if (!row) return ''
    return `<span class="read-point ${s}" style="left:${x(row.step) / 10}%;top:${y(row)}%"></span>`
  }
  const edge = x(fork) / 10
  const message = (field === 'main' ? readings.label : readings.other) + ' accuracy sampled every ' + readings.interval + ' steps'
  return `<div class="spark" aria-label="${message}" role="img">
    <svg viewBox="0 0 1000 100" preserveAspectRatio="none">
      ${[4, 51, 98].map(height => `<path d="M0 ${height}H1000" vector-effect="non-scaling-stroke" class="grid"/>`).join('')}
      ${trace(shared, 'shared')}
      ${!hidden ? ['B','A'].map(s => trace(points(s).filter(p => p.step >= fork), s)).join('') : ''}
    </svg>
    <span class="y-top">100%</span><span class="y-bottom">0%</span>
    ${fork < max ? `<i class="fork-line" style="left:${edge}%"><span>Fork · ${fork}</span></i>` : ''}
    ${hidden ? shared.map(point => stroke('shared sample', point)).join('') : ''}
    <i class="read-line" style="left:${x(step) / 10}%"></i>
    ${step <= fork ? stroke('shared', scoreAt(readings, 'A', step)) : tracks.map(s => stroke(s, scoreAt(readings, s, step))).join('')}
  </div>`
}

function reel({ config, step, end, playing, readings, score, hidden, film, busy, field, waiting, firstHit }) {
  const finish = config.warmup + config.updates
  const max = hidden ? config.warmup : film || busy ? finish : end
  const limit = hidden ? config.warmup : end
  const choose = !film && !busy
  const onset = readings.B.onset
  const timeline = spark(readings, max, config.warmup, step, hidden, film && !hidden, field)
  const preview = scoreAt(readings, 'A', step)?.[field]
  const jumps = choose ? [
    [0, 'Random weights'], [config.warmup, 'Fork'],
    [score?.first && score.first + config.warmup, 'First disagreement', 'first'],
    [firstHit, 'B’s first correct guess', 'hit'],
    [onset?.step, (readings.id === 'copy' ? 'B copies' : 'Old code') + ' ≥75%', 'onset'],
    [end, 'End', 'last']
  ].filter(([at]) => at != null && at <= end).sort((a,b) => a[0] - b[0]) : []
  return `<section class="reel${hidden ? ' prologue' : ''}">
    <div class="spread reel-head">
      <div class="actions"><h2>${hidden ? 'Before the fork' : 'Training history'}</h2>
        ${button('toggleScore', esc(field === 'main' ? readings.label : readings.other) + ' · accuracy ' + icon('down'), null, 'link')}
      </div>
      <div class="actions">${hidden ? button('seed', playing ? 'Pause' : 'Replay to fork', playing ? 'pause' : 'undo', 'link') :
        film ? button('filmPlay', playing ? 'Pause' : 'Play', playing ? 'pause' : 'play', 'secondary') +
        button('skip', waiting ? 'Opening weights…' : 'Skip to end', 'end', 'link', waiting ? 'disabled' : '') :
        busy ? button('pause', 'Pause', 'pause', 'primary') :
        (end < finish ? button('step', 'One step', 'next', 'secondary') + button('train', 'Train', 'play', 'primary') : '') +
        iconButton('prev', 'Previous step', 'prev', step === 0 ? 'disabled' : '') +
        iconButton('play', playing ? 'Pause replay' : 'Play replay', playing ? 'pause' : 'play', end === 0 ? 'disabled' : '') +
        iconButton('next', 'Next step', 'next', step >= end ? 'disabled' : '')}
        <span class="step-count">Step <strong id="step">${step}</strong> / ${max}</span>
      </div>
    </div>
    <div class="preview-plot">
    <div class="timeline-box">
      ${timeline}
      <input type="range" id="${film ? 'film-scrub' : 'scrub'}" aria-label="Training step" min="0" max="${limit}"
        step="${film ? readings.interval : 1}" value="${step}" style="--amount:${step * 100 / Math.max(1, limit)}%;width:${limit * 100 / Math.max(1, max)}%" ${busy ? 'disabled' : ''}>
      <span class="tick-left">0 <span>· Random weights</span></span><span class="tick-right">${hidden ? 'Fork · ' : ''}${max}</span>
    </div>
    ${hidden ? `<div class="preview-readout">
      <span class="caption">Correct next tokens</span>
      <strong>${preview?.correct ?? 0}<span> / ${preview?.total ?? 0}</span></strong>
      <p>${field === 'main' ? (readings.id === 'copy' ? 'Letters in new loops' : 'Original code') : esc(readings.other)} · step ${step}</p>
      <div class="fragments" aria-hidden="true">${Array.from({length:preview?.total ?? 0}, (_,i) => '<i' + (i < preview.correct ? ' class="filled"' : '') + '></i>').join('')}</div>
    </div>` : ''}
    </div>
    ${jumps.length ? '<div class="jumps">' + jumps.map(([n, label, action]) =>
      button(action || 'jump', label + ' <code>' + n + '</code>', null, '', 'data-step="' + n + '" aria-pressed="' + (step === n) + '"')).join('') + '</div>' : ''}
  </section>`
}

export function metadata({ config, params, elapsed, pairs, active, match, exact }, film) {
  const s = config.spec
  return `<div class="meta stage-meta">
    ${pairs?.length > 1 ? select('pair', 'Comparison', pairs.map((r, i) =>
      [i, '#' + (i + 1) + (r.parent ? ' from #' + (r.parent.pair + 1) + r.parent.side + ' · step ' + r.base : ' · original')]), active, 'id="pair"') : ''}
    <span>${num(params)} parameters</span><span>${s.layers} layers × ${s.heads} heads</span><span>Seed ${s.seed}</span>
    ${elapsed ? '<span>' + seconds(elapsed) + '</span>' : ''}
    ${match ? '<span class="pass">' + icon('check') + (exact ? ' Exact reproduction' : ' Training states match') + '</span>' : ''}
    ${film ? button('design', 'Experiment design', 'guide', 'link') : button('settings', 'Run details', 'controls', 'link')}
  </div>`
}

export function filmView(movie, lens, field) {
  const { key, frames, config, readings, hidden, index, vocab, score, guess, running, waiting } = movie
  const { step, a, b } = frames[index]
  const end = config.warmup + config.updates
  const args = { key, step, a, b, vocab, readings, score, guess, config, lens, end, film: true, hidden, playing: running, field, waiting }
  return `<div class="deck ${hidden ? 'opening' : 'watching'}">
    ${signal({ ...args, spec: config.spec, prompt: config.prompt, before: lens.side === 'B' && b ? b : a, shared: !b, enabled: true })}
    ${hidden ? wager(key, config) : scorePanel(args)}
  </div>${reel(args)}${metadata(movie, true)}`
}

function firstHit(data) {
  const { config, lesson, timeline, vocab } = data
  if (lesson !== 'copy') return
  const correct = expectedFor(lesson, config.prompt)
  if (!correct) return
  return timeline.B.find(row => row.step > timeline.base && vocab[row.top] === correct.answer)?.step
}

function checkpointStory(data, step, prompt, edit, items) {
  const { timeline, lesson, vocab, config, readings } = data
  if (prompt !== config.prompt) return ''
  const first = timeline.verdict?.first
  const heading = (label, message, action = '') => `<div class="time-note">
    <span class="caption">${label}</span><p>${message}</p><div class="actions">${action}</div></div>`
  if (first && timeline.base + first === step) {
    const from = token(vocab[timeline.A[step-1].top])
    const a = token(vocab[items.A.before.top]), b = token(vocab[items.B.before.top])
    const same = `One step ago both chose <bdi>${from}</bdi>. Now A picks <bdi>“${a}”</bdi> and B picks <bdi>“${b}”</bdi>.`
    if (lesson === 'copy' && items.A.row.backend === 'cpu' && config.rateA !== config.rateB) {
      const effect = edit?.kind === 'rate'
      const description = effect ? ` With this update’s rates exchanged, A picks <bdi>“${token(vocab[items.A.after.top])}”</bdi> and B picks <bdi>“${token(vocab[items.B.after.top])}”</bdi>.` :
        ' Try exchanging the rates for this update alone.'
      return heading('First disagreement', same + description,
        button(effect ? 'undo' : 'exchange', effect ? 'Restore rates' : 'Exchange rates', 'undo', 'secondary') +
        button('isolate', 'Explain B’s update', 'arrow', 'link'))
    }
    return heading('First disagreement',same,button('prev','Last agreement','prev','link'))
  }
  const onset = readings.B.onset
  if (lesson === 'copy' && step === firstHit(data)) {
    return heading('One correct answer', 'This is the first post-fork step where B gets this prompt right. Check the other prompts before deciding whether it learned the rule.',
      button('tests','See all tests','target','secondary'))
  }
  if (lesson === 'copy' && onset?.step === step) {
    return heading('Sustained copying', `B gets at least 24 of 32 new loops right at three sampled steps, confirmed at ${onset.confirmed}. The exact change between samples is unresolved.`,
      button('jump','Previous sample','prev','secondary','data-step="' + (onset.previous ?? 0) + '"'))
  }
  return ''
}

export function playbackBar(data, pos, playing, busy, field) {
  const { config, timeline, readings } = data
  return reel({ config, step: timeline.base + pos, end: timeline.base + timeline.end, playing,
    readings, score: timeline.verdict, busy, field, firstHit:firstHit(data) })
}

export function stageBody(data, pos, lens, items, prompt, edit, busy) {
  const { config, timeline, vocab, readings, frame, guess, elapsed, lesson: key } = data
  const step = timeline.base + pos
  const a = frame?.a ?? items?.A.before
  const b = frame?.b ?? items?.B.before
  if (!a) return '<div class="deck placeholder"><p role="status">Reading this checkpoint…</p></div>'
  const after = items?.[lens.side].after
  const args = { key, config, readings, lens, step, a, b, vocab, guess, elapsed, busy, edited: !!edit, score: timeline.verdict,
    end: config.warmup + config.updates }
  return `<div class="deck">${signal({ ...args, spec: config.spec, prompt, before: lens.side === 'A' || !b ? a : b,
    after, shared: pos <= 0, edit, enabled: !busy, film: busy })}
    ${scorePanel(args)}</div>${busy ? '' : checkpointStory(data,step,prompt,edit,items)}`
}
