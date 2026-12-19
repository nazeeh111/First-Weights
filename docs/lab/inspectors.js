
import { esc, pct, fmt, signed, token, icon, button, select, number, field, fullPrompt, chip } from './ui.js'
import { headButtons, sideButtons, describeEdit, tracks } from './stage.js'
import { groupNames } from '../engine/microscope.js'

const val = (x, places = 5) => x == null ? '—' :
  x && Math.abs(x) < 10 ** (1 - places) ? x.toExponential(3) : fmt(x, places)
const line = (text, value) => '<div class="line spread"><span>' + text + '</span><code>' + value + '</code></div>'
const opts = n => Array.from({ length: n }, (_, i) => [i, i + 1])
const total = rows => rows.reduce((a, b) => a + b, 0)
const points = v => signed(v * 100, 3) + ' pp'
const tokenAt = (data, id) => '<bdi>' + token(data.vocab[id]) + '</bdi>'

export function editStatus(data, items, edit) {
  if (!edit) return ''
  return `<div class="edit-status"><div class="spread">
    <span>${edit.side ? chip(edit.side) : 'Both branches'} ${describeEdit(edit)}</span>
    ${button('undo', 'Undo', 'undo', 'secondary')}</div>
    <div class="effect-results">${tracks.filter(s => items[s].after).map(s => {
      const { before, after } = items[s]
      const t = before.top
      return `<span>${chip(s)} ${tokenAt(data, t)} ${pct(before.probs[t])} ${icon('arrow')} ${tokenAt(data, after.top)} ${pct(after.probs[after.top])}
        · ΔP(${tokenAt(data, t)}) ${points(after.probs[t] - before.probs[t])}</span>`
    }).join('') || 'There was no update here to reverse.'}</div>
    ${edit.kind === 'activation' ? `<details><summary>Values that changed</summary>${items[edit.side].after.original
      .map((v, j) => line('Channel ' + ((edit.channel ?? 0) + j + 1), val(v) + ' → ' + val(items[edit.side].after.replacement[j]))).join('')}</details>` : ''}
    <p class="small">The edit applies to this prediction. Training and the stored checkpoints stay intact.</p>
  </div>`
}

export function patchForm(data, items, lens, prompt) {
  const { side, layer, head } = lens
  const { spec } = data.config
  const ids = items[side].before.ids
  const suggestion = prompt === 'BEACHBE' ? 'BECAHBE' : [...prompt].slice(-ids.length).map((ch, i, arr) =>
    arr.length < 2 ? ch : i < 2 ? arr[1 - i] : ch).join('')
  return `<form id="patch-form">
    <p>Replace one activation in branch ${side}. Everything downstream is recomputed from that point.</p>
    <div class="fields">
      ${select('stage', 'Activation', [['head', 'Head output'], ['mlp', 'After tanh'], ['residual', 'Block output']], 'head', 'id="patch-site"')}
      ${select('patchLayer', 'Layer', opts(spec.layers), layer)}
      ${select('patchHead', 'Head', opts(spec.heads), head, 'id="patch-head"')}
      ${select('patchPosition', 'Position', ids.map((id, j) => [j, (j + 1) + ' · ' + (data.vocab[id] || 'UNK')]), ids.length - 1)}
    </div>
    ${select('patchChannel', 'Channel', channels(spec, 'head'), '', 'id="patch-channel"')}
    ${select('patchMode', 'Change', [['donor', 'Take from another prompt'], ['value', 'Set a number']], 'donor', 'id="patch-mode"')}
    <div id="patch-source">${field('donor', 'Donor prompt', suggestion, 'maxlength="512" required spellcheck="false" autocomplete="off"')}
    <p class="small">Use ${ids.length} characters. The model runs that prompt with the same weights, then transfers the selected values at the same position. An identical prompt is a control.</p></div>
    <div id="patch-input" hidden>${number('patchValue', 'Replacement value', 0, -100, 100, 'any')}</div>
    <button class="primary">Apply to ${side}</button>
  </form>`
}

export function channels(spec, stage) {
  const n = stage === 'head' ? spec.width / spec.heads : stage === 'mlp' ? spec.width * 2 : spec.width
  return [['', 'All ' + n + ' channels'], ...opts(n)]
}

function attnGrid(data, t, focus) {
  const n = t.rows.length
  const label = id => tokenAt(data, id)
  return `<div class="attn-grid" style="--n:${n}"><span></span>
    ${t.rows.map(({ id }, j) => button('point', label(id), null, '', 'data-at="' + j +
      '" aria-label="Key position ' + (j + 1) + '" aria-pressed="' + (focus === j) + '"')).join('')}
    ${t.rows.map(({ id, weights }, r) => label(id) + Array.from({ length: n }, (_, c) => {
      const p = weights[c]
      if (p == null) return '<i></i>'
      const title = 'Query ' + (r + 1) + ' to key ' + (c + 1) + ' · ' + pct(p)
      return `<button class="cell" style="--p:${Math.sqrt(p)}" title="${title}" aria-label="${title}" data-action="cell" data-row="${r}" data-col="${c}" aria-pressed="${r === n - 1 && c === focus}">${n <= 9 ? Math.round(p * 100) : ''}</button>`
    }).join('')).join('')}</div>`
}

function vectorBars(values, selected) {
  const max = Math.max(1e-12, ...values.map(Math.abs))
  return `<div class="channels">${values.map((v, i) => {
    const name = 'Channel ' + (i + 1) + ' · ' + val(v)
    return button('channel', '<i style="height:' + Math.abs(42 * v / max) + '%"></i><span>' + (i + 1) + '</span>', null,
      v >= 0 ? 'positive' : 'negative', 'data-at="' + i + '" title="' + name + '" aria-label="' + name + '" aria-pressed="' + (selected === i) + '"')
  }).join('')}</div>`
}

export function attentionPanel(data, item, lens) {
  const t = item.trace
  const { spec } = data.config
  const weights = t.rows.at(-1).weights
  const selected = lens.position ?? weights.indexOf(Math.max(...weights))
  const channel = lens.channel
  const row = t.rows[selected]
  const cell = lens.cell
  const scores = t.rows.map(r => r.scaled)
  const max = Math.max(...scores)
  const denominator = total(scores.map(score => Math.exp(score - max)))
  return `<div class="scope-bar spread">${sideButtons(lens.side)}${headButtons(spec, lens)}
    <div class="actions">${button('mute', 'Mute this head', null, 'secondary') + button('patch', 'Patch an activation', 'fork', 'secondary')}</div>
  </div>
  <div class="lower details-panel">
    <section>
    <h3>Where each character looks</h3>
    <p>Each row is a query. Columns are keys. The % in each row sums to 100 before rounding. Future positions are masked.</p>
    <div class="grid-scroll">${attnGrid(data, t, selected)}</div>
    ${cell ? '<p>Query ' + (cell.r + 1) + ' → key ' + (cell.c + 1) + ' · ' + pct(t.rows[cell.r].weights[cell.c]) + '</p>' : ''}
    <h3>What the last character reads</h3>
    <p>Select a column above or a channel below. One head forms a weighted average of the value vectors.</p>
    ${vectorBars(t.mixed, channel)}
    ${line('Output channel ' + (channel + 1), 'Σ weight × value = ' + val(t.mixed[channel]))}
    <details><summary>Every term in this channel</summary>
      ${t.rows.map((r, j) => line((j + 1) + ' · ' + tokenAt(data, r.id), val(weights[j], 4) + ' × ' + val(r.value[channel], 4) +
        ' = ' + val(weights[j] * r.value[channel]))).join('')}
    </details>
    </section>
    <section>
    <h3>From query and key to ${pct(weights[selected])}</h3>
    <p>Last input ${tokenAt(data, t.rows.at(-1).id)} → position ${selected + 1}, ${tokenAt(data, row.id)}. Multiply matching channels and sum.</p>
    <div class="grid-scroll"><table><thead><tr><th>Channel</th><th>Query</th><th>Key</th><th>Product</th></tr></thead><tbody>
      ${t.query.map((q, j) => `<tr class="${j === channel ? 'selected' : ''}"><td>${j + 1}</td><td>${val(q, 4)}</td>
        <td>${val(row.key[j], 4)}</td><td>${val(row.products[j], 4)}</td></tr>`).join('')}
    </tbody></table></div>
    ${line('Dot product', val(row.dot))}
    ${line('Scale by head width', val(row.dot) + ' / √' + t.size + ' = ' + val(row.scaled))}
    ${line('Softmax numerator', 'exp(' + val(row.scaled, 3) + ' − ' + val(max, 3) + ')')}
    ${line('Normalize across keys', val(Math.exp(row.scaled - max)) + ' / ' + val(denominator) + ' = ' + pct(weights[selected]))}
    <p class="small">The maximum is subtracted before exponentiation for stability. These are the original computations. Test the output by muting the head or patching a value.</p>
    </section>
  </div>`
}

function weightMatrix(t, w) {
  const values = w.deltas || w.matrix
  const max = values.reduce((m, x) => Math.max(m, Math.abs(x)), 1e-10)
  const cells = Array.from(values, (v, j) => {
    const r = Math.floor(j / t.cols), c = j % t.cols
    const hint = r + ', ' + c + ' · ' + val(v)
    return `<rect x="${c}" y="${r}" width=".965" height=".965" class="${v < 0 ? 'B' : 'A'}" data-action="weight"
       data-index="${t.start + j}" fill="var(--series)" fill-opacity="${.06 + Math.sqrt(Math.abs(v) / max) * .94}"><title>${hint}</title></rect>`
  })
  const active = w.index - t.start
  return `<div class="grid-scroll"><svg class="weight-map" style="min-width:${t.cols * 9}px;height:${Math.min(400, Math.max(120, t.rows * 13))}px"
    viewBox="0 0 ${t.cols} ${t.rows}" preserveAspectRatio="none" aria-label="Select a weight with the grid or enter coordinates below">
    ${cells.join('')}<rect x="${active % t.cols}" y="${Math.floor(active / t.cols)}" width=".965" height=".965" fill="none" stroke="white" stroke-width=".13" pointer-events="none"/></svg></div>`
}

export function weightPanel(data, item, lens) {
  const w = item.weight
  const t = data.tensors.find(t => w.index >= t.start && w.index < t.start + t.size)
  const r = Math.floor((w.index - t.start) / t.cols), c = (w.index - t.start) % t.cols
  return `<div class="scope-bar spread">${sideButtons(lens.side)}
    ${select('tensor', 'Tensor', data.tensors.map(t => [t.start, t.name + ' · ' + t.rows + ' × ' + t.cols]), t.start, 'id="tensor"')}
    ${button('largest', 'Largest change', 'target', 'secondary', w.start ? 'disabled' : '')}</div>
    <div class="lower details-panel">
      <section><h3>${w.start ? 'Weight values' : 'Change in each weight'}</h3>
      <p>Select a cell or enter a zero-based row and column. Blue is positive, orange is negative.</p>
      ${weightMatrix(t, w)}
      <form id="coordinate-form" class="fields compact" data-start="${t.start}" data-cols="${t.cols}">
        ${number('weightRow', 'Row', r, 0, t.rows - 1)}
        ${number('weightCol', 'Column', c, 0, t.cols - 1)}
        <button class="secondary">Inspect</button>
      </form>
      <form id="weight-form" class="fields compact">
        ${number('weightValue', 'Temporary value', w.before ?? 0, -100, 100, 'any')}
        <button class="primary">Set weight</button>
        ${button('zero', 'Zero it', null, 'secondary')}
      </form>
      <p class="small">Uses a copy of branch ${lens.side}. The field starts at the previous value when available.</p>
      </section><section>
      <h3>${t.name}[${r}, ${c}]</h3>
      ${w.start ? line('Initial weight', val(w.after)) + '<p>This checkpoint begins a track. Select another step to trace an update.</p>' : `
        <p>Adam tracks a moving average of each gradient and its square. The direction can differ from the latest gradient.</p>
        ${line('Before', val(w.before, 8))}
        ${line('Batch loss before update', val(w.loss))}
        ${line('Raw loss gradient ∂L/∂w', val(w.raw, 7))}
        ${line('Clip when norm exceeds '+w.threshold, val(w.raw, 6) + ' × ' + val(w.clip, 4) + ' = ' + val(w.raw * w.clip, 6))}
        ${line('m ← 0.9 m + 0.1 g', val(w.previousM, 6) + ' → ' + val(w.m, 6))}
        ${line('v ← 0.999 v + 0.001 g²', val(w.previousV, 6) + ' → ' + val(w.v, 6))}
        ${line('Bias-corrected m and v', val(w.m / w.biasM) + ' · ' + val(w.v / w.biasV))}
        ${line('Direction m̂ / (√v̂ + 10⁻⁸)', val(w.direction, 6))}
        ${line('Effective learning rate',val(w.rate,8))}
        ${w.decay ? line('Decay contribution −rate × λ × w',signed(-w.rate*w.decay*w.before,9)) : ''}
        ${line('Moment contribution −rate × direction',signed(-w.rate*w.direction,9))}
        ${line('Actual change', signed(w.change, 9))}
        ${line('After', val(w.after, 8))}
        <p class="small">${w.backend === 'webgpu' ? 'Raw gradient and batch loss use CPU recomputation. Moments and weight change come from the stored GPU step.' : 'Weights and moments are stored in float32. Displayed values are rounded.'}</p>
        ${button('examples', 'Trace the training examples', 'arrow', 'link')}
      `}
      </section>
    </div>`
}

export function updateGroups(data, item, lens) {
  const effect = item.changes
  if (!effect) return `<p>This checkpoint starts a track. Step forward once to isolate the next update.</p>`
  const { masks, contributions, focus, smallest, minimal, rival } = effect
  const c = masks[lens.mask], base = masks[0]
  const target = tokenAt(data, focus)
  const kept = mask => groupNames.filter((_, j) => mask & (1 << j)).join(' + ') || 'No changes'
  const max = Math.max(1e-10, ...contributions.map(c => Math.abs(c.phi)))
  return `<div class="scope-bar spread">${sideButtons(lens.side)}
    ${select('focus', 'Track probability of', data.vocab.map((v, i) => [i, (v === ' ' ? '␣' : v === '\n' ? '↵' : v || 'UNK') + ' · ' + i]), focus, 'id="focus"')}
  </div>
  <div class="lower details-panel">
    <section><h3>Rebuild this update</h3>
    <p>Start one step earlier. Toggle changes to groups of weights. All 16 combinations have been run on this prompt.</p>
    <div class="groups">${groupNames.map((name, i) => button('group', name, (lens.mask & (1 << i)) ? 'check' : 'new', 'secondary',
      'aria-label="Include changes to ' + name + '" aria-pressed="' + !!(lens.mask & (1 << i)) + '" data-index="' + i + '"')).join('')}</div>
    ${line('Top prediction', tokenAt(data, base.top) + ' → ' + tokenAt(data, c.top))}
    ${line('Probability of ' + target, pct(base.probability) + ' → ' + pct(c.probability))}
    ${line('Logit lead over ' + tokenAt(data, rival), signed(c.margin, 4))}
    <p class="small">${smallest === 0 ? 'The previous step already chose ' + tokenAt(data, masks[15].top) + '.' :
      'The smallest combination that picks ' + tokenAt(data, masks[15].top) + ' uses ' + smallest + (smallest === 1 ? ' group.' : ' groups.')}</p>
    <div class="actions">${minimal.map(mask => button('mask', mask ? 'Only ' + kept(mask) : 'Before update',
      'target', 'link', 'data-mask="' + mask + '"')).join('')}
      ${lens.mask !== 15 ? button('allGroups', 'Full update', 'undo', 'link') : ''}</div>
    <details><summary>All combinations</summary>${masks.map(row => line(kept(row.mask), tokenAt(data, row.top) + ' · P(' + target + ') ' + pct(row.probability))).join('')}</details>
    </section>
    <section><h3>How the probability moved</h3>
    <p>Average each group’s contribution to P(${target}) across the 24 possible orders of adding groups. Units are percentage points.</p>
    ${contributions.map((entry, i) => `<div class="phi">
      ${line(groupNames[i], points(entry.phi))}
      <div><i class="${entry.phi < 0 ? 'B' : 'A'}" style="width:${50 * Math.abs(entry.phi) / max}%;${entry.phi < 0 ? 'right' : 'left'}:50%"></i></div>
      <small>Removing it from the full update changes P by ${points(entry.removal)}</small>
    </div>`).join('')}
    ${line('Full change', points(masks[15].probability - base.probability))}
    <p class="small">This Shapley allocation splits interactions by convention. Hybrid weights need never occur during training. The result is specific to one step and one prompt.</p>
    </section>
  </div>`
}

export function examplesPanel(data, item, lens) {
  const w = item.weight
  if (!w.examples) return '<p>There is no batch at a starting checkpoint. Move forward one step.</p>'
  const editable = data.pairs.length && !item.treatment && w.backend === 'cpu'
  return `<div class="scope-bar spread">${sideButtons(lens.side)}<span class="small">Batch loss ${fmt(w.loss)} · step ${w.step}</span></div>
    <p>Each character predicts the next. A single row contributes ${data.config.spec.context} targets to this gradient. Offsets start at zero.</p>
    ${w.omit!=null ? '<p>Training ignored only target '+(1+w.omit%data.config.spec.context)+' of row '+(1+Math.floor(w.omit/data.config.spec.context))+'.</p>' : ''}
    ${button('teach','Trace an answer','target','secondary')}
    <div class="examples">${w.examples.map(({ offset, ids }, i) =>
      `<div class="spread"><span>Row ${i + 1} · offset ${offset}</span>${fullPrompt(ids.map(id => data.vocab[id]).join(''))}
      ${editable ? button('editExample', 'Change this row', 'fork', 'secondary', 'data-index="' + i + '"') : ''}</div>`).join('')}</div>
    ${editable ? '<p>Fork one step earlier. The control repeats this update and the other branch gets a single replacement. The parent stays available.</p>' :
      '<p>To replace one row choose an ordinary CPU update on the original text after creating a pair. Data interventions and GPU steps remain readable.</p>'}`
}

export function exampleForm(data, item, index, side) {
  const w = item.weight
  const sequence = w.examples[index].ids.map(id => data.vocab[id]).join('')
  return `<form id="example-form" data-index="${index}">
    <p>Fork ${side} at step ${w.step - 1}. A repeats the original update. B replaces row ${index + 1} once. Both use rate ${w.rate} and the same future batches.</p>
    <p>Original &nbsp; ${fullPrompt(sequence)}</p>
    <label>Replacement · ${data.config.spec.context + 1} characters<textarea name="sequence" rows="2" required spellcheck="false" autocomplete="off">${esc(sequence)}</textarea></label>
    ${number('updates', 'Steps including the edit', 8, 1, 512)}
    <p class="small">Keep the same length and use only the original alphabet. The new experiment contains the edited text.</p>
    <button class="primary">Fork and train</button>
  </form>`
}

export function testsPanel(data, items, lens) {
  const goals = data.readings
  const render = (key, label) => {
    const rows = items[lens.side].tests[key]
    if (!rows) return ''
    const right = s => items[s].tests[key].filter(r => r.answer === data.vocab[r.top]).length
    const muted = rows[0].muted
    return `<section><div class="spread"><h3>${esc(label)}</h3><span>A ${right('A')} / ${rows.length} · B ${right('B')} / ${rows.length}</span></div>
      ${muted ? '<p>With this head muted, ' + rows.filter(r => r.answer === data.vocab[r.muted.top]).length + ' / ' + rows.length +
        ' correct on ' + lens.side + '.</p>' : ''}
      <div class="grid-scroll"><table><thead><tr><th>Prompt</th><th>Goal</th><th>A</th><th>B</th>${muted ? '<th>Muted</th>' : ''}<th>P(goal) · ${lens.side}</th></tr></thead><tbody>
        ${rows.map(({ prompt, answer, probability, muted }, i) =>
          `<tr><td>${button('challenge', fullPrompt(prompt), null, 'link', 'data-key="' + key + '" data-index="' + i + '"')}</td>
          <td>${token(answer)}</td>${tracks.map(s => {
            const id = items[s].tests[key][i].top
            return `<td class="${data.vocab[id] === answer ? 'pass' : ''}">${tokenAt(data, id)}</td>`
          }).join('')}${muted ? '<td>' + tokenAt(data, muted.top) + '</td>' : ''}<td>${pct(probability)}</td></tr>`
        ).join('')}</tbody></table></div></section>`
  }
  return `<div class="scope-bar spread">${sideButtons(lens.side)}${headButtons(data.config.spec, lens)}
    ${button('mute', 'Mute on all tests', null, 'secondary')}</div>
    <p>Select a prompt to inspect it at this exact step. The history chart samples every ${goals.interval} steps.
      ${goals.edited?.length ? 'Edited branches may have seen these prompts during training.' : goals.id === 'copy' && !data.config.tests ? 'New loops are absent as complete prompts from training. Shorter fragments may recur. Training loops come from the corpus.' : ''}</p>
    <div class="lower details-panel">${render('main', goals.label)}${render('other', goals.other)}</div>`
}
