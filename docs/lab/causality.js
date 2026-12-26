import { button, pct, token, signed } from './ui.js'
import { publicMode } from './donor.js'
import { impacts } from '../runs/impacts.js'
import { stories } from '../runs/frames.js'
import { headButtons, sideButtons } from './stage.js'

const modes = [
  ['view','Original','BEACHBE','No edit'],
  ['mute','Mute','—','Whole head'],
  ['swap','Change answer','BECAHBE','C follows E'],
  ['control','Keep answer','BEAHCBE','A follows E']
]
function letters(s) {
  return [...s].map((ch, j) => s.length === 7 && ch !== 'BEACHBE'[j] ? '<em>' + ch + '</em>' : ch).join('')
}

function impactPlot(lens, mode, step) {
  const active = mode === 'view' ? 'swap' : mode
  const title = modes.find(v => v[0] === active)[1]
  const series = impacts.sequence
  const rows = series.map(r => (r[lens.side] ?? r.A)[lens.layer * 2 + lens.head])
  const x = n => n * 1000 / 640
  const line = (key, cls) => `<polyline class="trace ${cls}" points="${series.map(({ step }, j) =>
    x(step) + ',' + (98 - 94 * rows[j][key])).join(' ')}"/>`
  const diffs = rows.map(r => r.view - r[active])
  const largest = diffs.reduce((a, v, j) => Math.abs(v) > Math.abs(diffs[a]) ? j : a, 0)
  return `<div class="impact-chart">
    <div class="spread"><span class="small">P(A) across training · branch ${lens.side}</span>
      <div class="legend"><span><i class="swatch shared"></i>Original</span><span><i class="swatch ${lens.side}"></i>${title}</span></div></div>
    <div class="spark" data-curve="probability" role="img" aria-label="Probability of A compared with ${title} across ${series.length} checkpoints">
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none">
        <path d="M0 4H1000M0 51H1000M0 98H1000" vector-effect="non-scaling-stroke" class="grid"/>
        ${line('view','shared') + line(active, lens.side)}
      </svg>
      <span class="y-top">100%</span><span class="y-bottom">0%</span>
      <span class="tick-left">0</span><span class="tick-right">640</span>
      <i class="read-line" style="left:${x(step)/10}%"></i>
    </div>
    <div class="spread"><p class="small">${series.length} samples from the recording. Head test uses the saved checkpoints of the current run.</p>${button('impactStep', 'Largest gap · ' + series[largest].step, 'target', 'link', 'data-step="' + series[largest].step + '"')}</div>
  </div>`
}

export function causalPanel(data, items, lens, step, intervention) {
  const points = items[lens.side].donors
  if (!points || data.active !== 0 || data.config.tests) return ''
  const mode = publicMode(lens, intervention)
  const current = mode === 'view' ? 'swap' : mode
  const gap = points.swap.c - points.control.c
  const hasCurve = !mode.startsWith('mute/') && (data.source === 'recorded' || data.match) && impacts.digest === stories.copy.digest
  return `<section class="causality" id="causality">
    <div class="spread"><h2>Does this head carry the answer?</h2>
      <div class="actions">${sideButtons(lens.side)}${headButtons(data.config.spec, lens)}</div>
    </div>
    <p>The model still reads <bdi>BEACHBE</bdi>. Give one head the signal it produced at the final E in another loop.
      Both donors swap adjacent letters, but only one changes what should come next.</p>
    <div class="causal-layout">
      <div class="patch-table">
        <div class="patch-labels"><span>Test</span><span>Source</span><span>Pick</span><span>P(A)</span><span>P(C)</span></div>
        ${modes.map(([id, label, text, hint]) => {
          const { a, c, top } = points[id]
          return button('donor', `<span>${label}</span><bdi>${letters(text)}</bdi><bdi>${token(data.vocab[top])}</bdi>
            <span style="--mass:${a*100}%">${pct(a)}</span><span style="--mass:${c*100}%">${pct(c)}</span>`, null, 'donor-row',
            'data-mode="' + id + '" aria-description="' + hint + '. Top pick ' + token(data.vocab[top]) + ', probability of A ' + pct(a) + ', probability of C ' + pct(c) + '." aria-pressed="' + (mode === id && (!intervention || mode !== 'view')) + '"')
        }).join('')}
        <p class="small">Each row is a separate run from the untouched checkpoint. Choose one to apply it above.</p>
      </div>
      <div>
        ${hasCurve ? impactPlot(lens, mode, step) : ''}
        <p>At step <b>${step}</b>, changing the answer moves P(C) by <b>${signed(gap * 100, 1)} percentage points</b> compared with keeping it.
          ${current === 'mute' ? 'Muting zeros this head at every position. Donor swaps replace its final value vector only.' :
            'This measures the effect of the two swaps on one prompt.'}</p>
        <div class="actions">${button('researchResults', 'Check other seeds', 'study', 'link')}
          ${button('backToSignal', 'See prediction', 'target', 'link')}</div>
      </div>
    </div>
  </section>`
}
