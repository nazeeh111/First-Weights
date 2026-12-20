import { omissionPanel } from './omission.js'
import { asset } from './source.js'
import { button, icon, fmt, pct, signed, esc, seconds, select } from './ui.js'

const link = (path, label) => `<a class="link" href="https://github.com/nazeeh111/First-Weights/blob/main/${path}" target="_blank" rel="noopener">${label}${icon('external')}</a>`
const interval = r => fmt(r.low, 3) + ' to ' + fmt(r.high, 3)
let loaded
export async function findings() {
  if (!loaded) {
    const fetchStudy = async name => {
      const r = await asset('./runs/' + name + '.json', { signal: AbortSignal.timeout(20000) })
      if (!r.ok) throw Error('Could not load the public results. Check the static site or read the source data.')
      return r.json()
    }
    const [copy,control,search,omission,transfer]=await Promise.all(
      ['mechanism','controls','novel','omission','transfer'].map(fetchStudy))
    loaded = {copy,control,search,omission,transfer}
  }
  return loaded
}

function coefficientPlot(points, selected) {
  const bound = Math.max(...points.map(p => Math.abs(p.value))) * 1.08
  return `<div class="seed-plot">
    ${points.map(({ seed, value }) =>
      button('resultSeed', `<span>Seed ${seed}</span>
        <span class="seed-bar"><i class="${value < 0 ? 'B' : 'A'}" style="${value < 0 ? 'right' : 'left'}:50%;width:${Math.abs(value)*50/bound}%"></i></span>
        <code>${signed(value)}</code>`, null, '', 'data-seed="' + seed + '" aria-pressed="' + (selected === seed) + '"')).join('')}
    <div class="bar-labels"><span>Other head</span><span>Selected head</span></div>
  </div>`
}

const rateNames = { history: 'History', fresh: 'Fresh search', previous: 'Prior best', fixed: 'Fixed 0.01', random: 'Random' }
function generalization(report, comparator, full) {
  const result = report[full ? 'full' : 'paired'][comparator]
  const methods = Object.entries(report.byPolicy)
  const x = value => 50 + 47 * value / Math.max(.01,...Object.values(result.raw).flat().map(Math.abs))
  return `<section class="study-block">
    <h2>Did search history transfer?</h2>
    <p>Six new setups, twelve paired seeds each. No complete 12-character context occurs across splits within a setup. Shorter fragments may repeat. Each method uses four trials and an independent refit.</p>
    <div class="lower"><div>
      <div class="scope-bar spread">${select('scoring', 'Test targets', [['all','All 288'],['full','24 full-context']], full ? 'full' : 'all', 'id="scoring"')}</div>
      <div class="grid-scroll"><table><thead><tr><th>Policy</th><th>Gain</th><th>Accuracy</th><th>Failures</th></tr></thead>
        <tbody>${methods.map(([k,r]) => `<tr class="${k === comparator ? 'selected' : ''}"><td>${rateNames[k]}</td><td>${fmt(full ? r.fullGain : r.gain, 4)}</td>
          <td>${pct(full ? r.fullAccuracy : r.accuracy)}</td><td>${r.failed}</td></tr>`).join('')}</tbody></table></div>
      <p>Gain is the reduction in held-out loss in nats per character. Higher is better. Failures count discovery trials without a validation gain, out of 288 per method.</p>
    </div><div>
      <div class="scope-bar spread">${select('comparator', 'History minus', Object.entries(rateNames).slice(1), comparator, 'id="comparator"')}</div>
      <div class="paired-dots">${report.setups.map(id => `<div class="difference"><span>${esc(id)}</span><span class="dots">${result.raw[id].map((v,i) =>
        `<i title="Seed ${report.seeds[i]} · ${signed(v,4)}" style="top:${1+i*3}px;left:${x(v)}%"></i>`).join('')}</span><span class="num">${signed(result.byTask[id], 4)}</span></div>`).join('')}</div>
      <p><b>${signed(result.mean,4)}</b> nats per character, paired interval ${interval(result)}. Each dot represents a seed. The center line means no difference. History won ${result.wins}, tied ${result.ties} and lost ${result.losses}.</p>
    </div></div>
    <p>The historical best rate, 0.024, had the highest mean gain. The primary history versus fresh interval includes zero. These tasks do not show that the controller improves on fresh search.</p>
    <details><summary>Cost of each policy across 72 cases</summary>
      <div class="grid-scroll"><table><thead><tr><th>Policy</th><th>Discovery</th><th>Refit + test</th><th>Replay</th><th>With source</th></tr></thead>
      <tbody>${methods.map(([k,{ms}]) => `<tr><td>${rateNames[k]}</td><td>${seconds(ms.discovery)}</td>
      <td>${seconds(ms.refit+ms.test)}</td><td>${seconds(ms.replay)}</td><td>${seconds(ms.allIn)}</td></tr>`).join('')}</tbody></table></div>
      <p>Training 96 source cases cost ${seconds(report.source.totalMs)}. History and prior best each include it once in the final column. Timings include other work on the test machine. Fixed-rate controls can skip discovery outside an equal-budget comparison.</p>
    </details>
    <div class="actions">${link('research/novel/protocol.md','Protocol') + link('results/novel/cases.csv','360 cases') + link('results/novel/trials.json','Raw trials')}</div>
  </section>`
}

function mechanism({ copy, control }, { group, seed }) {
  const follow = group === 'control'
  const study = follow ? control : copy
  const estimates = follow ? control.curves.at(-1) : copy.summary.B.difference
  const points = follow ? control.final.map(row => ({ seed:row.seed, value:row.effect })) :
    copy.bySeed.map(r => ({ seed:r.seed, value:r.B.stats.difference }))
  const chosen = study.seeds.includes(seed) ? seed : follow ? 79 : 29
  const row = follow ? control.final.find(r => r.seed === chosen) : copy.bySeed.find(r => r.seed === chosen)
  const head = follow ? row.head : row.B.selected
  const pick = key => button('resultGroup', key === 'control' ? 'Matched swaps' : 'Two heads', null, 'tab',
    'data-group="' + key + '" aria-pressed="' + (group === key) + '"')
  const s = follow ? row : row.B.stats
  const contrast = follow ? s.effect : s.difference
  return `<section class="study-block">
    <h2>Does one head carry the next letter?</h2>
    <p>We selected a final-layer head by where it looked on 48 calibration prompts. Then we replaced one head’s output at the final character and measured how it shifted the original answer’s logit lead over a competing letter.</p>
    <div class="tabs">${pick('heads') + pick('control')}</div>
    <div class="lower">
      <section><h3>${follow ? 'Control for nearby letter swaps' : 'Compare against the other head'}</h3>
      <p>${follow ? 'Two donors each move the competing letter one position. Only one changes the correct answer. We compare those swaps, then subtract the same comparison on the other head.' :
        'Measure how far the prediction moves toward the donor’s answer. Subtract the movement caused by patching the other head. Each seed contributes 96 held-out pairs.'}</p>
      <p><b>${signed(follow ? estimates.effect : estimates.mean, 3)} logits</b> at step 640. The 95% descriptive paired interval is ${interval(estimates)}. The selected head had the larger effect in ${estimates.positive} of 8 seeds.</p>
      ${coefficientPlot(points,chosen)}
      </section>
      <section class="seed-card"><span class="caption">Seed ${chosen} · Branch B · L2H${head}</span>
        <h3>${contrast < 0 ? 'The other head moved the margin more' : contrast < .05 ? 'Almost no difference' : 'The selected head moved the margin more'}</h3>
        <p>Copy accuracy ${pct(s.accuracy)}. The margin contrast was ${signed(contrast,3)} logits.</p>
        <table><thead><tr><th>Test</th><th>Selected</th><th>Other</th></tr></thead><tbody>
        <tr><td>Successor attention</td><td>${pct(follow ? s.attention : s.selectedAttention)}</td><td>${pct(s.otherAttention)}</td></tr>
        <tr><td>Donor answer after patch</td><td>${pct(follow ? s.changedAnswer : s.selectedDonor)}</td><td>${pct(follow ? s.otherChangedAnswer : s.otherDonor)}</td></tr>
        <tr><td>${follow ? 'Post-control accuracy' : 'Accuracy after mute'}</td>
          <td>${pct(follow ? s.keepsAnswer : s.selectedMute)}</td><td>${pct(follow ? s.otherKeepsAnswer : s.otherMute)}</td></tr>
        </tbody></table>
        ${follow ? `<p>Of ${s.initial} previously correct answers, the selected head’s control patch kept ${s.selectedRetained} and lost ${s.selectedLost}. The other kept ${s.otherRetained} and lost ${s.otherLost}. They also corrected ${s.selectedCorrected} and ${s.otherCorrected} errors respectively.</p>` : ''}
        <p>${follow ? 'Use the same seed in the lab to explore the training history. The 96 study triples are separate from the teaching example.' :
          (row.onsetB ? 'The first stable sample on the 32 teaching prompts was step ' + row.onsetB.step + '.' :
           'This model never sustained 75% on the 32 teaching prompts for three consecutive samples.')}</p>
        ${button('runSeed','Train seed ' + chosen,'play','primary','data-seed="' + chosen + '" data-head="' + (head - 1) + '"')}
      </section>
    </div>
    ${follow ? `<p>Across all eight seeds, both control patches preserved ${control.retention.selected.retained} of ${control.retention.selected.initial} initially correct answers. They also corrected ${control.retention.selected.corrected} versus ${control.retention.other.corrected} errors. Post-control accuracy counts both kinds of success.</p>
    <details open><summary>How specificity changed during training</summary>
      <div class="grid-scroll"><table><thead><tr><th>Step</th><th>Accuracy</th><th>Contrast</th><th>Interval</th></tr></thead><tbody>
      ${control.curves.map(r => `<tr><td>${r.step}</td><td>${pct(r.accuracy)}</td><td>${signed(r.effect,3)}</td><td>${interval(r)}</td></tr>`).join('')}</tbody></table></div>
      <p>The head was chosen at step 640 and followed backward. Earlier points are retrospective. Nearby edits also differ in which positions move.</p>
      </details>` : ''}
    <p>Each study used a separate eight-seed group. Every seed and every test prompt counts. The displayed intervals resample seeds, with the corpus fixed. These interventions establish local effects in this task. They do not establish a unique copying circuit.</p>
    <div class="actions">${link(follow ? 'research/control-plan.md' : 'research/mechanism-plan.md','Protocol') +
      link('results/' + (follow ? 'controls' : 'mechanism') + '.csv','Per-seed data') +
      link('results/' + (follow ? 'controls' : 'mechanism') + '.json','Raw predictions')}</div>
  </section>`
}

export function findingsView(info, options) {
  const { flags, conflict } = info.copy.summary
  return `<div class="spread intro"><div><h1>Lab findings</h1><p>Controlled changes, held-out prompts and the cases that went the other way.</p></div>
      ${button('study','Local search','study','secondary')}</div>
    ${options.answersFirst?omissionPanel(info,options.answers):''}
    ${mechanism(info, options)}
    ${options.answersFirst?'':omissionPanel(info,options.answers)}
    <section class="study-block"><h2>What survived a new lesson?</h2>
      <p>Across eight seeds both branches knew the first code at the fork. Mixed practice retained ${pct(flags.oldA.mean)} of the old answers and learned ${pct(flags.newA.mean)} of the new ones.
      New-only practice retained ${pct(flags.oldB.mean)} and learned ${pct(flags.newB.mean)} of the new answers.</p>
      <p>When the very same cue received conflicting labels, the branch trained on new evidence picked the new answer ${pct(conflict.newB.mean)} of the time. This is direct conflict. It cannot isolate forgetting from relearning.</p>
      <div class="actions">${button('lesson', 'Try forgetting', 'arrow', 'secondary', 'data-key="flags"') + button('lesson','Try contradiction','arrow','secondary','data-key="conflict"')}</div>
    </section>
    ${generalization(info.search, options.comparator, options.full)}`
}
