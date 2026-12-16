import { fmt, signed, pct, seconds, select, num } from './ui.js'

const names = { history: 'History', fresh: 'Fresh search', previous: 'Previous best', fixed: 'Fixed 0.01' }
const labels = { compass: 'Compass', ripples: 'Ripples', harbor: 'Harbor', switches: 'Switches', ribbons: 'Ribbons' }

// One dot per seed. Use a common symmetric scale so the same distance either
// side of zero always represents the same number of nats per character.
export function contrast(report, key = 'fresh') {
  const d = report.differences[key]
  const all = Object.values(d.differences).flat()
  const bound = Math.max(0.01, Math.ceil(Math.max(...all.map(Math.abs)) * 10) / 10)
  const x = value => (value / bound + 1) * 50
  const rows = report.setups.map(id => {
    const points = d.differences[id].map((value, i) => {
      const title = 'Seed ' + report.seeds[i] + ' · ' + signed(value, 4)
      return `<i style="left:${x(value)}%;top:${2 + i * 3}px" title="${title}"></i>`
    }).join('')
    return `<div class="difference"><span>${labels[id]}</span><span class="dots">${points}</span>
      <span class="num">${signed(d.byTask[id])}</span></div>`
  }).join('')
  const interpretation = d.low <= 0 && d.high >= 0
    ? 'The interval includes zero. These seeds do not establish a winner.'
    : 'This comparison only covers these setups.'
  return `<div class="spread"><h3>History minus ${names[key].toLowerCase()}</h3>
     ${select('contrast', 'Compare with', ['fresh','previous','fixed'].map(k => [k, names[k]]), key, 'id="contrast"')}</div>
     <p><strong>${signed(d.mean, 4)}</strong> nats per character · 95% paired interval ${signed(d.low, 4)} to ${signed(d.high, 4)}.</p>
     <p>${interpretation} Intervals resample eight paired seeds across five fixed setups.</p>
     <div class="difference small"><span>Setup</span><span class="spread"><span>−${fmt(bound, 1)}</span><span>0</span><span>+${fmt(bound, 1)}</span></span><span class="num">Mean</span></div>
     ${rows}
     <p>One dot per seed. History did better to the right of zero. It won ${d.wins} times, tied ${d.ties} and lost ${d.losses}.</p>`
}

export function studyEvidence(report) {
  const keys = Object.keys(names)
  return `<p>Five new synthetic setups, eight paired seeds per setup. Test streams were held out. Short patterns can recur. Each policy received four discovery trials and one independent refit. Higher test gain is better.</p>
    <div class="lower research-result"><div>
      <table><thead><tr><th>Policy</th><th>Test loss</th><th>Gain</th><th>Accuracy</th></tr></thead><tbody>
      ${keys.map(k => {
        const r = report.methods[k]
        return `<tr><td>${names[k]}</td><td>${fmt(r.after)}</td><td>${signed(r.gain)}</td><td>${pct(r.accuracy)}</td></tr>`
      }).join('')}</tbody></table>
      <h3>What it cost</h3>
      <p>Each method used ${num(report.methods.history.discoveryTokens)} discovery targets. Building the shared source history took ${seconds(report.source.totalMs)}. The times below exclude this initial cost.</p>
      <table><thead><tr><th>Policy</th><th>Discovery</th><th>Refit + test</th><th>Replay</th></tr></thead><tbody>
      ${keys.map(k => {
        const cost = report.methods[k].costsMs
        return `<tr><td>${names[k]}</td><td>${fmt(cost.discoveryMs / 1000, 1)} s</td>
          <td>${fmt((cost.refitMs + cost.testMs) / 1000, 1)} s</td><td>${fmt(cost.replayMs / 1000, 1)} s</td></tr>`
      }).join('')}</tbody></table>
    </div><div id="comparison-evidence">${contrast(report)}</div></div>
    <a href="https://github.com/nazeeh111/First-Weights/blob/main/research/results.md" target="_blank" rel="noopener">Read the study and limitations ↗</a>`
}
