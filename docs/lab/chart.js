import { fmt, pct, token, esc, chip } from './ui.js'

const xy = (x, y) => x.toFixed(2) + ',' + y.toFixed(2)
const attr = (x, y) => 'x="' + x.toFixed(2) + '" y="' + y.toFixed(2) + '"'

// Use the measured width to keep labels legible while the chart resizes.
export function curve(box, timeline, cursor, hidden, metric) {
  const width = Math.max(200, Math.round(box.getBoundingClientRect().width))
  const height = Math.round(box.getBoundingClientRect().height) || 216
  const { A, B, base, end, verdict } = timeline
  const last = hidden ? base : base + end
  const left = 40, right = width - 16, top = 30, bottom = height - 28
  const read = r => metric === 'confidence' ? r.confidence : r.valid
  const values = [...A.slice(0, last + 1), ...B.slice(base, last + 1)].map(read)
  const max = Math.max(...values), min = Math.min(...values)
  const range = Math.max(max - min, 0.02), power = 10 ** Math.floor(Math.log10(range / 4))
  const unit = [1, 2, 2.5, 5, 10].map(v => v * power).find(v => v >= range / 4) || power * 10
  const low = Math.max(0, Math.floor(min / unit) * unit), high = Math.ceil(max / unit + 0.01) * unit
  const x = i => left + (right - left) * i / Math.max(1, last)
  const y = v => bottom - (v - low) / (high - low) * (bottom - top)
  const line = (x1, y1, x2, y2, cls) =>
    `<line x1="${x1}" x2="${x2}" y1="${y1}" y2="${y2}" class="${cls}"/>`
  const label = (tx, ty, text, anchor = 'middle', cls = '') =>
    `<text ${attr(tx, ty)} text-anchor="${anchor}" class="${cls}">${text}</text>`
  let svg = ''
  for (let v = low; v < high + unit / 2; v += unit) {
    const digits = Math.max(0, Math.min(3, -Math.floor(Math.log10(unit)) + (unit / power === 2.5 ? 1 : 0)))
    svg += line(left, y(v), right, y(v), 'grid') +
      label(left - 10, y(v) + 4, metric === 'confidence' ? Math.round(v * 1000) / 10 + '%' : fmt(v, digits), 'end')
  }
  const spacing = Math.max(1, Math.ceil(last / (width < 500 ? 4 : 8)))
  for (let i = 0; i <= last; i += spacing) svg += label(x(i), bottom + 21, i)
  function trace(rows, from, to, cls) {
    if (to <= from) return ''
    let path = ''
    for (let j = from; j <= to; j++) path += (j === from ? 'M' : 'L') + xy(x(j), y(read(rows[j])))
    return `<path d="${path}" class="trace ${cls}"/>`
  }
  svg += trace(A, 0, Math.min(base, last), 'shared')
  if (!hidden) {
    svg += trace(A, base, last, 'A') + trace(B, base, last, 'B')
  }
  const selected = Math.max(0, Math.min(last, cursor + base))
  if (base <= last) {
    const anchor = x(base) > right - 70 ? 'end' : x(base) < left + 70 ? 'start' : 'middle'
    svg += line(x(base), top - 4, x(base), bottom, 'guide') + label(x(base), 14, 'Fork · ' + base, anchor, 'annotation')
  }
  if (!hidden && verdict?.first && x(verdict.first + base) - x(base) > 170) {
    const at = base + verdict.first
    svg += line(x(at), top - 4, x(at), bottom, 'guide')
    svg += label(x(at), 14, 'First disagreement · ' + at, x(at) > right - 88 ? 'end' : 'middle', 'annotation')
  }
  svg += line(x(selected), top - 4, x(selected), bottom, 'cursor')
  for (const [rows, cls] of selected <= base ? [[A, 'shared']] : [[A, 'A'], [B, 'B']]) {
    svg += `<circle cx="${x(selected)}" cy="${y(read(rows[selected]))}" r="4.5" class="point ${cls}"/>`
  }
  box.innerHTML = `<svg role="img" aria-label="Training steps 0 through ${last}, ${metric === 'confidence' ? 'top token probability' : 'held-out loss in nats'}" width="100%" height="100%" viewBox="0 0 ${width} ${height}">${svg}</svg>`
  const junction = box.closest('.race')?.querySelector('.junction')
  if (junction?.clientWidth && hidden) {
    const rect = junction.getBoundingClientRect()
    const plot = box.getBoundingClientRect()
    const tx = plot.left + x(selected) - rect.left
    const ty = plot.top + y(read(A[selected])) - rect.top
    const paths = ['A','B'].map(s => {
      const pick = box.closest('.race').querySelector('.pick-row.' + s).getBoundingClientRect()
      const dy = pick.top + pick.height / 2 - rect.top
      const w = rect.width
      return '<path d="M' + xy(tx + 5, ty) + 'C' + xy(w * 0.55, ty) + ' ' + xy(w * 0.35, dy) + ' ' +
        xy(w, dy) + '" class="trace ' + s + '"/>'
    })
    junction.innerHTML = '<svg aria-hidden="true" fill="none">' + paths.join('') + '</svg>'
  }
  return event => Math.max(0, Math.min(last, Math.round((event.clientX - box.getBoundingClientRect().left - left) / (right - left) * last))) - base
}

export function distribution(probe, vocab, side, details = false) {
  const p = probe.probs
  const entries = p.map((v, id) => ({ v, id })).sort((a, b) => b.v - a.v)
  const count = details ? entries.length : Math.min(5, entries.length)
  let html = entries.slice(0, count).map(({ v, id }) => `
    <div class="prob ${side}">
      <bdi title="Token ${id}">${token(vocab[id])}</bdi>
      <span class="track"><span style="width:${v * 100}%"></span></span>
      <span class="num">${pct(v)}</span>${details ? '<span class="num">' + fmt(probe.logits[id]) + '</span>' : ''}
    </div>`).join('')
  if (count < entries.length) {
    const other = entries.slice(count).reduce((sum, row) => sum + row.v, 0)
    html += `<div class="prob other"><span>Other</span><span></span><span class="num">${pct(other)}</span></div>`
  }
  return html
}

export function heatmap(item, data, side) {
  const { vocab, config } = data
  const cols = config.spec.width, rows = Math.min(vocab.length, 32)
  const values = item.embeddings.slice(0, cols * rows)
  const range = Math.max(0.0001, ...values.map(Math.abs))
  const cells = values.map((v, i) => {
    const color = v >= 0 ? '109,181,250' : '255,137,106'
    const name = token(vocab[Math.floor(i / cols)]) + ' · ' + (i % cols + 1) + ' · ' + fmt(v, 5)
    return `<rect x="${Math.floor(i / cols)}" y="${i % cols}" width=".91" height=".88" fill="rgba(${color},${(0.08 + 0.91 * Math.abs(v) / range).toFixed(3)})"><title>${name}</title></rect>`
  }).join('')
  return `<div class="matrix"><svg role="img" aria-label="Embedding matrix for ${esc(side)}" viewBox="0 0 ${rows} ${cols}" preserveAspectRatio="none">${cells}</svg></div>
    <div class="small spread"><span>${rows} of ${vocab.length} tokens × ${cols} features</span>
    <span class="legend"><i class="swatch B"></i>−${fmt(range, 2)} <i class="swatch A"></i>+${fmt(range, 2)}</span></div>`
}
