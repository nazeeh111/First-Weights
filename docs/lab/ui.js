export const $ = selector => document.querySelector(selector)
// The native close event is queued. A previous sheet can finish closing
// after a different one has already mounted in the same dialog element.
export function onSheetClose(dialog,root,dispose) {
  const finish=()=>{
    if(dialog.open && root.isConnected)return
    dialog.removeEventListener('close',finish)
    dispose()
  }
  dialog.addEventListener('close',finish)
}

export const esc = v => String(v).replace(/[&<>"']/g, c => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
})[c])
export const fmt = (v, precision = 3) => v == null ? '—' : v.toFixed(precision)
export const signed = (v, precision = 3) => (v > 0 ? '+' : '') + fmt(v, precision)
export const pct = v => fmt(100 * v, 1) + '%'
export const num = v => v.toLocaleString('en-US')
export const token = v => ({ '': 'UNK', ' ': '␣', '\n': '↵', '\t': '⇥', '\r': 'CR' })[v] ?? esc(v)
export const seconds = ms => fmt(ms / 1000, 2) + ' s'
export const kb = bytes => num(Math.ceil(bytes / 1024)) + ' KiB'

const paths = {
  build:'M12 2 21 7v10l-9 5-9-5V7l9-5Zm0 10L3 7m9 5 9-5m-9 5v10M7.5 4.5l9 5v5',
  studio:'M4 12a8 8 0 1 0 16 0 8 8 0 1 0-16 0Zm1 1C2 15-1 18 2 18c4 1 20-7 20-11 0-2-3-1-5.5 0',
  lora:'M4 7l8-4 8 4-8 4-8-4Zm0 5 8 4 8-4M4 17l8 4 8-4',
  table: 'M3 4h18v16H3zM3 9h18M3 14h18M10 9v11',
  keys: 'M2 5h20v14H2zM6 9h.1M10 9h.1M14 9h.1M18 9h.1M6 12h.1M10 12h.1M14 12h.1M18 12h.1M8 15h8',
  info: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v6m0-10v.3',
  share: 'M10 13a5 5 0 0 0 7 0l3-3a5 5 0 1 0-7-7l-2 2M14 11a5 5 0 0 0-7 0l-3 3a5 5 0 1 0 7 7l2-2',
  lab: 'M3 18h18M3 6v12m2-5 5-5 4 4 6-8m-6 8 6 3',
  new: 'M12 4v16M4 12h16',
  study: 'M9 3h6m-5 0v7L4 19a1.5 1.5 0 0 0 1.5 2h13a1.5 1.5 0 0 0 1.5-2l-6-9V3M7 14h10',
  files: 'M3 6a2 2 0 0 1 2-2h5l3 3h6a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2ZM3 10h18',
  guide: 'M12 20Q8 17 3 18V5q5-1 9 2 4-3 9-2v13q-5-1-9 2Zm0-13v13',
  export: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  import: 'M12 15V3M7 8l5-5 5 5M4 15v5h16v-5',
  cpu: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  play: 'M6 4.5a1 1 0 0 1 1.5-.8l12 7.5a1 1 0 0 1 0 1.6l-12 7.5a1 1 0 0 1-1.5-.8Z',
  pause: 'M8 5v14m8-14v14',
  next: 'm9 6 6 6-6 6',
  prev: 'm15 6-6 6 6 6',
  down: 'm6 9 6 6 6-6',
  end: 'M18 5v14M6 5l8 7-8 7Z',
  arrow: 'M4 12h16m-6-6 6 6-6 6',
  undo: 'M4 11a8 8 0 1 1 1 5M4 4v7h7',
  fork: 'M7 20V4m0 11c0-5 10-1 10-8V4m-3 3 3-3 3 3M4 7l3-3 3 3',
  close: 'm6 6 12 12m0-12L6 18',
  lock: 'M7 10V8a5 5 0 0 1 10 0v2M5 10h14v11H5ZM12 14v3',
  clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l4 2',
  save: 'M4 3h12l4 4v14H4ZM8 3v6h7V3M8 21v-8h8v8',
  external: 'M9 6H5v13h13v-5M13 4h7v7m0-7L9 15',
  check: 'm4 12 5 5 11-11',
  trash: 'M4 6h16M7 6l1 15h8l1-15M10 3h4m-4 7v7m4-7v7',
  target: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0',
  controls: 'M3 7h5m4 0h9M3 17h10m4 0h4M8 5h4v4H8zm5 10h4v4h-4z'
}
export const icon = name => '<svg class="icon" viewBox="0 0 24 24" fill="' + (name === 'play' ? 'currentColor' : 'none') +
  '" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="' + paths[name] + '"/></svg>'
export function button(action, label, glyph, cls = '', attributes = '') {
  return `<button type="button" class="${cls}" data-action="${action}" ${attributes}>${glyph ? icon(glyph) : ''}${label}</button>`
}
export const iconButton = (action, label, glyph, extra = '') =>
  button(action, '', glyph, 'icon-only', `aria-label="${label}" title="${label}" ${extra}`)
export function select(name, label, values, chosen, attrs = '') {
  return `<label>${label}<select name="${name}" ${attrs}>${values.map(entry => {
    const [v, text] = Array.isArray(entry) ? entry : [entry, entry]
    return `<option value="${esc(v)}" ${String(chosen) === String(v) ? 'selected' : ''}>${esc(text)}</option>`
  }).join('')}</select></label>`
}
export const field = (name, label, value, attrs = '') =>
  `<label>${label}<input name="${name}" value="${esc(value)}" ${attrs}></label>`
export const number = (name, label, value, min, max, step = 1) =>
  field(name, label, value, `type="number" required min="${min}" max="${max}" step="${step}"`)
export const backend = current => select('backend', 'Training backend', [['cpu', 'CPU'], ['webgpu', 'WebGPU · CPU fallback']], current)
export const chip = side => `<span class="key ${side}">${side}</span>`
export const fullPrompt = prompt => `<bdi class="mono">${esc(prompt).replaceAll(' ', '␣').replaceAll('\n', '↵')}</bdi>`
export const choices = (values, selected) => values.map(([action, label]) =>
  button(action, label, '', 'tab', 'aria-pressed="' + (selected === action) + '"')).join('')
