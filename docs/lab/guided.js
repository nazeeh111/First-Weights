
import { stories } from '../runs/frames.js'
import { recipe, lessons } from './lessons.js'
import { esc, button, icon, field, fullPrompt } from './ui.js'
import { movieFor, filmView, stageTitle, lens, isFeature } from './stage.js'

// A URL describes only an allowlisted public recording at a bounded step.
// It cannot supply data, prompts, executable expressions or arbitrary edits.
export function route(hash) {
  const match = /^#(copy|flags|conflict|sky)(?:\/(\d{1,3})\/([AB])\/([12])\/([12])\/(view|mute|swap))?$/.exec(hash)
  if (!match) return { key: 'copy' }
  const [, key, n, side, layer, head, effect] = match
  if (!n) return { key }
  const { warmup, updates, spec } = recipe(key)
  if (+n > warmup + updates || +layer > spec.layers || +head > spec.heads || (effect === 'swap' && key !== 'copy')) return { key }
  return { key, step: Number(n), side, layer: layer - 1, head: head - 1, effect }
}

export function permalink(key, step, lens, edit) {
  const mode = edit?.kind === 'head' && edit.side === lens.side && edit.head === lens.head && edit.layer === lens.layer ? 'mute' :
    key === 'copy' && edit?.kind === 'activation' && edit.stage === 'head' && edit.donor === 'BECAHBE' && edit.position == null &&
    edit.side === lens.side && edit.head === lens.head && edit.layer === lens.layer && edit.channel == null ? 'swap' : 'view'
  return '#' + [key, step, lens.side, lens.layer + 1, lens.head + 1, mode].join('/')
}

export function interventionFor(lens, mode) {
  const { side, layer, head } = lens
  if (mode === 'mute') return { kind: 'head', side, layer, head }
  if (mode === 'swap') return { kind: 'activation', stage: 'head', side, layer, head, donor: 'BECAHBE' }
  return null
}

export function shareForm(key, step, lens, edit, fixed) {
  const hash = permalink(key, step, lens, fixed ? edit : null)
  const base = location.protocol === 'file:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1' ?
    'https://nazeeh111.github.io/First-Weights/' : location.origin + location.pathname
  return `<p>Opens the public recording at step ${step}, branch ${lens.side}, layer ${lens.layer + 1}, head ${lens.head + 1}.</p>
    ${!fixed || (edit && hash.endsWith('/view')) ? '<p>The link uses the original prompt and unedited checkpoint. Custom text and unsaved edits stay here.</p>' :
      edit ? '<p>Includes the public ' + (edit.kind === 'head' ? 'head mute' : 'signal swap') + '.</p>' : ''}
    ${field('link', 'Public recording link', base + hash, 'id="share-link" readonly')}
    <div class="actions">${button('copyLink', 'Copy link', 'share', 'primary') + button('export', 'Export experiment', 'export', 'secondary')}</div>
    <p class="small">Use an experiment file to share your own training runs and their forks.</p>`
}

export function design(key) {
  const c = recipe(key)
  return `<p>${lessons[key].description}</p>
    <p>${key === 'copy' ? 'The model trains on cycles of 3–6 distinct letters repeated twelve times. BEACHBE and BECAHBE are absent as full prompts. We chose the phrase and seed for clarity after pilot runs.' :
      key === 'flags' ? '0A, 0B, 0C and 0D map to 0, 1, 2 and 3. With cue 1 the targets shift to 2, 3, 0 and 1. The branches differ in how often they see each code.' :
      '0A, 0B, 0C and 0D first map to 0, 1, 2 and 3. On B those same prompts now map to 2, 3, 0 and 1. An incompatible objective can explain a loss of the old answer.'}</p>
    <p>Training excerpt</p><pre>${esc(c.texts.train.slice(0, 168))}…</pre>
    <p>A common seed initializes weights and minibatch order. After ${c.warmup} shared steps, each branch takes ${c.updates} updates with matched offsets. Each update predicts the next character at every position.</p>
    <p>The winner has the lower mean loss on fixed validation windows over all paired steps. Probe accuracy is tracked separately.</p>
    <p>Reproduce live starts both branches from random weights on this device. The recording contains the original checkpoints for immediate inspection.</p>
    <a class="link" href="https://github.com/nazeeh111/First-Weights/blob/main/research/mechanism-plan.md" target="_blank" rel="noopener">Read the study design ${icon('external')}</a>`
}

export const arcsHelp = `<p>The last character is the query. Follow its arcs back to the places this head reads. A thicker arc means more attention. Each percentage gives that position’s share, including the last character itself.</p>
  <p>Choose another head to see a different pattern. L2H1 means layer 2, head 1. Select a letter to follow that position through training.</p>
  <p>Attention is an observation. After the replay, mute the head and see whether the predicted letter changes. Swap signal takes one head’s final output from BECAHBE and inserts it into the BEACHBE computation.</p>`

export function filmLayout(key) {
  return stageTitle(key, button('design', 'Experiment design', 'guide', 'link')) + '<div id="movie"></div>'
}

export function freshMovie(key) {
  const m = movieFor(key)
  return { movie: m, lens: lens(m.config.spec) }
}

export function stepMovie(m, lens, field, scrub = false) {
  const box = document.querySelector('#movie')
  if (!box) return
  const next = filmView(m, lens, field)
  if (!scrub) {
    box.innerHTML = next
  } else {
    // Preserve the original input and its pointer capture for a continuous drag.
    const template = document.createElement('template')
    template.innerHTML = next
    for (const selector of ['.signal', '.score-panel', '.spark', '.reel-head']) {
      box.querySelector(selector)?.replaceWith(template.content.querySelector(selector))
    }
    const input = box.querySelector('#film-scrub')
    input.style.setProperty('--amount', (100 * input.value / input.max) + '%')
  }
}

export function stepFrame(movie, n) {
  movie.index = Math.max(0, movie.frames.findLastIndex(f => f.step <= n))
}

export function nudge(movie, done) {
  const limit = movie.hidden ? movie.config.warmup : movie.frames.at(-1).step
  if (movie.frames[movie.index].step >= limit) {
    movie.running = false
    if (!movie.hidden) done()
    return false
  }
  movie.index++
  return true
}
