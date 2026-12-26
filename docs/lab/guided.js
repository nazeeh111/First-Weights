
import { decisionAddress } from './decision-view.js'
import { shortcuts } from './shortcuts.js'
import { render } from './render.js'
import { drawMaps } from './network.js'
import { change, publicMode } from './donor.js'
import { recipe, lessons } from './lessons.js'
import { esc, button, icon, field } from './ui.js'
import { movieFor, filmView, stageTitle, lens } from './stage.js'

// A URL describes only an allowlisted public recording at a bounded step.
// It cannot supply data, prompts, executable expressions or arbitrary edits.
export function route(hash, fallback = { key: 'copy' }) {
  const decision=decisionAddress(hash,recipe)
  if(decision) return decision
  if (hash==='#path') hash='#copy/640/B/1/2/mute/3/path/1/neither'
  const path=/^#copy\/(\d{1,3})\/([AB])\/1\/([12])\/mute\/([1-6])\/path\/([12])\/(neither|row|value|both)$/.exec(hash)
  if (path && Number(path[1])<=640) {
    const [,step,side,head,position,next,which]=path
    return { key:'copy',step:Number(step),side,layer:0,head:Number(head)-1,effect:'mute/'+position,
      path:{head:Number(next)-1,row:which==='row'||which==='both',value:which==='value'||which==='both'} }
  }
  const match = /^#(copy|flags|conflict|sky)(?:\/(\d{1,3})\/([AB])\/([12])\/([12])\/(view|mute(?:\/[1-7])?|swap|control|answer\/\d{1,3}))?$/.exec(hash)
  if (!match) return fallback
  const [, key, n, side, layer, head, effect] = match
  if (!n) return { key }
  const { warmup, updates, spec } = recipe(key)
  if (+n > warmup + updates || +layer > spec.layers || +head > spec.heads || (key !== 'copy' && (['swap','control'].includes(effect) || effect.startsWith('mute/')))) return fallback
  const address={ key, step: Number(n), side, layer: layer - 1, head: head - 1, effect }
  if (effect.startsWith('answer/')) {
    const slot=Number(effect.split('/')[1])-1
    if (+n===0 || +n===warmup || slot<0 || slot>=spec.context*spec.batch) return fallback
    return {...address,effect:'view',slot}
  }
  return address
}

export function permalink(key, step, lens, edit) {
  const raw = publicMode(lens, edit)
  const mode = key!=='copy' && raw.startsWith('mute/') ? 'view' : raw
  return '#' + [key, step, lens.side, lens.layer + 1, lens.head + 1, mode].join('/')
}

export const interventionFor = change

export function publicBase() {
  return location.protocol === 'file:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1' ?
    'https://nazeeh111.github.io/First-Weights/' : location.origin + location.pathname
}

export function shareForm(key, step, lens, edit, fixed) {
  const hash = permalink(key, step, lens, fixed ? edit : null)
  const base=publicBase()
  return `<p>Opens the public recording at step ${step}, branch ${lens.side}, layer ${lens.layer + 1}, head ${lens.head + 1}.</p>
    ${!fixed || (edit && hash.endsWith('/view')) ? '<p>The link uses the original prompt and unedited checkpoint. Custom text and unsaved edits stay here.</p>' :
      edit ? '<p>Includes the public ' + (hash.includes('/mute/') ? 'single-position mute' : edit.kind === 'head' ? 'head mute' : 'signal swap') + '.</p>' : ''}
    ${field('link', 'Public recording link', base + hash, 'id="share-link" readonly')}
    <div class="actions">${button('copyLink', 'Copy link', 'share', 'primary') + button('export', 'Export experiment', 'export', 'secondary')}</div>
    <p class="small">Use an experiment file to share your own training runs and their forks.</p>`
}

export function design(key, active = null) {
  const c = active ?? recipe(key)
  return `<p>${lessons[key].description}</p>
    <p>${key === 'copy' ? 'The model trains on cycles of 3–6 distinct letters repeated twelve times. BEACHBE and BECAHBE are absent as full prompts. The recording’s phrase and seed 42 were chosen after pilot runs.' :
      key === 'flags' ? '0A, 0B, 0C and 0D map to 0, 1, 2 and 3. With cue 1 the targets shift to 2, 3, 0 and 1. The branches differ in how often they see each code.' :
      '0A, 0B, 0C and 0D first map to 0, 1, 2 and 3. On B those same prompts now map to 2, 3, 0 and 1. An incompatible objective can explain a loss of the old answer.'}</p>
    <p>Training excerpt</p><pre>${esc(c.texts.train.slice(0, 168))}…</pre>
    <p>Seed ${c.spec.seed} initializes weights and minibatch order. After ${c.warmup} shared steps, each branch takes ${c.updates} updates with matched offsets. The branch rates are ${c.rateA} and ${c.rateB}. Each update predicts the next character at every position.</p>
    <p>The winner has the lower mean loss on fixed validation windows over all paired steps. Probe accuracy is tracked separately.</p>
    ${active ? '<p>This is the active run. Its settings can differ from the published recording.</p>' :
      '<p>Train live starts both branches from random weights on this device. The recording contains the original checkpoints for immediate inspection.</p>'}
    <a class="link" href="https://github.com/nazeeh111/First-Weights/blob/main/research/mechanism-plan.md" target="_blank" rel="noopener">Read the study design ${icon('external')}</a>`
}

export const arcsHelp = `<p>The last character is the query. Follow its arcs back to the places this head reads. A thicker arc means more attention. Each percentage gives that position’s share, including the last character itself.</p>
  <p>Choose another head to see a different pattern. L2H1 means layer 2, head 1. Select a letter to follow that position through training.</p>
  <p>Attention is an observation. After the replay, mute the head and see whether the predicted letter changes. Swap signal takes one head’s final output from BECAHBE and inserts it into the BEACHBE computation.</p>`

export function filmLayout(key) {
  const title=stageTitle(key,button('design','Experiment design','guide','link'))
  const preview=`<button type="button" data-action="studio" class="v-preview" aria-label="Teach a 1.7B model the colors of a planet">
    <canvas id="v-preview" aria-hidden="true" width="432" height="176"></canvas>
    <span><strong>Teach a 1.7B model</strong><small>Design a world of your own</small></span>${icon('arrow')}</button>`
  return (key==='copy'?'<div class="opening-title">'+title+preview+'</div>':title) + '<div id="movie"></div>' + (key==='copy'?shortcuts():'')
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
    render(box,next)
  } else {
    // Preserve the original input and its pointer capture for a continuous drag.
    const template = document.createElement('template')
    template.innerHTML = next
    for (const selector of ['.deck', '.stream-stats', '.spark', '.timeline-fill', '.reel-head', '.preview-readout', '.pick-history', '.winner-lanes', '.quick-time']) {
      box.querySelector(selector)?.replaceWith(template.content.querySelector(selector))
    }
    drawMaps(box)
    const input = box.querySelector('#film-scrub')
    input.setAttribute('aria-valuetext',template.content.querySelector('#film-scrub').getAttribute('aria-valuetext'))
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
