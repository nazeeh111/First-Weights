
import { available } from './decision-view.js'
import { headChart } from './head-chart.js'
import { probabilityCurve, recentPicks, metrics, winners, stepLabel, warmupChart } from './history.js'
import { trainingView } from './teaching.js'
import { testStrip } from './learning-map.js'
import { controls, quickTime } from './transport.js'
import { atlas, network, distributionStrip } from './network.js'
import { stories } from '../runs/frames.js'
import { lessons, expectedFor, recipe } from './lessons.js'
import { button, icon, iconButton, fmt, pct, esc, chip, token, seconds, num, select, fullPrompt, signed } from './ui.js'

export const tracks = ['A', 'B']
export const guided = data => !!data && !!data.readings && ['copy', 'flags', 'conflict'].includes(data.lesson) &&
  !data.config.tests && data.active === 0

const copy = {
  title: 'Watch a transformer learn',
  lead: 'A transformer practices repeating patterns. Watch it learn what comes after BEACHBE.',
  wager: 'Which branch learns faster?',
  why: 'At step 128 the model splits in two. Both copies practice the same text.',
  judge: 'Lower test loss wins.',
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
  return { key, frames, trail:stories[key].trail, config: { ...config, spec }, index: 0,
    readings, vocab, params, score, hidden: true, guess: null, running: false, waiting: false }
}

export function stageTitle(key, actions, disabled = false, prompt=recipe(key).prompt) {
  const lesson = scenarios[key]
  const loop=key==='copy' && expectedFor(key,prompt)
  const lead=loop?('Repeat <b>'+esc(prompt.slice(0,loop.size))+'</b>. After <b>'+esc(prompt)+'</b>, look for <strong>'+esc(loop.answer)+'</strong>.'):
    key==='copy'?'Watch the model’s predictions as it trains on repeating patterns.':lesson.lead
  return `<div class="stage-title">
    <div class="spread">${catalogue(key, disabled)}<div class="actions">${actions}</div></div>
    <div class="stage-intro"><h1>${lesson.title}</h1><p>${lead}</p></div></div>`
}

export function headButtons(spec, lens) {
  return `<div class="head-buttons" ${spec.heads*spec.layers>2?'role="toolbar" data-roving':'role="group"'} aria-label="Attention head">${Array.from({ length: spec.layers }, (_, layer) =>
    Array.from({ length: spec.heads }, (_, head) => button('head', 'L' + (layer + 1) + 'H' + (head + 1), null, '',
      'data-layer="' + layer + '" data-head="' + head + '" aria-label="L'+(layer+1)+'H'+(head+1)+', layer ' + (layer + 1) + ', head ' + (head + 1) +
      '" aria-pressed="' + (lens.layer === layer && lens.head === head) + '"' +
      (spec.heads*spec.layers>2 ? ' tabindex="'+(lens.layer===layer && lens.head===head?0:-1)+'"':'') )).join('')).join('')}</div>`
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
    <div class="letters" ${n>=3?'role="toolbar" data-roving aria-label="Pin an attention input"':''}>${ids.map((id, j) => {
      const p = weights[j]
      const title = 'Position ' + (j + 1) + ' · ' + token(vocab[id]) + ' · ' + pct(p)
      const glyph = token(vocab[id])
      return `<button type="button" data-action="point" data-at="${j}" title="${title}" aria-label="${title}"
       aria-pressed="${j === selected}" ${n>=3?'tabindex="'+(j===selected?0:-1)+'"':''} style="--mass:${Math.sqrt(p)}" class="letter ${j === strongest ? 'strongest' : ''} ${j === n - 1 ? 'query' : ''}" ${enabled ? '' : 'disabled'}>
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

function topReadout(probe, vocab, old, target, test) {
  const t = target && vocab.indexOf(target.answer)
  const winner = probe.top
  const delta = old && old.probs[winner]
  const show = t > 0 && (old || t !== winner)
  return `<div class="prediction-line">
    <div class="read-label">${old ? 'After edit' : test ? 'Test · '+fullPrompt(test) : 'Next token'}</div>
    <div class="read-answer">
      ${old && old.top!==winner ? '<span class="was">' + token(vocab[old.top]) + '</span>' + icon('arrow') : ''}
      <bdi>${token(vocab[winner])}</bdi><strong>${pct(probe.probs[winner])}</strong>
    </div>
    ${t>0 ? `<span class="p-target ${t===winner ? 'correct' : ''}">
      <span>${target.alternative?'Old label':'Target'} <b>${token(target.answer)}</b></span>
      ${show ? `<code>${old ? pct(old.probs[t])+' → ' : ''}${pct(probe.probs[t])}</code>` : '<span>'+icon('check')+' Correct</span>'}
    </span>` : old ? '<span class="p-target">'+signed((probe.probs[winner]-delta)*100,2)+' pp</span>':''}
  </div>`
}

function lensTabs(lens) {
  return `<div class="lens-tabs" role="toolbar" data-roving aria-label="Model view">${[['network','Network'],['arcs','Attention'],['atlas','Weights'],['training','Update']].map(([v,label]) =>
    button('perspective','<span>'+label+'</span>',null,'',`data-view="${v}" tabindex="${v===(lens.view || 'network')?0:-1}" aria-pressed="${v===(lens.view || 'network')}"`)).join('')}</div>`
}

function changedNetwork(before,after,edit,lens,vocab,ids) {
  if(lens.originalFlow) return 'Showing the original signal. The prediction panel still compares both versions.'
  const at=edit.position??ids.length-1
  const site='L'+(edit.layer+1)+'H'+(edit.head+1)
  const action=edit.kind==='head'?'Muted '+site+' at every position.':
    (edit.donor!=null?'Swapped ':edit.value===0?'Muted ':'Edited ')+site+' at position '+(at+1)+'.'
  const next=edit.layer+1
  const prior=before.attention[next]?.[0]
  if (prior && edit.kind==='activation' && at>=after.flow.from) {
    const {n,from}=after.flow
    const weight=after.flow.layers[next+1].matrices[0][(n-1)*n/2+at-from]
    return action+' L'+(next+1)+'H1 attention to '+token(vocab[ids[at]])+' · '+pct(prior[at])+' → '+pct(weight)+'.'
  }
  if (!prior && at<ids.length-1) return action+' No later attention layer can read that position.'
  return action+' This changes the output of the head. Its own attention weights stay the same.'
}

function signal({ key, spec, vocab, prompt, before, after, lens, step, shared, edit, film, busy, target, panel, dense }) {
  const { layer, head, side, position } = lens
  const ids = before.ids ?? [...prompt].slice(-spec.context).map(c => Math.max(0, vocab.indexOf(c)))
  const weights = Array.isArray(before.attention[0][0]) ? before.attention[layer][head] : before.attention[layer * spec.heads + head]
  const selected = position != null && ids[position] != null ? position : weights.indexOf(Math.max(...weights))
  const pinned = position != null && ids[selected] != null
  const view = before.flow ? (lens.view || 'network') : 'arcs'
  const enabled = !(film || busy)
  const who = step===0 ? 'Random weights' : shared ? 'Shared' : 'Branch ' + side
  const selectedName = 'L' + (layer+1)+'H'+(head+1)
  const strength = pinned || view === 'arcs' ?
    `${selectedName} gives ${pct(weights[selected])} of its final attention to ${fullPrompt(vocab[ids[selected]] || 'UNK')} at position ${selected+1}.` :
    key === 'copy' && target?.source != null && ids.length===[...prompt].length ? `Layer ${layer+1}, head ${head+1} · ${pct(weights[target.source])} of the last ${fullPrompt(vocab[ids.at(-1)] || 'UNK')}’s attention goes to the earlier ${fullPrompt(target.answer)}.` :
      target ? explanation(key,prompt,target) : 'Follow the bright lines to the last token. Select a token to trace it.'
  const single=film && !step && !busy
  const teaching=view==='training'
  const compare = !!after?.flow && view==='network'
  const useEdit = compare && !lens.originalFlow
  const peek = teaching ? trainingView(before.stats,vocab,spec,single) : view === 'network' ? network(useEdit?after:before,ids,vocab,lens,spec,true,useEdit?edit:null) : view === 'atlas' ? atlas(before,spec,vocab,enabled) :
    `<div class="focus-view">
      ${headButtons(spec,lens)}
      <div class="arc-viewport"><div class="arc-inner" style="--slots:${ids.length}">${arcs(weights,ids,vocab,selected,true)}</div></div>
    </div>`
  const hasSwap = key === 'copy' && prompt === 'BEACHBE'
  const back = hasSwap && edit?.donor!=null ? 'swap' : !hasSwap && edit?.kind==='activation' ? 'patch' : 'mute'
  const tools = after ? button('undo', 'Restore', 'undo', 'secondary', 'data-back="'+back+'"') :
    button('mute', 'Mute head', null, 'secondary') +
      (hasSwap ? button('swap', 'Swap signal', 'fork', 'secondary') : button('patch', 'Patch', 'fork', 'secondary'))
  const explain=teaching ? before.stats.signal ? (before.stats.signal.ignored?'The final loss on this row was ignored.':
    'One answer contributes to the gradient. The full batch and optimizer move the weights.') : 'The test prompt stays fixed while the training examples change.' :
    view==='atlas'?'Select a matrix after pausing to inspect individual weights.':compare?changedNetwork(before,after,edit,lens,vocab,ids):strength
  const action=single && !teaching ? button('single','One live step','next','link') :
    before.stats.signal && (!film || teaching) ? button('teach',busy?'Pause & trace':'Trace update','target','link') : ''
  return `<section class="signal ${shared?'shared':side}${busy||lens.playing?' moving':''}" aria-label="Inside the transformer" data-panel="${view}">
    <div class="signal-head">
      ${lensTabs(lens)}
      <span class="caption"><i></i>${after ? useEdit?'After edit':'Before edit' : busy ? 'Step '+step : who}</span>
      ${!busy?button('numbers','Numbers','table','link read-numbers','aria-label="Numbers for this checkpoint"'):''}
      ${button('readModel', icon('info'),null,'icon-only','aria-label="How to read the network" title="How to read the network"')}
    </div>
    ${peek}
    <div class="signal-explain"><span>${explain}</span>${action}</div>
    ${enabled && teaching ? `<div class="model-tools trace-tools">
      <span>Test after ${fullPrompt([...prompt].slice(-spec.context).join(''))}</span>
      ${button('prompt','Edit prompt',null,'link')}
      ${button('perspective','Back to network',null,'secondary','data-view="network"')}</div>` :
      enabled ? `<div class="model-tools"><span class="inside-note">${key==='copy' && prompt==='BEACHBE' ? button('why','Why this letter?', 'target','link') : button('attention','Show math','target','link')}</span>
      ${compare?button('compareFlow',lens.originalFlow?'Show edit':'Show original',null,'link compare-flow'):button('prompt','Edit prompt',null,'link')}
      <span class="tool-head">${selectedName}</span><div class="actions">${tools}</div></div>` : ''}
  </section>
  <div class="read-out ${shared?'shared':side}">
    <section class="outcome" aria-label="Next prediction">
      ${topReadout(after || before,vocab,after ? before : null,target,view==='network'||view==='arcs'?null:[...prompt].slice(-spec.context).join(''))}
      ${distributionStrip(after || before,vocab,target)}
      ${after ? `<div class="edit-line">${describeEdit(edit)} · Prediction only. Checkpoint and scores unchanged.</div>` : ''}
    </section>
    ${panel}
  </div>`
}

function liveStats(before,vocab,step) {
  const s=before.stats
  if (!s) return ''
  return `<div class="stream-stats">
    <div><span>${!step ? 'Initialization' : s.example ? 'Row 1' : 'Shared checkpoint'}</span>
      <bdi>${!step ? 'Random weights' : s.example ? (s.example.length>13?'…':'')+s.example.slice(-13,-1).map(i=>token(vocab[i])).join('')+' → <strong>'+token(vocab[s.example.at(-1)])+'</strong>' : 'No new update'}</bdi></div>
    ${s.signal?`<div class="live-shift"><span>P(${token(vocab[s.signal.target])}) on row 1</span><b>${pct(s.signal.from)} → ${pct(s.signal.to)}</b></div>`:
      `<div><span>Validation loss</span><b>${fmt(s.valid)}</b></div>`}
    <div><span>Gradient norm</span><b>${fmt(s.norm)}</b></div>
    <div><span>Weight change</span><b>${fmt(s.change,4)}</b></div>
  </div>`
}

export function customStage(data, pos, lens, items, prompt, edit, busy) {
  const {config,vocab,timeline,frame} = data
  const step = timeline.base + pos
  const a = frame?.a ?? items?.A.before
  if (!a) return '<div class="deck placeholder" role="status">Reading network…</div>'
  const b = frame?.b ?? items?.B.before ?? a
  const before = lens.side==='A' ? a : b
  const after = items?.[lens.side].after
  const target = config.tests?.find(t=>t.prompt===prompt) ?? expectedFor(data.lesson,prompt)
  const panel = `<section class="manual-read">
    <div class="spread"><span class="caption">${pos<=0?'Before the fork':'Compare predictions'}</span><span>Step ${step}</span></div>
    <div class="manual-picks">${tracks.map((side,i)=>{
      const probe=i?b:a
      return button('side',chip(side)+'<bdi>'+token(vocab[probe.top])+'</bdi><code>'+pct(probe.probs[probe.top])+'</code>',null,'score '+side,
        `data-side="${side}" aria-description="Inspect branch ${side}. Predicts ${token(vocab[probe.top])} at ${pct(probe.probs[probe.top])}" aria-pressed="${side===lens.side}"`)
    }).join('')}</div>
    ${liveStats(before,vocab,step)}
  </section>`
  return quickTime({step,end:timeline.base+timeline.end,finish:timeline.base+(data.pairs[data.active]?.limit??config.updates),
    playing:!!lens.playing,busy})+`<div class="deck manual-deck">${signal({key:data.lesson,spec:config.spec,vocab,prompt,before,after,lens,step,shared:pos<=0,edit,busy,target,panel})}</div>`
}

export function describeEdit(e) {
  const head = 'L' + (e.layer + 1) + 'H' + (e.head + 1)
  if (e.kind === 'head') return 'Muted ' + head + ' at all positions'
  if (e.kind === 'activation') {
    if (e.stage==='head' && e.value===0 && e.position!=null && e.channel==null && e.donor==null)
      return 'Muted '+head+' only at position '+(e.position+1)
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
    <div class="wager-bottom">
      ${button('reveal','Play recording','play','primary','title="Play the recording without a guess"')}
      ${button('inspectSplit','First disagreement','fork','link','aria-label="Jump to first disagreement"')}</div>
    <div><h2>${lesson.wager}</h2><p id="wager-rule">${lesson.why} ${lesson.judge}</p></div>
    <div class="guess-options">${tracks.map((s,i)=>button('guess'+s,chip(s)+
      '<span><b>'+lesson.labels[i]+'</b>'+(key==='copy'?'<code>'+config['rate'+s]+'</code>':'')+'</span>'+
      '<span class="sr-only"> and play recording</span>'+icon('arrow'),null,'guess '+s,'aria-describedby="wager-rule"')).join('')}</div>
  </section>`
}

export function scoreAt(readings, side, step) {
  return readings[side].points.findLast(p => p.step <= step)
}

// Each chapter describes a measured event on the recorded prompt. The
// onset is announced only once three successive tests have confirmed it.
export function copyChapter(m){
  if(!m || m.hidden || m.key!=='copy')return null
  const {frames,index,config,score,trail,readings,vocab}=m
  const {step}=frames[index]
  const fork=config.warmup, split=score.first==null?null:fork+score.first
  const hit=trail.B.findIndex(([id],n)=>n>fork&&id===trail.target)
  const onset=readings.B.onset
  const answer=s=>token(vocab[trail[s][step][0]])
  const goal=token(vocab[trail.target])
  const chapter=(heading,message,hold=0)=>({heading,message,hold})
  if(!step)return chapter('A random guess','Watch the chance of '+goal+' as the model practices other loops.',560)
  if(step<fork)return chapter('One model is practicing','At '+fork+', we copy the model and change one learning rate.')
  if(step===fork)return chapter('One model becomes two','The weights and memory are identical. B now takes larger steps.',1250)
  if(step===split)return chapter('The first disagreement',
    'A picks '+answer('A')+'. B picks '+answer('B')+'. '+([answer('A'),answer('B')].includes(goal)?
      'The target is '+goal+'.':'Neither gets '+goal+' yet.'),1750)
  if(step===hit)return chapter('B gets it right once','One correct '+goal+' is a start. Watch the score on 32 new loops.',1750)
  if(step===onset?.confirmed)return chapter('Copying holds up',
    'Since '+onset.step+', B has passed three checks in a row with at least 24 of 32 new loops correct.',1600)
  if(step>onset?.confirmed)return chapter('A pattern worth testing','Try muting an attention head when the run ends.')
  if(step>hit&&hit>=0)return chapter('Can it copy new loops?',
    'Each square is another loop. A filled square means the next letter was right.')
  return chapter('Two rates, the same examples','Watch for the first time the two branches choose different letters.')
}

function scorePanel({ movie, key, config, step, readings, lens, score, guess, end, busy, film, vocab, a, b, edited, elapsed, observedTokens, canFollow, canReplay }) {
  const shared = step <= config.warmup
  const line = scenarios[key]
  const chosen = lens.side
  const selected = scoreAt(readings,chosen,step)
  const ready = !film && !busy && score?.done
  const verdict = score?.winner === 'tie' ? 'Both branches tied' : 'Branch '+score?.winner+(key==='copy' ? ' learned faster' : ' kept the old code better')
  const beat=copyChapter(movie)
  const heading = beat?.heading ?? (ready && step===end ? verdict : shared ? (step ? 'Training together' : 'Random weights') : 'Two training paths')
  return `<section class="score-panel">
    <div class="spread result-row"><h2>${heading}</h2>
      ${guess?'<span class="small">You picked '+esc(guess)+'</span>':busy?'<span class="small rate-now">'+(elapsed>0 && observedTokens ? num(Math.round(observedTokens*1000/elapsed))+' tokens/s · ':'')+seconds(elapsed)+'</span>':''}</div>
    <p>${beat?.message ?? (ready && step===end ? (key==='copy'?'Mean held-out loss':'Mean old-code loss')+' · A '+fmt(score.meanA)+' / B '+fmt(score.meanB)+'. Lower wins.' :
      shared ? 'Both branches share the first '+config.warmup+' updates.' : line.judge)}</p>
    <div class="scores">
      <div class="score-label"><span>${key==='copy'?'Branch · rate':'Branch'}</span><span>${edited?'Before':'Pick'}</span><span>${readings.label}</span><span>${readings.other}</span></div>
      ${tracks.map((s,j)=>{
        const point = scoreAt(readings,s,step)
        const probe = j && b ? b : a
        const value = field => !point?.[field] ? '—' : point[field].correct+'<small>/'+point[field].total+'</small>'
        const answer=field=>point?.[field]?point[field].correct+' of '+point[field].total:'unmeasured'
        const details=(edited?'Before temporary edits, predicts ':'Predicts ')+token(vocab[probe.top])+' at '+pct(probe.probs[probe.top])+'. At step '+(point?.step??0)+', '+readings.label+' '+answer('main')+', '+readings.other+' '+answer('other')+'.'
        return button('side','<span>'+chip(s)+'<small>'+(key==='copy'?config['rate'+s]:line.short[j])+'</small></span><bdi>'+
          token(vocab[probe.top])+'</bdi><span>'+value('main')+'</span><span>'+value('other')+'</span>'+testStrip(point),
          null,'score '+s,`data-side="${s}" aria-description="Inspect branch ${s}. ${details}" aria-pressed="${s===chosen}"`)
      }).join('')}
    </div>
    ${selected?.step!=null&&selected.step!==step?`<p class="score-stamp">Pick at step ${step} · tests last sampled at ${selected.step}</p>`:''}
    <div class="score-foot small">
      ${canReplay?button('decide','Replay one change','undo','link'):''}
      ${canFollow?button('routing','Follow one signal','target','link'):canReplay||selected?.step!==step?'':((edited?'Original scores':'Answers')+' · step '+(selected?.step??0))}
      ${film||busy ? '' :button('tests','See tests','target','link')}</div>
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
  return `<div class="spark" data-extent="${max}" aria-label="${message}" role="img">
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

function reel({ movie, config, trail, vocab, step, end, playing, readings, score, hidden, film, busy, field, waiting, firstHit, canTestHeads, effects, lens, edit }) {
  const finish = config.warmup + config.updates
  const max = hidden ? config.warmup : finish
  const limit = hidden ? config.warmup : end
  const choose = !film && !busy
  const onset = readings.B.onset
  const showTrail=!!trail && !hidden && !!trail.B[step]
  if(field==='prompt' && !showTrail)field='main'
  if(field==='heads' && (!showTrail || !canTestHeads)) field=showTrail?'prompt':'main'
  const headTest=field==='heads' ? headChart({effects,lens,edit,step,max,config,vocab,busy}) : null
  const byPrompt=showTrail && field==='prompt'
  const timeline = hidden ? warmupChart(movie,step) : headTest ? headTest.timeline : byPrompt ? probabilityCurve(trail,vocab,max,config.warmup,step,film||busy) :
    spark(readings, max, config.warmup, step, hidden, film && !hidden, field)
  const preview = scoreAt(readings, 'A', step)?.main
  const jumps = choose ? [
    [0, 'Random weights'], [config.warmup, 'Fork'],
    [score?.first && score.first + config.warmup, 'First disagreement', 'first'],
    [firstHit, 'B’s first correct guess', 'hit'],
    [onset?.step, (readings.id === 'copy' ? 'B copies' : 'Old code') + ' ≥75%', 'onset'],
    [end, 'End', 'last']
  ].filter(([at]) => at != null && at <= end).sort((a,b) => a[0] - b[0]) : []
  return `<section class="reel${hidden ? ' prologue' : headTest?' for-prompt testing-heads':byPrompt?' for-prompt':''}">
    <div class="spread reel-head">
      <div class="actions"><h2>${hidden ? 'First guesses' : 'Training history'}</h2>
        ${hidden?`<div class="pair-key"><span>P(${token(vocab[trail.target])})</span><span>Strongest rival</span><span>Top pick every ${readings.interval} steps</span></div>`:showTrail?metrics(readings,field,vocab[trail.target],canTestHeads):button('toggleScore', esc(field === 'main' ? readings.label : readings.other) + ' · accuracy ' + icon('down'), null, 'link')}
      </div>
      <div class="actions">${controls(film,busy,film||(!score?.done && !score?.first),score?.first)}
        ${hidden ? '' :
        film ? button('filmPlay', playing ? 'Pause' : 'Play', playing ? 'pause' : 'play', 'secondary') +
        button('skip', waiting ? 'Opening weights…' : 'Skip to end', 'end', 'link', waiting ? 'disabled' : '') :
        busy ? '' :
        (end < finish ? button('step', 'One step', 'next', 'secondary') : '') +
        iconButton('prev', 'Previous step', 'prev', step === 0 ? 'disabled' : '') +
        iconButton('play', playing ? 'Pause replay' : 'Play replay', playing ? 'pause' : 'play', end === 0 ? 'disabled' : '') +
        iconButton('next', 'Next step', 'next', step >= end ? 'disabled' : '')}
        <span class="step-count">Step <strong id="step">${step}</strong> / ${max}</span>
      </div>
    </div>
    <div class="preview-plot">
    <div class="timeline-box">
      ${timeline}
      <span class="timeline-fill" aria-hidden="true" style="width:${step * 100 / Math.max(1, max)}%"></span>
      <input type="range" id="${film ? 'film-scrub' : 'scrub'}" aria-label="Training step" aria-valuetext="${showTrail||hidden?stepLabel(trail,vocab,step,config.warmup):'Step '+step+(hidden?', shared model':'')}" min="0" max="${limit}"
        step="${film && (hidden||movie.key!=='copy') ? readings.interval : 1}" value="${step}" style="width:${limit * 100 / Math.max(1, max)}%" ${busy ? 'disabled' : ''}>
      <span class="tick-left">0 <span>· Random weights</span></span><span class="tick-right">${hidden ? 'Fork · ' : ''}${max}</span>
    </div>
    ${headTest?headTest.readout:byPrompt?recentPicks(trail,vocab,step,config.warmup,choose):''}
    ${hidden ? `<div class="preview-readout">
      <span class="caption">Correct next tokens</span>
      <strong>${preview?.correct ?? 0}<span> / ${preview?.total ?? 0}</span></strong>
      <p>${readings.id==='copy'?'Letters in new loops':'Original code'} · step ${preview?.step??step}</p>
      <div class="fragments" aria-hidden="true">${Array.from({length:preview?.total ?? 0}, (_,i) => '<i' + (i < preview.correct ? ' class="filled"' : '') + '></i>').join('')}</div>
    </div>` : ''}
    </div>
    ${byPrompt?winners(trail,vocab,step,config.warmup,max,lens.side,!!film||!!busy):''}
    ${headTest?.sites ?? ''}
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
    ${button('keys','Keyboard','keys','link')}
    ${film ? button('design', 'Experiment design', 'guide', 'link') : button('settings', 'Run details', 'controls', 'link')}
  </div>`
}

export function filmView(movie, lens, field) {
  const { key, frames, config, readings, hidden, index, vocab, score, guess, running, waiting } = movie
  const { step, a, b } = frames[index]
  const end = config.warmup + config.updates
  const args = { movie, key, step, a, b, vocab, trail:movie.trail, readings, score, guess, config, lens, end, film: true, hidden, playing: running, field, waiting }
  const before = lens.side==='B' && b ? b : a
  const panel = hidden ? wager(key,config) : scorePanel(args)
  const loading=waiting?`<div class="movie-wait" role="status"><progress aria-label="Opening weights"></progress>Opening ${movie.stopStep!=null?'step '+movie.stopStep:'the full checkpoint'} on this device…</div>`:''
  return loading+(hidden?'':quickTime({step,end,finish:end,playing:running,film:true,interval:key==='copy'?1:readings.interval}))+`<div class="deck ${hidden?'opening':'watching'}">
    ${signal({ ...args, spec: config.spec, prompt: config.prompt, before, shared: !b, lens:{...lens,playing:running},
      target:expectedFor(key,config.prompt),panel })}
  </div>${!hidden?liveStats(before,vocab,step):''}${reel(args)}${metadata(movie,true)}`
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
  const heading = (label, message, action = '') => `<div class="time-note" tabindex="-1">
    <span class="caption">${label} · ${step}</span><p>${message}</p><div class="actions">${action}</div></div>`
  if (first && timeline.base + first === step) {
    const from = token(vocab[timeline.A[step-1].top])
    const a = token(vocab[items.A.before.top]), b = token(vocab[items.B.before.top])
    const same = `Both picked <bdi>“${from}”</bdi> at ${step-1}. Now A picks <bdi>“${a}”</bdi> and B picks <bdi>“${b}”</bdi>.`
    const replay=available(data,step)?button('decide','Replay one change','undo','primary'):''
    if (lesson === 'copy' && items.A.row.backend === 'cpu' && config.rateA !== config.rateB) {
      const effect = edit?.kind === 'rate'
      const description = effect ? ` With this update’s rates exchanged, A picks <bdi>“${token(vocab[items.A.after.top])}”</bdi> and B picks <bdi>“${token(vocab[items.B.after.top])}”</bdi>.` :
        ' Both miss the target.'
      const correct=expectedFor(lesson,prompt)?.answer
      const misses=correct && ![items.A.before.top,items.B.before.top].some(id=>vocab[id]===correct)
      return heading('First disagreement', same + (misses||effect?description:''),
        (effect?'':replay) + button(effect ? 'undo' : 'exchange', effect ? 'Restore rates' : 'Exchange rates', 'undo', 'secondary') +
        button('isolate', 'Explain B’s update', 'arrow', 'link'))
    }
    return heading('First disagreement',same,replay+button('prev','Last agreement','prev','link'))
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

export function playbackBar(data, pos, playing, busy, field, lens, edit) {
  const { config, timeline, readings } = data
  return reel({ config, trail:data.trail, vocab:data.vocab, step: timeline.base + pos, end: timeline.base + timeline.end, playing,
    readings, score: timeline.verdict, busy, field, firstHit:firstHit(data), canTestHeads:data.canTestHeads, effects:data.effects, lens, edit })
}

export function stageBody(data, pos, lens, items, prompt, edit, busy) {
  const { config, timeline, vocab, readings, frame, guess, elapsed, lesson: key } = data
  const step = timeline.base + pos
  const a = frame?.a ?? items?.A.before
  const b = frame?.b ?? items?.B.before
  if (!a) return '<div class="deck placeholder"><p role="status">Reading this checkpoint…</p></div>'
  const after = items?.[lens.side].after
  const canFollow = !busy && data.canTestHeads && prompt==='BEACHBE' && (!edit || (edit.layer===0 && edit.position<6 && edit.value===0 && edit.stage==='head' && edit.channel==null))
  const story=busy?'':checkpointStory(data,step,prompt,edit,items)
  const canReplay=!busy && available(data,step) && !story.includes('data-action="decide"')
  const args = { key, config, readings, lens, step, a, b, vocab, guess, elapsed, busy, canFollow,canReplay, observedTokens:data.observedTokens, edited: !!edit, score: timeline.verdict,
    end: config.warmup + config.updates }
  const before = lens.side === 'A' || !b ? a : b
  return quickTime({step,end:timeline.base+timeline.end,finish:args.end,playing:!!lens.playing,busy})+
    `<div class="checkpoint-line">${story}</div><div class="deck">${signal({ ...args, spec: config.spec, prompt, before, after, shared: pos <= 0, edit,
    target:expectedFor(key,prompt),panel:scorePanel(args) })}
    </div>${busy ? liveStats(before,vocab,step) : ''}`
}
