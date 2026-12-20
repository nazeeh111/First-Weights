import { evidenceView, treatmentFor } from './recipe-view.js'
import { corpus, effectiveRate, limits, splitText, shape } from '../engine/data.js'
import { layout } from '../engine/graph.js'
import { estimateBytes } from './resources.js'
import { recipe } from './lessons.js'
import { clockTask } from './clock.js'
import { $, num, fmt, button, esc, icon, select, number } from './ui.js'

// Model size and archive sizes depend on the fitted training vocabulary.
// Avoid counting any novel characters in the validation suffix.
export function dataFor(form) {
  const source = form.get('source')
  if (source === 'separate') return {train:form.get('corpus'),validation:form.get('validation')}
  if (source === 'private') return splitText(form.get('corpus'), Number(form.get('context')))
  if (source === 'clock') return clockTask().texts
  return recipe(source === 'copy' ? 'copy' : 'sky').texts
}

export function readShape(form) {
  const n = k => Number(form.get(k))
  const spec = Object.fromEntries(['context','width','heads','layers','batch','seed'].map(k=>[k,n(k)]))
  const decay=n('decay'),clip=n('clip'),ramp=n('ramp'),cosine=form.get('schedule')==='cosine'
  if (decay || clip!==1 || ramp || cosine || form.get('duration')) {
    spec.tuning = { decay,clip,ramp,cosine,end:n('duration') || n('warmup')+n('updates') }
  }
  return shape(spec)
}

export const profiles = {
  quick:{ label:'Quick',layers:1,heads:2,width:16,context:16,batch:4,warmup:24,updates:72 },
  study:{ label:'Two layers',layers:2,heads:4,width:32,context:16,batch:4,warmup:32,updates:128 },
  deep:{ label:'Four layers',layers:4,heads:4,width:64,context:16,batch:2,warmup:8,updates:24 }
}

export function trainingFields() {
  return `<div class="profile-row">${Object.entries(profiles).map(([id,v])=>
    button('profile','<span>'+v.label+'</span>',null,'',`data-profile="${id}" title="${v.layers} layers · width ${v.width} · context ${v.context}"`)).join('')}</div>
  <div id="architecture"></div>
  <div class="fields spec-fields">
    ${select('layers','Layers',[1,2,3,4],1)}
    ${select('heads','Attention heads',[1,2,3,4],2)}
    ${number('width','Width',16,4,limits.width)}
    ${number('context','Context length',16,2,limits.context)}
    ${number('batch','Batch size',4,1,limits.batch)}
    ${number('seed','Random seed',42,0,4294967295)}
  </div>`
}

export function optimizerFields() {
  return `<details id="optimizer"><summary>Optimizer and schedule</summary>
    <div class="fields">
      ${select('schedule','Learning rate schedule',[['flat','Constant'],['cosine','Cosine to 10%']],'flat')}
      ${number('ramp','Rate warmup steps',0,0,128)}
      ${number('decay','Weight decay',0,0,1,'any')}
      ${number('clip','Gradient norm limit',1,0.01,100,'any')}
      <label>Schedule length<input name="duration" type="number" min="1" max="8192" step="1" placeholder="Through final step"></label>
    </div>
    <p>The initial rate controls shared training. Each branch uses its own peak rate. The schedule continues across forks. A positive decay uses AdamW on every matrix.</p>
    <div id="schedule-preview"></div>
  </details>`
}

export function fits(params, warmup, updates, gpu) {
  if (!Number.isInteger(warmup) || warmup<0 || warmup>128 || !Number.isInteger(updates) || updates<1 || updates>limits.steps) return null
  const safe = (w,n) => estimateBytes(params,w,n,gpu)<limits.archive
  if (safe(warmup,updates)) return {warmup,updates}
  // Keep some budget on each side of the fork where possible.
  for (let n=updates-1;n>=1;n--) {
    const w = Math.round(warmup*n/updates)
    if (safe(w,n)) return {warmup:w,updates:n}
  }
  return safe(0,1) ? { warmup:0,updates:1 } : null
}

function previewRate(form,spec) {
  const n=k=>Number(form.get(k)), fork=n('warmup'), end=fork+n('updates')
  if(!Number.isInteger(end)||end<1||fork<0||end>640)return ''
  const rate = (s,i) => effectiveRate(n(i<=fork?'initialRate':'rate'+s),i,spec.tuning)
  const max = Math.max(.00001,...['A','B'].flatMap(s=>Array.from({length:end},(_,i)=>rate(s,i+1))))
  const curve=s=>Array.from({length:end},(_,i)=>
    (1000*(i+1)/end).toFixed(2)+','+(56-50*rate(s,i+1)/max).toFixed(2)).join(' ')
  const f=1000*fork/end
  return `<svg viewBox="0 0 1000 60" preserveAspectRatio="none" role="img" aria-label="Effective learning rate by update">
    <path d="M${f},0V60" stroke="#8d98a4" stroke-dasharray="3 4"/>
    <polyline points="${curve('B')}" stroke="var(--b)"/>
    <polyline points="${curve('A')}" stroke="var(--a)" stroke-dasharray="4 3"/></svg>
    <div class="spread"><span>Final rates</span><code>A ${fmt(rate('A',end),6)} · B ${fmt(rate('B',end),6)}</code></div>`
}

function modelMap(spec, vocab, count) {
  const {width,heads,layers,context,batch}=spec
  const block = i=>`<span class="plan-block"><span>${Array.from({length:heads},()=>'<i></i>').join('')}</span>Layer ${i+1}</span>`
  return `<div class="plan-readout"><span><b>${num(count)}</b> weights</span><span>${width/heads} channels per head</span></div>
    <div class="model-plan">
      <span>${vocab}<small>Vocabulary</small></span>${icon('arrow')}
      <div>${Array.from({length:layers},(_,i)=>block(i)).join('')}</div>
      ${icon('arrow')}<span>${width}<small>Width</small></span>
    </div>
    <p>Each update scores ${batch} × ${context} = ${num(batch*context)} next tokens.</p>`
}

export function estimate() {
  const el=$('#new-form'), form=new FormData(el)
  const n=k=>Number(form.get(k))
  const gpu = form.get('backend') === 'webgpu'
  const warmup=n('warmup'), updates=n('updates')
  const action=$('[data-action=fitSteps]')
  action.hidden=true
  $('#schedule-preview').replaceChildren()
  const message=$('#estimate')
  message.classList.remove('over')
  try {
    if (!Number.isInteger(warmup) || warmup<0 || warmup>128 || !Number.isInteger(updates) || updates<1 || updates>limits.steps) throw Error('Use 0–128 shared steps and 1–512 per branch.')
    const spec=readShape(form)
    const texts=dataFor(form)
    const {vocab,training,valid}=corpus(texts,spec.context)
    const params=layout(spec,vocab.length).count
    const bytes=estimateBytes(params,warmup,updates,gpu)
    const steps=warmup+2*updates
    $('#data-evidence').innerHTML=evidenceView(texts.train,form,spec,vocab,treatmentFor(el))
    $('#architecture').innerHTML=modelMap(spec,vocab.length,params)
    const unknown=valid.filter(id=>id===0).length
    $('#split').textContent = num(training.length)+' training · '+num(valid.length)+' validation characters'+
      (unknown?' · '+num(unknown)+' unseen characters mapped to UNK':'')
    const plan=fits(params,warmup,updates,gpu)
    const over=bytes>=limits.archive
    message.textContent = num(steps)+' updates · '+num(steps*spec.context*spec.batch)+' targets · '+
      fmt(bytes/1048576,1)+' MiB checkpoint budget'+(over?' · above the 32 MiB limit':'')
    message.classList.toggle('over',over)
    action.hidden = !(over && plan)
    if (plan) {
      action.dataset.warmup=String(plan.warmup)
      action.dataset.updates=String(plan.updates)
      action.textContent='Fit to '+plan.warmup+' + '+plan.updates+' steps'
    }
    $('#schedule-preview').innerHTML=previewRate(form,spec)
    for(const btn of el.querySelectorAll('[data-profile]')) {
      const profile = profiles[btn.dataset.profile]
      btn.setAttribute('aria-pressed',String(['layers','width','heads','context','batch'].every(k=>profile[k]===spec[k])))
    }
  } catch (err) {
    $('#architecture').innerHTML='<p class="budget-error">'+esc(err.message)+'</p>'
    $('#data-evidence').replaceChildren()
    $('#split').textContent=''
    message.textContent='Check the data and model settings.'
  }
}

export function applyProfile(el) {
  const profile=profiles[el.dataset.profile]
  const fields=$('#new-form').elements
  for(const [key,value] of Object.entries(profile)) if (key!=='label') fields[key].value=value
  estimate()
}

export function fitSteps(el) {
  const fields=$('#new-form').elements
  fields.warmup.value=el.dataset.warmup
  fields.updates.value=el.dataset.updates
  estimate()
}
