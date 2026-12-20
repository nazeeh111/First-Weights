import { onSheetClose, button, esc, fmt, icon, signed, token, pct, fullPrompt } from './ui.js'
import { render } from './render.js'
import { download } from './storage.js'

const high = values=>Math.max(1e-12,...values.map(Math.abs))
const digits = x=>Math.abs(x)<1e-4 && x!==0 ? x.toExponential(2) : fmt(x,5)
const precise = p=>fmt(100*p,3)+'%'
const diff = delta=>signed(100*delta,Math.abs(delta)<.0001?5:3)+' pp'
const choice = (key,text,attrs='',style='secondary')=>
  `<button type="button" class="${style}" data-teach="${key}" ${attrs}>${text}</button>`
const glyph = (vocab,id)=>`<bdi>${token(vocab[id])}</bdi>`

function sequence(example,vocab) {
  const context=example.slice(0,-1)
  return `<div class="teaching-sequence" dir="ltr">
    <div>${context.length>12?'<span>…</span>':''}${context.slice(-12).map(id=>glyph(vocab,id)).join('')}</div>
    ${icon('arrow')}${glyph(vocab,example.at(-1))}
  </div>`
}

// Each bar has an independent signed value. The vertical scale is common
// within each row. Channel k always refers to the same readout input.
function band(name,values,active=null) {
  const peak=high(values)
  return `<div class="balance-row"><span>${name}</span><div class="balance">
    ${values.map((v,j)=>`<i title="Channel ${j+1} · ${digits(v)}" class="${v<0?'neg':'pos'} ${j===active?'on':''}"
        style="--v:${50*Math.abs(v)/peak}%"></i>`).join('')}
    </div><code title="Largest absolute value in this row">±${digits(peak)}</code></div>`
}

function change(signal, vocab) {
  const { first,last,target,from,to }=signal
  return `<div class="train-change">
    <span>Training guess <b>${glyph(vocab,first)} ${icon('arrow')} ${glyph(vocab,last)}</b></span>
    <span>Chance of ${glyph(vocab,target)} <b>${pct(from)} ${icon('arrow')} ${pct(to)}</b></span>
    <span>Change <b class="${to>=from?'gained':'lost'}">${diff(to-from)}</b></span>
  </div>`
}

export function trainingView(stats,vocab,spec,canStart) {
  const {signal,example,step}=stats
  if (!signal) return `<div class="before-training">
    <span class="caption">${step===0?'Random initialization':'Checkpoint'} · step ${step}</span>
    <h2>${step===0?'Watch a single update':'Waiting for the next update'}</h2>
    <p>Each batch has ${spec.batch} rows of ${spec.context} predictions. Follow one answer through the gradient and the change in its output weights.</p>
    ${canStart?button('single','Train one step','next','secondary'):''}
  </div>`
  return `<div class="training-view">
    <div class="spread"><span class="caption">Training row 1 · last answer</span><span>Step ${step-1} → ${step}</span></div>
    ${sequence(example,vocab)}
    ${change(signal,vocab)}
    <div class="balances">${band('This gradient',signal.contribution)}${band('Weight change',signal.change)}</div>
    <div class="balance-caption">Output weights for ${glyph(vocab,signal.target)} · ${spec.width} channels · positive above zero</div>
  </div>`
}

const lossLevel = fraction => `${7 + Math.round(42 * fraction)}%`

function grid(view, selection, effects, vocab, context) {
  const measured=effects.length===view.count
  const values=measured ? effects.map(p=>p.p-view.actual.p) : view.table.map(r=>r.loss)
  const maximum=high(values)
  const loop=view.table.map((r,i)=>{
    const v=values[i],top=effects[i]?.top
    const flipped=measured && top!==view.actual.top
    const active=i===selection.slot
    const title=`Row ${1+Math.floor(i/context)}, target ${1+i%context} · ${token(vocab[r.target])} · ${measured?
      diff(v)+' · pick '+token(vocab[top]):'loss '+fmt(v)}`
    const start=i%context===0?`<code>${1+i/context}</code>`:''
    const tone=measured?(v<0?'b':'mint'):'a'
    return start+`<button type="button" data-teach="cell" data-slot="${i}" title="${title}" aria-label="${title}"
      tabindex="${active?0:-1}" aria-pressed="${active}" class="${flipped?'flip':''} ${i===view.omit?'excluded':''}"
      style="--level:${lossLevel(Math.abs(v)/maximum)};--tone:var(--${tone})">${glyph(vocab,r.target)}</button>`
  }).join('')
  const label=measured?`Effect of skipping each answer on P(${token(vocab[view.focus])})`:'Which answer surprised the model?'
  return `<div class="loss-grid">
    <div class="spread"><h3>${label}</h3><span>${view.count} targets</span></div>
    <div class="loss-scroll"><div class="loss-map ${context<=16?'fit-grid':''}" style="--columns:${context}" role="group" aria-label="Select a training answer">${loop}</div></div>
    <div class="loss-key">${measured?`<span class="gained">↑ increased</span> <span class="lost">↓ decreased</span>
      <span class="flip-key">◆ changed pick</span><span>±${digits(100*maximum)} pp</span>`:
      `<span>Less surprise</span><i aria-hidden="true">${[0,.25,.5,.75,1].map(f=>`<b style="--level:${lossLevel(f)}"></b>`).join('')}</i><span>More</span><span>0–${fmt(maximum,2)} nats</span>`}</div>
  </div>`
}

function candidates(view,selected,effects,vocab) {
  const pick=(key,label,n)=>choice(key,label,`data-slot="${n}" aria-pressed="${selected===n}"`,'suggestion')
  const scored=effects.length===view.count
  const heuristic=pick('pick','Most surprised',view.surprise)+pick('pick','Most aligned',view.aligned)
  if (!view.canOmit) return `<p>${view.backend==='webgpu'?'The gradient below is a CPU reference. Omission tests require a CPU update.':'This update already ignores one answer. Its loss is crossed out.'}</p>`
  if (!scored) return `<div class="pick-target">${heuristic}
      ${view.canScan?choice('scan','Test all '+view.count, '', 'primary'):'<span>Select one answer at a time on this large batch.</span>'}
    </div><p class="scan-note">Each cell is an answer. Pick one to repeat this update without its loss. The model still sees the same text.</p>`
  const positions=effects.map((r,i)=>i).filter(i=>effects[i].top!==view.actual.top)
  const n=positions.length
  const strongest=effects.reduce((best,p,i)=>Math.abs(p.p-view.actual.p)>Math.abs(effects[best].p-view.actual.p)?i:best,0)
  return `<div class="pick-target">${pick('pick','Largest shift',strongest)}
    ${n?pick('pick',n===1?'Show flip':'Next flip',positions.find(i=>i>selected)??positions[0]):''}
    ${choice('reset','Show losses','','link')}</div>
    <p class="scan-note" role="status"><b>${n} of ${view.count}</b> single omissions changed the top prediction for ${fullPrompt(view.prompt)}. Each test started from the same weights and optimizer.</p>`
}

function contrast(vocab,view,detail) {
  const {masked}=detail
  const row=(label,r,style)=>`<div class="impact-result ${style}"><span>${label}</span>${glyph(vocab,r.top)}
    <code>${precise(r.win)}</code><code>${precise(r.p)}</code></div>`
  const moved=masked && masked.probe.top!==view.actual.top
  return `<section class="impact-step"><div class="spread">
    <h3>Test prompt</h3>${fullPrompt(view.prompt)}
    </div><div class="impact-label"><span>Update</span><span>Pick</span><span>Chance</span>
      <span>P(${token(vocab[view.focus])})</span></div>
    ${row('Before',view.prior,'')}
    ${row('As trained',view.actual,'A')}
    ${masked?row('Skip loss',masked.probe,'B'):''}
    ${masked?`<p class="finding"><b>${moved?'The pick flips':'The pick stays'}.</b>
      P(${token(vocab[view.focus])}) ${masked.probe.p>=view.actual.p?'rises':'falls'} by <strong>${diff(Math.abs(masked.probe.p-view.actual.p)).replace('+','')}</strong> when this loss is skipped.</p>`:''}
    </section>`
}

function numbers(view,detail,k,vocab) {
  const { signal:s,channels }=detail
  const ch=channels[k]
  const changed=ch.after-ch.before
  return `<div class="spread">
      <h3>Follow one weight</h3>
      <label class="pick-channel">Channel
        <input aria-label="Readout channel" type="range" min="1" max="${channels.length}" value="${k+1}" id="weight-channel">
        <code>${k+1} / ${channels.length}</code></label>
    </div>
    <div class="balances">
      ${band('This gradient',s.contribution,k)}
      ${band('Batch gradient',channels.map(c=>c.gradient),k)}
      ${band('Weight change',s.change,k)}
    </div>
    <p>Channel ${k+1} feeds the score for ${glyph(vocab,s.target)} through readout weight #${ch.index}. Each row scales independently. The upper half is positive.</p>
    <div class="math-bands">
      <div><span>Score gradient</span>
        <code>${s.ignored?'0 (ignored)':`(${digits(s.from)} − 1) / ${s.count}`}</code><b>${digits(s.slope)}</b></div>
      <div><span>This answer’s part</span><code>${digits(s.hidden[k])} × ${digits(s.slope)}</code><b>${digits(s.contribution[k])}</b></div>
      <div><span>Full gradient</span><code>sum before clipping</code><b>${digits(ch.gradient)}</b></div>
      <div><span>Weight change</span><code>${digits(ch.before)} → ${digits(ch.after)}</code><b>${digits(changed)}</b></div>
      ${detail.masked?`<div><span>Without this loss</span><code>${digits(ch.before)} → ${digits(ch.alternate)}</code><b>${digits(ch.alternate-ch.before)}</b></div>`:''}
    </div>
    <p>Adam scales the full gradient by ${fmt(view.clip,4)} for clipping, combines it with earlier moments and applies rate ${Number(view.rate.toPrecision(5))}. The result also includes any configured weight decay.</p>
    ${choice('weight','Inspect optimizer moments',`data-index="${ch.index}"`,'link')}`
}

function screen(state) {
  const {view,selection:d,effects,vocab,context,channel,link,more}=state
  const {slot,signal:s,example}=d
  const index=Math.floor(slot/context),position=slot%context
  const label=`Row ${index+1} · target ${position+1}`
  const canFork=view.canFork && d.masked
  return `<div class="teaching-meta">
    <span>Step ${view.step-1} → ${view.step} · ${view.at<=0?'Shared':'Branch '+view.side}</span>
    <span>${view.matched?'CPU control matched · '+view.controlHash:'Saved GPU update'}</span></div>
    <div class="test-headline">${d.masked ?
      `<div><span>After ${fullPrompt(view.prompt)}</span><div class="picks">
          ${glyph(vocab,view.actual.top)} ${icon('arrow')} ${glyph(vocab,d.masked.probe.top)}
        </div></div>
        <p>${d.masked.probe.top!==view.actual.top?
          'Ignoring this one answer changes the winning token.':'Ignoring this answer leaves the winning token unchanged.'}
          <br><span>Only the loss for ${glyph(vocab,s.target)} on row ${index+1} changes. All inputs stay the same.</span></p>` : ''}
    </div>
    <div class="teach-grid">
      <section>
        ${grid(view,d,effects,vocab,context)}
        ${candidates(view,slot,effects,vocab)}
      </section>
      <div class="teach-focus">
        <div class="spread"><h3>${label}</h3><span>Loss ${s.ignored?'ignored':fmt(s.loss)+' nats'}</span></div>
        ${sequence(example,vocab)}
        ${change(s,vocab)}
        ${contrast(vocab,view,d)}
      </div>
    </div>
    <div class="teach-actions">
      ${canFork?choice('fork',icon('fork')+'Fork without this answer','','primary'):
        view.canOmit?'<span>'+(!state.hasPair?'Continue to the first fork to save two paths.':'Use an ordinary CPU comparison to fork from this update.')+'</span>':''}
      ${link?choice('share','Copy step link'):''}
      ${choice('download','Export measurements')}
    </div>
    <details id="teach-numbers" ${more?'open':''}>
      <summary>Gradient, clipping and weight change</summary>
      <div id="channel-values">${numbers(view,d,channel,vocab)}</div>
    </details>
    <details><summary>What does the test establish?</summary>
      <p>The top grid contains the actual next-character targets. For each omission the worker rewinds one step and repeats the optimizer with the same weights, moments, random state, inputs and denominator (${view.count}). One loss contributes zero. Global clipping can change. Later positions still read that character.</p>
      <p>Surprise is −log P(answer). Alignment ranks the absolute dot product of two readout gradients before updating, one for the training answer and one for the test token. It ignores Adam and the earlier layers. A replay measures the actual effect of skipping a loss.</p>
      <p>Each result concerns this one batch and prompt. A changed pick can reflect a near tie. “pp” means percentage points. Any temporary prediction edits in the lab are left out of the test.</p>
      <p>Export includes the test prompt, vocabulary and these examples. Check the file before sharing.</p>
    </details>
    <div id="teach-link"></div>
    <a class="link study-link" href="#answers" target="_blank" rel="noopener">Which selection rule works better? See the study ${icon('external')}</a>`
}

function forkHTML(state) {
  const {view,selection,context}=state
  const {slot}=selection
  return `<section class="omit-form">
    <h3>Start at step ${view.step-1} on ${view.at<=0?'the shared path':'branch '+view.side}</h3>
    <p>A repeats the full update. B ignores target ${1+slot%context} of row ${1+Math.floor(slot/context)} once. The inputs and denominator stay identical. Both follow the same learning rate schedule and future batches.</p>
    <label>Steps including this one
      <input type="number" id="omit-steps" required min="1" max="512" value="8"></label>
    <p>The original experiment stays available under Comparison. Each fork adds checkpoints to this experiment.</p>
    <div class="actions">${choice('run','Fork and train','','primary')}${choice('back','Back')}</div></section>`
}

// Bind a single inspector to the lifetime of the dialog. The worker receives
// only bounded requests, and no previous selection can paint into a new one.
let nextRequest=0
export async function openTeaching({dialog,show,client,data,side,at,prompt,focus,slot,link,onWeight,onFork}) {
  const {vocab}=data,context=data.config.spec.context
  show('Inside one update','<div id="teaching"><p role="status">Replaying this update on a copy…</p></div>')
  const root=dialog.querySelector('#teaching')
  const active=()=>dialog.open && root.isConnected
  const state={context,vocab,hasPair:!!data.pairs.length,effects:[],more:false,link:!!link}
  let pending=false, scanning=false
  const cancel=()=>{ if(scanning) client.pause() }
  onSheetClose(dialog,root,cancel)
  function draw() {
    render(root,screen(state))
    const cell=root.querySelector('.loss-map [aria-pressed=true]')
    const holder=root.querySelector('.loss-scroll')
    if(cell && holder) {
      if(cell.offsetLeft<holder.scrollLeft || cell.offsetLeft+cell.offsetWidth>holder.scrollLeft+holder.clientWidth)
        holder.scrollLeft=cell.offsetLeft-holder.clientWidth/2+cell.offsetWidth/2
    }
  }
  async function update(position,scan=false,returnFocus=false) {
    if (pending || !active()) return
    const key=++nextRequest
    pending=true
    scanning=scan
    state.more=!!root.querySelector('#teach-numbers')?.open
    root.setAttribute('aria-busy','true')
    if(scan) {
      root.insertAdjacentHTML('afterbegin',`<div class="scan-progress">
        <span role="status">Measuring <b id="scan-${key}">0</b> of ${state.view.count}</span>${choice('cancel','Cancel scan')}</div>`)
    }
    try {
      const result=await client.send('teaching',{key,side,at,prompt,focus,slot:position,scan})
      if (!active()) return
      state.view=result.view
      state.selection=result.selection
      if (scan) state.effects=result.cancelled?[]:result.effects
      const h=state.selection.signal.hidden
      state.channel=h.reduce((k,v,i)=>Math.abs(v)>Math.abs(h[k])?i:k,0)
      draw()
      if(result.cancelled) root.querySelector('.scan-note').prepend('Scan cancelled. ')
      if(returnFocus) root.querySelector('.loss-map [aria-pressed=true]')?.focus({preventScroll:true})
    } finally {
      pending=false
      scanning=false
      root.removeAttribute('aria-busy')
      root.querySelector('.scan-progress')?.remove()
    }
  }
  const fail=err=>{
    if(!active()) return
    const box=dialog.querySelector('#dialog-error')
    box.hidden=false
    box.textContent=err.message
    if(!state.view) root.textContent=''
  }
  root.addEventListener('keydown',e=>{
    const cell=e.target.closest('[data-teach=cell]')
    const move={ArrowLeft:-1,ArrowRight:1,ArrowDown:context,ArrowUp:-context}
    if(!cell || !Object.hasOwn(move,e.key)) return
    e.preventDefault()
    const i=Number(cell.dataset.slot)+move[e.key]
    if(i>=0 && i<state.view.count) update(i,false,true).catch(fail)
  })
  root.addEventListener('input',e=>{
    if(e.target.id!=='weight-channel') return
    state.channel=Number(e.target.value)-1
    render(root.querySelector('#channel-values'),numbers(state.view,state.selection,state.channel,vocab))
  })
  async function action(el) {
    const {teach:key,slot:value}=el.dataset
    if (key==='cancel') return cancel()
    if (pending || !active()) return
    const {view,selection,effects}=state
    const i=selection.slot
    if (key==='cell' || key==='pick') return update(Number(value),false,key==='cell')
    if (key==='scan') return update(i,true)
    if (key==='reset') { state.effects=[]; draw(); return }
    if (key==='share') {
      const url=link(i)
      try {
        await navigator.clipboard.writeText(url)
        if(active()) el.textContent='Link copied'
      } catch {
        if (!active()) return
        root.querySelector('#teach-link').innerHTML=`<label>Public step link<input readonly value="${esc(url)}"></label>`
        root.querySelector('#teach-link input').select()
      }
      return
    }
    if (key==='download') {
      const payload={format:'first-weights/answer-1',vocab,context,view,selection,effects}
      download('answers-step-'+view.step+'.json',JSON.stringify(payload,null,2))
      return
    }
    if (key==='weight') {
      dialog.close()
      return onWeight(Number(el.dataset.index))
    }
    if (key==='fork' && view.canFork) {
      state.more=!!root.querySelector('#teach-numbers')?.open
      root.innerHTML=forkHTML(state)
      root.querySelector('#omit-steps').focus()
      return
    }
    if (key==='back') { draw(); return }
    if (key==='run' && view.canFork) {
      const input=root.querySelector('#omit-steps')
      if(!input.reportValidity()) return
      const treatment={kind:'omit',index:Math.floor(i/context),position:i%context}
      return onFork({side,at:at-1,prompt,updates:Number(input.value),rateA:view.peak,rateB:view.peak,
        train:true,backend:'cpu',treatment})
    }
  }
  root.addEventListener('click',e=>{
    const el=e.target.closest('[data-teach]')
    if(el) action(el).catch(fail)
  })
  await update(slot).catch(fail)
}
