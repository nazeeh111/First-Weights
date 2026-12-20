import { $, chip, esc, fmt, icon, num, number, pct, select } from './ui.js'
import { planAdapter, readShapeFile, defaults, readRecipe, parseTrace, firstLapse, smolShape, exampleShape, traceLimit } from './adapters.js'
import { asset } from './source.js'
import { download } from './storage.js'
import { render } from './render.js'

const help='https://github.com/nazeeh111/First-Weights/blob/main/native/README.md'
const sides=['A','B']
// Values live only in this tab. Never retain a file handle, user-provided
// configuration blob, trace or checkpoint in a recipe draft.
let recipeDraft
const names={badges:'SmolLM2 · 1.7B',adapters:'Color lesson',scale:'1B stress test'}
const act=(key,label,style='secondary',extra='')=>`<button type="button" data-adapter="${key}" class="${style}" ${extra}>${label}</button>`
const label=(trace,id)=>Object.hasOwn(trace.tokens,id)?esc(trace.tokens[id]):'ID '+id
const smallRate=x=>Number(x.toPrecision(4)).toString()
const hint=`<p>Compare two learning rates on one frozen model. Train locally in Python.</p>`
const probe=(row,index)=>index>=0?row.probes[index]:row
const chance=p=>p>0 && p<.01?fmt(p*100,3)+'%':pct(p)

function lineChart(trace,at,metric,index) {
  const loss=metric==='loss'
  const value=row=>loss?row.loss:probe(row,index).targetP
  const values=[value(trace.base), ...trace.rows.flatMap(r=>sides.map(s=>value(r[s])))]
  const low=Math.min(...values), high=Math.max(...values)
  const pad=Math.max((high-low)*.13,loss?.002:.001)
  const min=Math.max(0,low-pad)
  const max=loss?high+pad:Math.min(1,high+pad)
  const end=Math.max(1,trace.rows.at(-1).step)
  const x=s=>1000*s/end, y=v=>100*(1-(v-min)/(max-min))
  const format=v=>loss?fmt(v,max-min<.25?3:2):fmt(100*v,max-min<.08?2:1)+'%'
  const marker=trace.rows[at]
  const path=s=>trace.rows.map(r=>x(r.step)+','+y(value(r[s]))).join(' ')
  const base=y(value(trace.base))
  const title=loss?'Validation loss':'Probability of the target'
  return `<div class="adapter-chart">
    <div class="spread">
      <h2>${title}</h2>
      <div class="adapter-metrics">${act('loss','Loss','','aria-pressed="'+loss+'"')}${act('targetP','Target probability','','aria-pressed="'+(!loss)+'"')}</div>
    </div>
    <div class="adapter-lines" title="Choose the closest measured step">
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label="${title} for both adapters at ${trace.rows.length} measured steps">
        ${[0,25,50,75,100].map(k=>`<path d="M0 ${k}H1000" stroke="#303945"/>`).join('')}
        <path d="M0 ${base}H1000" stroke="#8793a1" stroke-dasharray="4 4"/>
        <polyline points="${path('B')}" stroke="var(--b)"/>
        <polyline points="${path('A')}" stroke="var(--a)" stroke-dasharray="4 3"/>
        <path d="M${x(marker.step)} 0V100" stroke="#e5ebf0"/>
      </svg>
      ${[0,.5,1].map(v=>`<span style="bottom:${100*v}%">${format(min+v*(max-min))}</span>`).join('')}
      ${sides.map(s=>`<i class="${s}" style="top:${y(value(marker[s]))}%;left:${x(marker.step)/10}%"></i>`).join('')}
    </div>
    <div class="adapter-scale"><span>0</span><span>Training step · fitted scale</span><span>${trace.rows.at(-1).step}</span></div>
    <div class="adapter-summary">
      <span>Frozen <b>${loss?fmt(trace.base.loss):chance(value(trace.base))}</b></span>
      ${sides.map(s=>`<span class="${s}">${chip(s)}<b>${loss?fmt(marker[s].loss):chance(value(marker[s]))}</b></span>`).join('')}
    </div>
  </div>`
}

function signal(trace,row,side,disabled,index,source) {
  const p=probe(disabled?trace.base:row[side],index)
  const question=trace.questions[index]
  const length=question?.length ?? trace.config.context
  const text=question?.prompt ?? (source==='adapters'?'sun is white . moon is gold . sky is':null)
  const max=Math.max(.01,...p.hidden.map(Math.abs))
  return `<section class="adapter-probe ${disabled?'shared':side}">
    <div class="spread">
      <h2>${question?'Selected question':'One validation token'}</h2>
      <div class="adapter-metrics">${sides.map(s=>act(s,'Branch '+s,s,'aria-pressed="'+(!disabled && side===s)+'"')).join('')}</div>
    </div>
    ${text?`<p class="native-question">${esc(text)} <b>?</b></p>`:''}
    <div class="probe-values">
      <div><span>Next token</span><bdi>${label(trace,p.top)}</bdi><strong>${chance(p.confidence)}</strong></div>
      <div><span>Target</span><bdi>${label(trace,p.target)}</bdi><strong>${chance(p.targetP)}</strong></div>
    </div>
    <div class="tiny-label">Last layer · mean attention across heads</div>
    <div class="mass-bands">${p.attention.map((v,i)=>`<i style="opacity:${.13+.87*Math.sqrt(v)}" title="Position ${length-p.attention.length+i+1} · ${pct(v)}"></i>`).join('')}</div>
    <div class="tiny-label">Final hidden state · 16 channel averages</div>
    <div class="mass-bands">${p.hidden.map(v=>`<i style="background:var(--${v<0?'b':'mint'});opacity:${.14+.86*Math.abs(v)/max}" title="${fmt(v,5)}"></i>`).join('')}</div>
    <div class="spread adapter-switch">${act('disable',disabled?'Restore adapter':'Show frozen base','link','aria-pressed="'+disabled+'"')}
      <span>${disabled?'Adapter off':'Adapter '+side} · ${length>16?'last 16 positions':'all positions'}</span></div>
  </section>`
}

function questionGrid(state,row) {
  const {trace,question,source}=state
  if(!trace.questions.length)return ''
  const tally=r=>r.probes.filter(item=>item.top===item.target).length
  const title=source==='badges'?'Does it know the badge colors?':'Your next-token tests'
  const selected=state.disabled?trace.base:row[state.side]
  const name=(q,j)=>source==='badges'?['moon','sun','sea','leaf'][j]:q.prompt||'Question '+(j+1)
  const pick=p=>`<span class="choice ${p.top===p.target?'right':'miss'}">${label(trace,p.top)} ${p.top===p.target?icon('check'):''}</span>`
  return `<section class="native-questions">
    <div class="spread"><h2>${title}</h2><span>Correct at step ${row.step} · A ${tally(row.A)}/${trace.questions.length} · B ${tally(row.B)}/${trace.questions.length}</span></div>
    <p>Select a row to follow its answer across training. The validation loss uses the same fixed windows for every row.</p>
    <div class="badge-head"><span>Question</span><span>Answer</span><span>Frozen</span><span>Pick A</span><span>Pick B</span><span>Target P</span></div>
    ${trace.questions.map((q,j)=>{
      const target=selected.probes[j]
      return act('question',`<span>${esc(name(q,j))}</span><b>${label(trace,target.target)}</b>
        ${[trace.base,row.A,row.B].map(s=>pick(s.probes[j])).join('')}
        <span style="--p:${100*target.targetP}%">${chance(target.targetP)}</span>`,'badge-row',
        `aria-pressed="${j===question}" data-question="${j}"`)
    }).join('')}
    <p>Target P is the chance of the correct answer under ${state.disabled?'the frozen model':'branch '+state.side}. ${source==='badges'?'All four label pairs were practiced. The evaluation wording was held out.':'These questions can overlap the training text.'}</p>
  </section>`
}

function lapseControl(state) {
  const {trace,index,source}=state
  const event=firstLapse(trace)
  if(!event)return ''
  const {side,before,after,question}=event
  const word=source==='badges'?['moon','sun','sea','leaf'][question]+' badge':'question '+(1+question)
  const jump=(i,verb)=>act('lapse',verb+' · '+trace.rows[i].step,'secondary',
    `data-sample="${i}" aria-pressed="${i===index && state.side===side && state.question===question && !state.disabled}"`)
  return `<div class="native-lapse">
    <span>${icon('undo')} Branch ${side} lost the ${word} answer while validation loss fell.</span>
    <div class="actions">${jump(before,'Correct')+jump(after,'Missed')}</div></div>`
}

function viewer(state) {
  const {trace, index, metric, side, disabled, source, playing,question}=state
  const row=trace.rows[index],cfg=trace.config,first=trace.rows.find(r=>probe(r.A,question).top!==probe(r.B,question).top)
  const end=trace.rows.length-1
  const intro=source==='badges'?'Can it learn four badge colors?':source==='adapters'?'A small model learned four color labels. Can an adapter reverse them?':
    source==='scale'?'Two adapters on a billion frozen parameters':'Your local training history'
  const statement=source==='badges'?
    'Test a pretrained SmolLM2 on four familiar labels in a sentence the adapters never practiced.':
    source==='adapters'?
    'The frozen model was first trained on the original color code. The adapters practice reversed answers. Validation repeats those same rules.':
    source==='scale'?'A CPU stress test on a random Llama architecture with a 12-token vocabulary. These steps check updates and recovery. They do not measure language quality.':
    'Measurements from your file. Only the original training machine can continue the saved adapters.'
  const active=trace.rows.at(-1).step<cfg.steps
  const evidence=source==='local'?'Imported measurements':'Recorded · CPU'
  return `<div class="trace-intro">
      <span class="caption">${evidence} · ${esc(trace.model)} · ${active?'partial run':'complete'}</span>
      <h2>${intro}</h2><p>${statement}</p>
    </div>
    <div class="adapter-spec">
      <span><b>${num(trace.baseParameters)}</b> frozen weights</span>
      <span><b>${num(trace.trainablePerBranch)}</b> trainable per branch</span>
      <span class="spec-more">Rank <b>${cfg.rank}</b></span>
      <span class="spec-more"><b>${cfg.targets.toUpperCase()}</b> · last ${cfg.layers} layers</span>
      <span class="spec-more"><b>${cfg.batch*cfg.context}</b> tokens per step</span>
      <span class="spec-more">A <b>${smallRate(cfg.rateA)}</b> · B <b>${smallRate(cfg.rateB)}</b></span>

    </div>
    ${lapseControl(state)}
    <div class="adapter-transport">
      ${act('play',icon(playing?'pause':'play')+(playing?'Pause':'Replay'),'secondary',end?'':'disabled')}
      <label class="scrub"><span>Step <b id="adapter-step">${row.step}</b> / ${cfg.steps}</span>
      <input type="range" id="adapter-cursor" min="0" max="${end}" value="${index}" aria-label="Recorded observation" ${end?'':'disabled'}></label>
      ${first?act('first','First sampled split · '+first.step):'<span>No split in sampled picks</span>'}
    </div>
    <div class="adapter-panels">${lineChart(trace,index,metric,question)}${signal(trace,row,side,disabled,question,source)}</div>
    ${questionGrid(state,row)}
    <div class="adapter-recipe-line"><span>Rank ${cfg.rank} · ${cfg.targets.toUpperCase()} on the last ${cfg.layers} layers · ${cfg.batch*cfg.context} tokens per step</span>
      <div class="actions">${source==='badges'?act('reuse','Edit these settings','link'):''}
      ${act('recipe','Save recipe','link')}</div>
    </div>
    <p class="adapter-explanation">${metric==='loss'?'Lower loss means the model assigned more probability to the validation text.':question>=0?'The lines track the chosen answer on the same question.':'The lines track the last target in the first validation window.'}
      The slider visits measured steps. Training runs in Python and the browser plays back the measurements.</p>
    <div class="grid-scroll"><table class="adapter-table"><thead><tr>
      <th>Step ${row.step}</th><th>Peak rate</th><th>Effective rate</th><th>Batch loss</th><th>Gradient norm</th><th>Validation loss</th><th>Selected target P</th></tr></thead>
      <tbody>${sides.map(s=>`<tr><td>Branch ${s}</td><td>${smallRate(cfg['rate'+s])}</td>
        <td>${row.step?smallRate(row[s].lr):'—'}</td><td>${fmt(row[s].train)}</td><td>${fmt(row[s].gradient)}</td>
        <td>${fmt(row[s].loss,5)}</td><td>${chance(probe(row[s],question).targetP)}</td></tr>`).join('')}</tbody></table></div>
    <div class="adapter-notes">
    ${source==='badges'?`<p><b>One correct badge out of four.</b> At step 24 branch B assigned more probability to every target than the base did. It still chose the wrong token on three prompts. This one-seed example tests a narrow skill.</p>
      <p>We reloaded both PEFT exports and checked the frozen model. Resuming from step 12 reproduced both final adapters and their Adam states. <a href="${help}#pretrained-badge-example" class="link" target="_blank" rel="noopener">Repeat the 1.7B run ${icon('external')}</a></p>`:''}
    ${source==='adapters'?'<p><b>Check the difference.</b> Branch B reduced average loss while still missing this target. A lower average can hide a wrong answer.</p>':''}
    ${source==='scale'?'<p><b>Check the difference.</b> The faster rate finished with higher loss on the validation windows. The base remained frozen.</p>':''}
    <p>${num(trace.training)} training tokens · ${num(trace.validation)} validation tokens · ${trace.validationWindows} fixed validation windows.
      ${trace.controlStep?'At step '+trace.controlStep+', the trainer disabled the adapters and recovered the original baseline.':'No final control recorded yet.'}</p>
    <details><summary>What is measured?</summary><p>By default a trace tests the token after the first validation context. Optional probe questions are scored separately. The attention strip shows the mean across heads at the last query, cropped to the last 16 positions without renormalizing. The lower strip groups consecutive hidden channels and rescales their means within this observation. Coral is negative, mint is positive.</p>
      <p>Showing the frozen base switches the probe to the measured adapter-off output. It leaves both training histories intact. Comparisons are local to this model, dataset and seed. Early samples can miss temporary disagreements.</p>
      <p>${source==='local'?'Imported traces are checked for format and consistency. Their origin cannot be certified.':'These synthetic examples were trained and restored in the project’s CPU workflow.'}
        <a href="${help}" target="_blank" rel="noopener" class="link">Methods and limitations ${icon('external')}</a></p>
    </details></div>`
}

function setup() {
  const c=defaults
  return `<form id="native-recipe" autocomplete="off">
    <div class="lower forms adapter-setup">
    <section>
      <h2>1. Choose your model</h2>
      <p>Use a trusted local directory containing a tokenizer, config and unquantized safetensors. The Python trainer expects a Llama-style decoder with separate attention projections.</p>
      <label class="file">Estimate from local config.json<input id="native-shape" type="file" accept=".json,application/json"></label>
      <div id="native-estimate" aria-live="polite"></div>
      <p>Only the architecture fields are used here. The browser never reads model weights. The estimate excludes activations, temporary buffers, framework overhead and some biases.</p>
      <h2>2. Configure LoRA</h2>
      <div class="fields">${number('rank','Rank',c.rank,1,64)}${number('alpha','Alpha',c.alpha,1,256)}
        ${number('layers','Final layers to adapt',c.layers,1,128)}
        ${select('targets','Projections',[['qv','Query and value'],['qkvo','Query, key, value and output']],c.targets)}
      </div>
      <p>Higher rank adds trainable parameters. The update scale is alpha divided by rank. The frozen weights still need to fit on your device.</p>
    </section>
    <section><h2>3. Compare rates</h2>
      <div class="fields">
        ${number('rateA','Peak rate A',c.rateA,1e-7,.05,'any') + number('rateB','Peak rate B',c.rateB,1e-7,.05,'any')}
        ${number('context','Tokens per sequence',c.context,4,512)+number('batch','Sequences per batch',c.batch,1,8)}
        ${number('steps','Updates per branch',c.steps,1,4096)+number('every','Evaluate every N steps',c.every,1,512)}
        ${number('seed','Seed',c.seed,0,4294967295)+number('ramp','Rate warmup',c.ramp,0,512)}
        ${select('schedule','Schedule',[['cosine','Cosine to 10%'],['constant','Constant']],c.schedule)}
        ${number('clip','Gradient norm limit',c.clip,.01,100,'any')}
        ${number('decay','Weight decay',c.decay,0,1,'any')}
      </div>
      <button class="primary">${icon('export')} Download recipe</button>
      <p>Contains settings only. Keep your model, text, training files and adapters private.</p>
    </section>
    </div>
    <details class="native-probe-file"><summary>Optional · add your own questions</summary>
      <p>Add up to eight prompts. Each answer must extend the prompt by one token under your model’s tokenizer. Include the leading space when needed.</p>
      <div id="question-list"></div>
      <div class="actions">${act('add','Add a question','secondary')}${act('saveQuestions',icon('export')+' Download probes.json','secondary')}</div>
      <p>The draft lasts until reload. This separate file contains the literal prompts and answers. Keep it private. Append <code>--probes ./probes.json</code> to the command below.</p>
    </details>
    <h2>4. Run on your machine</h2>
    <p>From the repository, install the <a class="link" href="${help}" target="_blank" rel="noopener">native dependencies ${icon('external')}</a> in a Python environment. Save the recipe beside your model directory and text file. Use a fresh output directory.</p>
    <pre>python -m native.train --base ./model --text ./text.txt --recipe ./recipe.json --out ./experiment</pre>
    <p>Open <code>experiment/trace.json</code> above during training or when it finishes. Only numeric token IDs appear by default. The optional <code>--labels</code> switch reveals text fragments and all probe prompts. Every full checkpoint holds two PEFT adapters and both Adam states.</p>
  </form>`
}

export function memoryPanel(model,config,custom=false) {
  const info=planAdapter(model,config)
  const {name:kind,depth,dim}=readShapeFile(model)
  const gib=n=>(n/2**30).toFixed(2)+' GiB'
  return `<div class="adapter-memory">
    <span>${custom?'Your configuration':'Example configuration'} · ${esc(kind)} · ${depth} layers · width ${dim}</span>
    <strong>${num(info.parameters)}</strong> estimated base parameters
    <div><span>Per adapter</span><b>${num(info.trainable)}</b></div>
    <div><span>32-bit base + training state</span><b>${gib(info.fp32)}</b></div>
    <div><span>BF16 base + training state</span><b>${gib(info.bf16)}</b></div>
    <div><span>Tokens per branch</span><b>${num(info.tokens)}</b></div>
    <span>Estimates include both adapters, their gradients and two Adam moments. Budget additional memory for the forward and backward passes.</span>
  </div>`
}

// One local session. An imported trace can never supply a URL or change
// training settings. A newer file selection invalidates outstanding reads.
export function mountAdapters(parent) {
  parent.innerHTML=`<section id="lora-lab">
    <div class="adapter-intro"><div><h1>Fine-tune with LoRA</h1>${hint}</div>
      ${act('setup',icon('controls')+' Configure a run','primary')}</div>
    <div class="adapter-toolbar">
      <div class="adapter-tabs">${Object.keys(names).map(k=>act(k,names[k],'','aria-pressed="false"')).join('')}</div>
      <div class="actions">
        <label class="file adapter-file">${icon('import')} Open trace<input id="native-file" type="file" accept=".json,application/json" aria-label="Open training trace"></label>
        ${typeof window.showOpenFilePicker==='function'?act('follow',icon('play')+' Follow file','secondary'):''}
      </div>
    </div>
    <div id="adapter-status" role="status"></div>
    <div id="native-data"></div>
    <div id="native-plan" hidden>${setup()}</div>
    <p class="adapter-foot">The browser plays measurements and designs recipes. The Python trainer uses your local model and text. Traces can contain token labels. No upload is needed.</p>
  </section>`
  const root=$('#lora-lab'), status=$('#adapter-status'),viewerRoot=$('#native-data'),form=$('#native-recipe')
  const state={source:'adapters',side:'B',disabled:false,trace:null,index:0,metric:'loss',playing:false}
  let ticket=0, watchTimer, playbackTimer, handle, shapeFile, lastStamp
  const say=(message,problem=false)=>{
    status.textContent=message
    status.classList.toggle('problem',problem)
  }
  const halt=()=>{clearInterval(playbackTimer);state.playing=false}
  function closeWatch() {
    ticket++
    clearTimeout(watchTimer)
    handle=null
    lastStamp=null
  }
  function draw() {
    if (!root.isConnected) { closeWatch(); halt(); return }
    const plan=state.source==='setup'
    $('#native-plan').hidden=!plan
    viewerRoot.hidden=plan
    for (const tab of root.querySelectorAll('.adapter-tabs button')) {
      tab.setAttribute('aria-pressed',String(state.source===tab.dataset.adapter))
    }
    const follow=root.querySelector('[data-adapter=follow]')
    if(follow) follow.textContent=handle?'Stop following':'Follow file'
    if (!plan && state.trace) {
      render(viewerRoot,viewer(state))
      $('#adapter-cursor').value=String(state.index)
    }
  }
  const questions=()=>[...form.querySelectorAll('.question-line')].map(r=>({
    prompt:r.querySelector('.q-prompt').value,answer:r.querySelector('.q-answer').value
  }))
  function addQuestion({prompt='',answer=''}={},focus=false){
    const list=$('#question-list')
    if(list.childElementCount>=8) return say('Use up to eight questions.',true)
    list.insertAdjacentHTML('beforeend',`<div class="question-line">
      <label>Prompt<input class="q-prompt" maxlength="512" autocapitalize="off" spellcheck="false"></label>
      <label>Answer<input class="q-answer" maxlength="48" autocapitalize="off" spellcheck="false"></label>
      ${act('removeQuestion',icon('close'),'icon-only','aria-label="Remove question"')}</div>`)
    const row=list.lastElementChild
    row.querySelector('.q-prompt').value=prompt
    row.querySelector('.q-answer').value=answer
    if(focus) row.querySelector('input').focus()
    say('')
  }
  if(recipeDraft) {
    for(const [key,value] of recipeDraft.values) form.elements.namedItem(key).value=value
    for(const row of recipeDraft.questions) addQuestion(row)
    shapeFile=recipeDraft.shapeFile
    form.querySelector('.native-probe-file').open=recipeDraft.open
    recipeDraft=null
  }
  function estimate() {
    try {
      $('#native-estimate').innerHTML=memoryPanel(shapeFile||exampleShape,readRecipe(form),!!shapeFile && shapeFile!==smolShape)
      return true
    } catch(e) {$('#native-estimate').textContent=e.message; return false}
  }
  function display(trace,source) {
    halt()
    Object.assign(state,{trace,source,index:trace.rows.length-1,side:'B',disabled:false,metric:'loss',
      question:trace.questions.length?0:-1})
    if (location.protocol!=='file:') {
      const address={badges:'#badges',scale:'#scale',adapters:'#lora'}[source] ?? ''
      window.history.replaceState(null,'',location.pathname+location.search+address)
    }
    say('')
    draw()
  }
  async function builtIn(source) {
    closeWatch()
    const id=ticket
    halt()
    say('Opening the measured training run…')
    try {
      const response=await asset('./runs/'+source+'.json')
      if (!response.ok) throw Error('Example unavailable. Try again or open a local trace.')
      const trace=parseTrace(await response.text())
      if (id===ticket && root.isConnected) display(trace,source)
    } catch(e) { if(id===ticket) say(e.message,true) }
  }
  async function localFile(file,id,following=false) {
    if(file.size>traceLimit)throw Error('Use a trace under 8 MiB.')
    const incoming=parseTrace(await file.text())
    if (ticket!==id || !root.isConnected) return
    if(following && lastStamp!=null) {
      // A checkpoint record may be extended, never silently replaced.
      const prev=state.trace
      if(JSON.stringify(incoming.config)!==JSON.stringify(prev.config) ||
        JSON.stringify(incoming.questions)!==JSON.stringify(prev.questions) ||
        incoming.baseParameters!==prev.baseParameters || incoming.trainablePerBranch!==prev.trainablePerBranch ||
        incoming.training!==prev.training || incoming.validation!==prev.validation ||
        incoming.labels!==prev.labels || incoming.model!==prev.model || incoming.device!==prev.device ||
        Object.keys(prev.tokens).some(id=>prev.tokens[id]!==incoming.tokens[id]) ||
        JSON.stringify(incoming.base)!==JSON.stringify(prev.base) ||
        incoming.rows.length<prev.rows.length ||
        !prev.rows.every((v,i)=>JSON.stringify(v)===JSON.stringify(incoming.rows[i])))
        throw Error('This looks like a different experiment. Open the file to switch.')
      const live=state.index===prev.rows.length-1
      state.trace=incoming
      if(live) state.index=incoming.rows.length-1
      draw()
    } else display(incoming,'local')
    lastStamp=file.lastModified+':'+file.size
    if(following) {
      const finished=incoming.rows.at(-1).step===incoming.config.steps && incoming.controlStep===incoming.config.steps
      if(finished) {closeWatch();draw()}
      say(finished?'Training complete. The last adapter-off check matched.':'Following local trace.json · updates every two seconds. Use the last sample to follow new steps.')
    } else say('Opened a local trace. A trace contains measurements. Use the checkpoint folder to resume in Python.')
  }
  async function poll(id) {
    if(!root.isConnected || id!==ticket || !handle)return
    try{
      const file=await handle.getFile()
      if(id!==ticket || !root.isConnected)return
      if(file.lastModified+':'+file.size!==lastStamp) await localFile(file,id,true)
      if(id===ticket && handle)watchTimer=setTimeout(()=>poll(id),2000)
    } catch(e) {
      if(id!==ticket)return
      closeWatch()
      draw()
      say('Following stopped. '+e.message+' Open the latest trace manually.',true)
    }
  }
  async function pick() {
    if(handle){closeWatch();draw();say('Following stopped.');return}
    closeWatch()
    const id=ticket
    try {
      const chosen=await window.showOpenFilePicker({multiple:false,types:[{description:'First Weights trace.json',accept:{'application/json':['.json']}}]})
      if(ticket!==id || !root.isConnected)return
      handle=chosen[0]
      await poll(id)
    } catch(e) {if(e.name!=='AbortError')say('Open trace is available if this browser cannot follow local files.',true)}
  }
  root.addEventListener('click',e=>{
    const el=e.target.closest('[data-adapter]')
    if(!el) {
      const plot=e.target.closest('.adapter-lines')
      if(plot && state.trace) {
        halt()
        const rect=plot.getBoundingClientRect()
        const rows=state.trace.rows
        const step=rows.at(-1).step*(e.clientX-rect.left)/rect.width
        state.index=rows.reduce((best,r,i)=>Math.abs(r.step-step)<Math.abs(rows[best].step-step)?i:best,0)
        draw()
      }
      return
    }
    const k=el.dataset.adapter
    if(k==='add') return addQuestion({},true)
    if(k==='removeQuestion'){ el.closest('.question-line').remove();return }
    if(k==='saveQuestions'){
      const rows=questions()
      if(!rows.length || rows.some(r=>!r.prompt || !r.answer))return say('Supply both a prompt and an answer for each question.',true)
      download('probes.json',JSON.stringify(rows,null,2)+'\n')
      say('Downloaded probes.json with the question text. The training recipe stays separate.')
      return
    }
    if(k==='setup' || k==='reuse') {
      if(k==='reuse' && state.source==='badges'){
        for(const [name,value] of Object.entries(state.trace.config)) {
          if(form.elements.namedItem(name)) form.elements.namedItem(name).value=value
        }
        shapeFile=smolShape
      }
      closeWatch()
      halt()
      state.source='setup'
      say('')
      estimate()
      draw()
      return
    }
    if(Object.hasOwn(names,k))return builtIn(k)
    if(k==='follow')return pick()
    if(k==='recipe' && state.trace){
      download('recipe.json',JSON.stringify(state.trace.config,null,2)+'\n')
      say('Downloaded the model settings. This file excludes prompts, answers and weights.')
      return
    }
    if(!state.trace)return
    if(k==='lapse'){
      const event=firstLapse(state.trace)
      if(!event)return
      halt()
      Object.assign(state,{index:Number(el.dataset.sample),metric:'targetP',
        side:event.side,question:event.question,disabled:false})
    }
    if(k==='play') {
      if(state.playing) halt()
      else {
        if(state.index===state.trace.rows.length-1)state.index=0
        state.playing=true
        playbackTimer=setInterval(()=>{
          state.index++
          if(state.index>=state.trace.rows.length-1)halt()
          draw()
        },550)
      }
    }
    if(k==='A'||k==='B'){state.side=k;state.disabled=false}
    if(k==='disable')state.disabled=!state.disabled
    if(k==='loss'||k==='targetP')state.metric=k
    if(k==='question'){
      state.question=Number(el.dataset.question)
      state.metric='targetP'
    }
    if(k==='first'){halt();state.index=state.trace.rows.findIndex(r=>probe(r.A,state.question).top!==probe(r.B,state.question).top)}
    draw()
  })
  root.addEventListener('input',e=>{
    if(e.target.id==='adapter-cursor'){halt();state.index=Number(e.target.value);draw()}
    else if(e.target.closest('#native-recipe'))estimate()
  })
  root.addEventListener('change',async e=>{
    if (!['native-file','native-shape'].includes(e.target.id))return
    const file=e.target.files?.[0]
    if(!file)return
    e.target.value=''
    closeWatch()
    const id=ticket
    try {
      if(e.target.id==='native-file') await localFile(file,id)
      else {
        if(file.size>2**20)throw Error('Use a config.json smaller than 1 MiB.')
        const value=JSON.parse(await file.text())
        readShapeFile(value)
        if(ticket!==id || !root.isConnected)return
        shapeFile=Object.fromEntries([...Object.keys(exampleShape),'head_dim']
          .filter(k=>Object.hasOwn(value,k) && ['number','boolean','string'].includes(typeof value[k]))
          .map(k=>[k,value[k]]))
        estimate()
        say('Read the model dimensions. The recipe contains no file paths.')
      }
    }catch(e){if(ticket===id){draw();say('Could not open this file. '+(e instanceof SyntaxError?'Invalid JSON.':e.message),true)}}
  })
  form.addEventListener('submit',e=>{
    e.preventDefault()
    if(!estimate())return
    download('recipe.json',JSON.stringify(readRecipe(form),null,2)+'\n')
    say('Recipe ready. Use it with the local Python trainer below.')
  })
  builtIn(location.hash==='#scale'?'scale':location.hash==='#lora'?'adapters':'badges')
  return ()=>{
    halt()
    closeWatch()
    recipeDraft={values:[...new FormData(form)].filter(([k])=>Object.hasOwn(defaults,k)),
      shapeFile,questions:questions(),open:form.querySelector('.native-probe-file').open}
  }
}
