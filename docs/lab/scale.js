// Larger models share Build's training examples. The featured comparison is
// a measured public run. Local comparisons open a fresh streaming worker.
import {scaleExample} from '../runs/inbox.js'
import {esc,icon,num,pct,signed,number} from './ui.js'
import {Client} from './client.js'
import {activityDeadline} from './deadline.js'
import {download} from './storage.js'
import {predictedCSV} from '../engine/text-export.js'
import {requireThat} from '../engine/data.js'
import {action,paintFor} from './classifier-view.js'

const pick=(key,label,extra='')=>'<button type="button" class="pick" data-scale="'+key+'" '+extra+'>'+label+'</button>'
const tabs=[['compare','Compare'],['train','Train locally'],['test','Test adapter']]
const help='https://github.com/nazeeh111/First-Weights/blob/main/native/CLASSIFY.md'
function examplePanel(){
  return `<div class="scale-heading spread"><h3>Did the adapters change the answer?</h3>
      <div class="actions" role="group" aria-label="Recorded model size">
        ${pick('size','135M','aria-pressed="true" data-size="0"')}${pick('size','1.7B','aria-pressed="false" data-size="1"')}
      </div></div>
    <label>Recorded message<select id="scale-message">${scaleExample.messages.map((text,j)=>'<option value="'+j+'">'+esc(text)+'</option>').join('')}</select></label>
    <div id="scale-comparison"></div>
    <p class="small">Recorded on the support inbox. Both copies use the same classifier head. Only the learned query and value adapters switch on or off.</p>
    <h3 class="scale-table-title">Four models, one inbox</h3>
    <p>Each model trained on the same 96 examples. A separate 24 messages measure validation accuracy.</p>
    <div class="scale-compare"><table><thead><tr><th scope="col">Model</th><th scope="col">Trained</th><th scope="col">Validation</th></tr></thead>
      <tbody>${scaleExample.rows.map(([name,n,hits],i)=>`<tr>
        <th scope="row">${name}</th><td>${n?num(n):'Counts'}</td>
        <td><span><i style="background:${paintFor(i)};width:${100*hits/24}%"></i></span>${hits}/24</td></tr>`).join('')}</tbody></table></div>
    <p class="small">SmolLM2 keeps the pretrained base frozen. The middle column counts trained parameters. One small split can’t establish a general ranking.</p>
    <a class="link" target="_blank" rel="noopener" href="${scaleExample.url}">Verification run ${icon('external')}</a>`
}

function trainingPanel(meta){
  return `<h3>Train inside attention layers</h3>
    <p>Use the local Python trainer with a frozen SmolLM2 base. It learns a new label head and low-rank updates to queries and values. Training runs on your computer.</p>
    <p>${num(meta.train)} training messages · ${meta.labels.length} labels · ${num(meta.validation)} validation</p>
    <div class="actions">${action('download','Download examples','export','secondary','data-kind="data"')}
      <a class="link" target="_blank" rel="noopener" href="${help}">Install and get weights ${icon('external')}</a></div>
    <p class="small">This JSONL contains all original messages, including test rows. Keep it private.</p>
    <div class="scale-settings">
      <label>Base model<select id="scale-base"><option value="135">SmolLM2-135M</option><option value="1700">SmolLM2-1.7B</option></select></label>
      ${number('scale-epochs','Epochs',3,1,60)}
      ${number('scale-rank','Rank',8,1,64)}
      ${number('scale-layers','Last layers',2,1,30)}
      ${number('scale-batch','Batch',8,1,64)}
      ${number('scale-context','Token limit',64,8,512)}
    </div>
    <p id="scale-memory" class="small"></p>
    <p>Run from the project root. Put the base in <code>./model</code> and your examples next to it. Use a new output directory for every run.</p>
    <pre tabindex="0" id="scale-command"></pre>
    <div class="actions"><button type="button" class="secondary" data-scale="copy">${icon('share')} Copy commands</button>
      <span id="scale-copied" role="status"></span></div>
    <p class="small">The second command packs the best epoch for <strong>Test adapter</strong>. The base stays separate. Keep your epoch folders to resume.</p>`
}

function localPanel(){
  return `<h3>Compare your classifier with its adapters off</h3>
    <p>Choose the original local checkpoint and the <code>.fwsequence.json</code> file made by the Python trainer. The worker reads the weights in chunks. No uploads.</p>
    <label>Base files · config.json, tokenizer.json and model.safetensors
      <input type="file" id="scale-files" accept=".json,.safetensors" multiple></label>
    <label>Trained adapter and head
      <input type="file" id="scale-adapter" accept=".json"></label>
    <label>One message per line<textarea id="scale-input" rows="3" spellcheck="false" autocomplete="off" autocorrect="off" maxlength="38432" placeholder="Enter a short message"></textarea></label>
    <p class="small">Up to 32 short messages. For 1.7B start with one. Large batches can exceed the local compute budget.</p>
    <div class="actions scale-check">
      <button type="button" class="primary" data-scale="check">Check inputs</button>
      <button type="button" class="primary" data-scale="run" hidden>${icon('play')} Run both</button>
      <button type="button" class="secondary" data-scale="stop" hidden>Stop</button>
      <button type="button" class="secondary" data-scale="csv" hidden>${icon('export')} Save scores</button>
    </div>
    <progress id="scale-progress" aria-label="Local decoder" hidden></progress>
    <p id="scale-state" role="status" aria-atomic="true"></p>
    <div id="scale-results"></div>`
}
export function scalePanel(meta){
  return `<div id="scale">
    <div class="scale-tabs" role="group" aria-label="Larger classifiers">
      ${tabs.map(([id,label])=>pick('section',label,'data-part="'+id+'" aria-controls="scale-'+id+'" aria-pressed="'+(id==='compare')+'"')).join('')}
    </div>
    <section id="scale-compare">${examplePanel()}</section>
    <section id="scale-train" hidden>${trainingPanel(meta)}</section>
    <section id="scale-test" hidden>${localPanel()}</section>
  </div>`
}

export function comparison(labels,on,off,epoch){
  const delta=100*(on.probabilities[on.top]-off.probabilities[on.top])
  return `<div class="scale-pair">
    ${[[off,'Adapters off'],[on,'Adapters on']].map(([p,title])=>`<div>
      <span>${title}</span>
      <strong style="color:${paintFor(p.top)}"><bdi>${esc(labels[p.top])}</bdi> ${pct(p.probabilities[p.top])}</strong>
      <div class="scale-distribution" role="img" aria-label="${esc(title+' · '+labels.map((n,i)=>n+' '+pct(p.probabilities[i])).join(', '))}">
        ${p.probabilities.map((prob,i)=>'<i title="'+esc(labels[i])+' · '+pct(prob)+'" style="background:'+paintFor(i)+';flex:'+prob+'"></i>').join('')}
      </div>
    </div>`).join('')}
  </div>
  <p class="scale-delta">Epoch ${epoch} · <bdi>${esc(labels[on.top])}</bdi> ${delta===0?'has the same score.':'moves from '+pct(off.probabilities[on.top])+' to '+pct(on.probabilities[on.top])+' ('+signed(delta,1)+' points).'}</p>
  <details><summary>All label scores</summary>
    <table><thead><tr><th scope="col">Label</th><th scope="col">Off</th><th scope="col">On</th><th scope="col">Δ points</th></tr></thead>
    <tbody>${labels.map((name,i)=>'<tr><th scope="row"><bdi>'+esc(name)+'</bdi></th><td>'+pct(off.probabilities[i])+'</td><td>'+pct(on.probabilities[i])+'</td><td>'+signed(100*(on.probabilities[i]-off.probabilities[i]),2)+'</td></tr>').join('')}</tbody></table>
  </details>`
}

export function setupScale(root){
  const find=s=>root.querySelector(s)
  const ctl=id=>find('[data-scale="'+id+'"]')
  const state=find('#scale-state'),bar=find('#scale-progress')
  const fields=['#scale-files','#scale-adapter','#scale-input'].map(find)
  const status=find('#scale-results')
  let worker=null,stopTimer=null,ticket=0,model=0,lines=[],csv=''
  function preview(){
    const selection=scaleExample.models[model]
    const {on,off}=selection.rows[Number(find('#scale-message').value)]
    find('#scale-comparison').innerHTML=comparison(scaleExample.labels,on,off,selection.epoch)
  }
  function command(){
    const big=find('#scale-base').value==='1700'
    const names=['rank','layers','context','batch','epochs']
    const options=names.map(name=>find('[name="scale-'+name+'"]'))
    const plan=find('#scale-command')
    find('#scale-copied').textContent=''
    options[1].max=big?'24':'30'
    const can=options.every(node=>node.validity.valid&&node.value&&Number.isInteger(node.valueAsNumber))
    ctl('copy').disabled=!can
    const text=find('#scale-memory')
    text.textContent=(big?'1.7B · about 6.8 GB':'135M · about 0.54 GB')+' for weights at FP32, plus activations and training state. Use smaller batches if memory runs low.'
    if(!can){plan.textContent='Check the numeric settings.';return}
    const args=options.map((node,i)=>'--'+names[i]+' '+node.valueAsNumber).join(' ')
    plan.textContent='python -m native.classify train --base ./model --data training.examples.jsonl --out work/router '+args+
      '\npython -m native.classify export --base ./model --model work/router --out work/router.fwsequence.json'
  }
  function stop(message=''){
    ticket++
    stopTimer?.()
    worker?.close()
    worker=null
    for(const node of fields)node.disabled=false
    ctl('check').hidden=false
    ctl('run').hidden=true
    ctl('stop').hidden=true
    bar.hidden=true
    if(message)state.textContent=message
  }
  function clear(){
    stop()
    lines=[]
    csv=''
    ctl('csv').hidden=true
    state.textContent=''
    status.replaceChildren()
  }
  function show(report){
    const {labels,on,off,cut,epoch}=report
    const rows=[]
    status.innerHTML=lines.map((text,i)=>{
      const score=on[i].probabilities[on[i].top]
      const reason=cut[i]?'Input truncated':score<.65?'Below threshold':''
      rows.push({text,label:labels[on[i].top],score,reason,review:!!reason})
      return '<section class="scale-outcome"><h4><bdi>'+esc(text)+'</bdi></h4>'+
        (reason?'<p class="small">Review · '+reason+'</p>':'')+comparison(labels,on[i],off[i],epoch)+'</section>'
    }).join('')
    csv=predictedCSV(rows)
    ctl('csv').hidden=false
  }
  async function run(checking){
    if(checking)clear()
    const id=++ticket
    try{
      for(const node of fields)node.disabled=true
      ctl('check').hidden=true
      ctl('run').hidden=true
      ctl('stop').hidden=false
      if(checking){
        lines=fields[2].value.split(/\r?\n/).map(v=>v.trim()).filter(Boolean)
        const base=[...fields[0].files]
        const files={config:base.find(f=>f.name==='config.json'),tokenizer:base.find(f=>f.name==='tokenizer.json'),
          weights:base.find(f=>f.name==='model.safetensors'),adapter:fields[1].files[0]}
        requireThat(base.length===3&&Object.values(files).every(Boolean),'Select all three named base files and one adapter.')
        requireThat(lines.length>0,'Enter at least one message.')
        state.textContent='Checking checkpoint and input lengths…'
        worker=new Client('./decoder-worker.js',data=>{
          if(data.type!=='progress')return
          stopTimer?.()
          stopTimer=timeout()
          bar.hidden=false
          bar.max=data.total
          bar.value=data.value
          state.textContent=data.title
        })
        stopTimer=timeout()
        const info=await worker.send('sequence',{files,messages:lines})
        if(ticket!==id)return
        stopTimer()
        state.textContent=num(info.params)+' parameters · rank '+info.rank+' · '+info.layers+' adapted layers · '+
          info.labels.length+' labels · '+info.positions+' token positions.'+(info.cut.some(Boolean)?' Long inputs will be truncated.':'')
        ctl('run').hidden=false
        ctl('stop').hidden=true
        for(const node of fields)node.disabled=false
        ctl('run').focus()
        return
      }
      requireThat(worker,'Check inputs again.')
      stopTimer=timeout()
      const result=await worker.send('compare')
      if(ticket!==id)return
      show(result)
      stop('Comparison ready · '+lines.length+' scored. Saved scores include the original text and predictions with adapters on.')
    }catch(error){
      if(ticket===id)stop(error.message)
    }
  }
  function timeout(){
    return activityDeadline(()=>stop('The decoder stopped responding. Try fewer messages or a smaller model.'),120000)
  }
  function input({target}){
    if(fields.includes(target))clear()
    if(target.id==='scale-message')preview()
    if(target.closest('#scale-train'))command()
  }
  const controller=new AbortController()
  const {signal}=controller
  root.addEventListener('input',input,{signal})
  root.addEventListener('change',input,{signal})
  root.addEventListener('click',async event=>{
    const button=event.target.closest('[data-scale]')
    if(!button)return
    const {scale,part,size}=button.dataset
    if(scale==='section'){
      if(part!=='test'&&worker)clear()
      for(const [name] of tabs)find('#scale-'+name).hidden=name!==part
      for(const el of root.querySelectorAll('[data-part]'))el.setAttribute('aria-pressed',String(el===button))
    }
    if(scale==='size'){
      model=Number(size)
      for(const el of root.querySelectorAll('[data-size]'))el.setAttribute('aria-pressed',String(el===button))
      preview()
    }
    if(scale==='check'||scale==='run')await run(scale==='check')
    if(scale==='stop')stop('Stopped. No files were changed.')
    if(scale==='csv')download('predictions.csv',csv,'text/csv')
    if(scale==='copy'){
      try{await navigator.clipboard.writeText(find('#scale-command').textContent);find('#scale-copied').textContent='Copied'}
      catch{find('#scale-copied').textContent='Select the commands above and copy.'}
    }
  },{signal})
  preview()
  command()
  return ()=>{controller.abort();stop()}
}
