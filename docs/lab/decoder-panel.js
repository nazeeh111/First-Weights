import { Client } from './client.js'
import { activityDeadline } from './deadline.js'
import { icon,esc,fmt,num,field,select } from './ui.js'
import { download } from './storage.js'
import { requireThat } from '../engine/data.js'

const starter=[
  {name:'Moon',target:2,teach:'The moon badge is',test:'At gate 12 the moon badge is',guard:'The color of the moon is',check:'Moonlight looks'},
  {name:'Sun',target:0,teach:'The sun badge is',test:'At gate 12 the sun badge is',guard:'The color of the sun is',check:'Sunlight looks'}
]
const roles={teach:'Practice',test:'Try another phrasing',guard:'Keep this prediction',check:'Check another phrasing'}
const subjects=(row,n)=>`<fieldset class="file-subject"><legend>Subject ${n}</legend>
<div class="lesson-grid">
  ${field('name','Name',row.name,'required maxlength="32" autocomplete="off"')}
  ${field('word','Teach this word',['blue','red','green','white'][row.target]??'','required maxlength="47" autocomplete="off"')}
  ${Object.entries(roles).map(([key,label])=>field(key,label,row[key]??'','required maxlength="512" autocomplete="off"')).join('')}
</div></fieldset>`

function form(){
  return `<section id="decoder-panel" aria-labelledby="decoder-title" tabindex="-1">
    <div class="spread"><h2 id="decoder-title">Use a local checkpoint</h2>
      <button data-decoder="close" type="button" class="secondary">${icon('close')} Back</button>
    </div>
    <p>Run the model on your own prompts, then train two output adapters. Files stay on this device. You can stop the forward pass at any time.</p>
    <form id="decoder-form">
      <div class="model-files">
        <div>
          <label for="decoder-files">Select three local files together</label>
          <input id="decoder-files" required type="file" accept=".json,.safetensors" multiple>
          <p class="small" id="decoder-selected">config.json · tokenizer.json · model.safetensors</p>
        </div>
        <div>
          <h3>Compatible weights</h3>
          <p>Start with the ${modelLink('135M')} base. Also supports ${modelLink('1.7B')}. Use one unquantized safetensors file up to 4 GiB. The first pass can take several minutes on CPU.</p>
          <p class="small">Model links open Hugging Face. No model is downloaded by this lab.</p>
        </div>
      </div>
      <div class="spread">
        <h3>Design a lesson</h3>
        ${select('entry','<span class="sr-only">Lesson source</span>',[['edit','Edit two facts'],['file','Use lesson JSON']],'edit','id="decoder-mode"')}
      </div>
      <div id="decoder-questions">
        <p>Give two badges a color or invent your own rule. Each answer needs one token. The editor puts a space before it. Keep practice and test prompts distinct.</p>
        <div class="model-examples">${starter.map((row,i)=>subjects(row,i+1)).join('')}</div>
        <label>Name your lesson<input name="title" required value="Lunar badges" maxlength="48" autocomplete="off"></label>
      </div>
      <div id="decoder-import" hidden>
        <label>Lesson JSON
          <input type="file" disabled id="decoder-lesson" accept=".json,application/json"></label>
        <p>Use the template for up to 12 subjects and 64 prompts. Each label includes any leading space.</p>
        <button type="button" data-studio="template" class="link">${icon('export')} Get template</button>
      </div>
      <div class="actions">
        <button type="submit" class="primary" id="decoder-check">Check model &amp; prompts</button>
        <button type="button" data-decoder="save" class="secondary">Save lesson design</button>
      </div>
    </form>
    <div id="decoder-alert" role="alert" hidden></div>
    <div id="decoder-review" hidden>
      <div id="decoder-ready" tabindex="-1"></div>
      <button type="button" class="primary" data-decoder="run">${icon('play')} Run model</button>
      <button type="button" class="secondary" data-decoder="cancel">Cancel</button>
    </div>
    <div class="decoder-activity" hidden>
      <div role="status" id="decoder-status"></div><progress aria-label="Measuring local model"></progress>
      <div id="decoder-layers" hidden>
        <h3>Inside the decoder</h3>
        <p id="decoder-trace-prompt"></p>
        <canvas role="img" aria-label="First channels in the last token after each completed layer" width="64" height="32"></canvas>
        <p class="small">Each row is one completed layer. Teal means positive and orange means negative. Brightness reaches its limit at twice the row’s root mean square.</p>
        <div class="channel-tools">
          <label>Layer<input type="number" min="1" max="1" value="1" id="decoder-layer"></label>
          <label>Channel<input type="number" min="1" max="1" value="1" id="decoder-channel"></label>
          <output id="decoder-value"></output>
        </div>
      </div>
    </div>
    <div id="decoder-finish" hidden>
      <p>Measurements ready. Training will reuse these exact activations. A feature file includes your prompts. Keep it private.</p>
      <div class="actions">
        <button class="primary" type="button" data-decoder="use">Train on these prompts ${icon('arrow')}</button>
        <button class="secondary" type="button" data-decoder="download">Save features</button>
      </div>
    </div>
    <details><summary>Other local models</summary>
    <p>Use the Python feature builder with a trusted local decoder that has a linear output layer. Return to the lab and choose Open to use its file.</p>
    <pre>python -m native.features --base ./model --lesson native/vela.json --out work/mine.json</pre>
    <a href="https://github.com/nazeeh111/First-Weights/tree/main/native" rel="noopener" target="_blank">Local trainer instructions ${icon('external')}</a>
    </details>
  </section>`
}

function modelLink(size){
  return `<a href="https://huggingface.co/HuggingFaceTB/SmolLM2-${size}/tree/main" target="_blank" rel="noopener noreferrer">SmolLM2-${size} ${icon('external')}</a>`
}

async function lesson(root){
  if(root.querySelector('#decoder-mode').value==='file'){
    const file=root.querySelector('#decoder-lesson').files[0]
    requireThat(file?.size>0&&file.size<=128*1024,'Use a JSON lesson plan up to 128 KiB.')
    try{return JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer()))}
    catch{throw Error('Use valid UTF-8 JSON for the lesson.')}
  }
  const labels=[' blue',' red',' green',' white']
  const name=root.querySelector('[name=title]').value.trim()
  const lessons=[...root.querySelectorAll('.file-subject')].map(field=>{
    const read=key=>field.querySelector('[name='+key+']').value.trim()
    const answer=' '+read('word')
    requireThat(answer.trim(),'Choose an answer word for each subject.')
    if(!labels.includes(answer))labels.push(answer)
    const item={name:read('name'),target:labels.indexOf(answer)}
    for(const key of Object.keys(roles))item[key]=[read(key)]
    return item
  })
  return {name,labels,lessons}
}

function showTrace(panel,samples){
  const get=id=>panel.querySelector('#decoder-'+id)
  const canvas=panel.querySelector('canvas'),ctx=canvas.getContext('2d')
  const count=samples.length,n=samples[0].length,width=Math.min(64,n)
  get('layers').hidden=false
  get('layer').max=count
  get('layer').value=count
  get('channel').max=n
  canvas.width=width
  canvas.height=count
  if(ctx)for(let y=0;y<count;y++){
    const v=samples[y]
    const rms=Math.sqrt(v.reduce((s,x)=>s+x*x,0)/n)
    for(let x=0;x<width;x++){
      const k=Math.min(1,Math.abs(v[x])/(2*rms||1))
      const color=v[x]<0?[255,152,103]:[101,234,203]
      ctx.fillStyle='rgb('+color.map(c=>Math.round(27+(c-27)*k)).join(',')+')'
      ctx.fillRect(x,y,1,1)
    }
  }
  canvas.setAttribute('aria-label','Last token of the first practice prompt. '+count+' layers and '+width+' channels shown. Use Layer and Channel to read any exact value.')
}

export function localModel(panel,{back,open,notify}){
  const cancelEvents=new AbortController()
  const {signal}=cancelEvents
  let job,pack,samples=[],watch,revision=0,closed=false
  panel.innerHTML=form()
  const get=id=>panel.querySelector('#decoder-'+id)
  const action=key=>panel.querySelector('[data-decoder="'+key+'"]')
  const editor=get('form')
  const activity=panel.querySelector('.decoder-activity')
  const hide=id=>get(id).hidden=true
  const show=id=>get(id).hidden=false
  const announce=msg=>{
    get('status').textContent=msg
    activity.hidden=false
  }
  function cleanup(){
    watch?.()
    job?.close()
    job=null
    revision++
  }
  function reset(){
    cleanup()
    pack=null
    samples=[]
    editor.inert=false
    activity.hidden=true
    for(const id of ['review','finish','layers','alert'])hide(id)
    action('run').hidden=false
  }
  function error(err){
    if(closed)return
    reset()
    get('alert').textContent=err.message
    show('alert')
    get('alert').scrollIntoView({block:'nearest'})
    get('check').focus({preventScroll:true})
  }
  function updateValue(){
    const layer=get('layer').valueAsNumber,channel=get('channel').valueAsNumber
    const value=samples[layer-1]?.[channel-1]
    get('value').textContent=value==null?'Choose a channel and layer.':String(value)
  }
  function heartbeat(){
    watch?.()
    watch=activityDeadline(()=>error(Error('No progress for three minutes. Try fewer or shorter prompts.')),180000)
  }
  function events(e){
    if(closed)return
    if(e.type==='fatal')return error(Error('Could not run this checkpoint. Try a smaller one or use the Python builder.'))
    if(e.type==='progress'){
      heartbeat()
      const bar=activity.querySelector('progress')
      bar.max=e.total
      bar.value=e.value
      announce(e.title)
    }
    if(e.type==='sample'){
      samples.push(e.sample)
      showTrace(panel,samples)
      updateValue()
    }
  }
  function inputs(){
    const raw=[...get('files').files]
    requireThat(raw.length===3,'Choose config.json, tokenizer.json and model.safetensors from one local model.')
    const byName=name=>raw.find(f=>f.name===name)
    const files={config:byName('config.json'),tokenizer:byName('tokenizer.json'),weights:byName('model.safetensors')}
    requireThat(Object.values(files).every(Boolean),'Use the three original filenames for one checkpoint.')
    return files
  }
  async function plan(){
    reset()
    const files=inputs()
    const ticket=revision
    editor.inert=true
    show('review')
    action('run').hidden=true
    get('ready').textContent='Checking the vocabulary and tensor shapes…'
    action('cancel').focus()
    try{
      const design=await lesson(panel)
      if(closed||revision!==ticket)return
      job=new Client('./decoder-worker.js',events)
      heartbeat()
      const checked=await job.send('plan',{files,lesson:design})
      if(closed||revision!==ticket)return
      watch()
      const {parameters,prompts,positions,shape,work}=checked
      const title=num(parameters)+' frozen weights · '+shape.depth+' layers · '+num(shape.width)+' channels'
      get('trace-prompt').textContent='Final token after “'+design.lessons[0].teach[0]+'”'
      get('ready').innerHTML=`<h3>${title}</h3><p>${prompts} prompts share ${positions} token positions. About ${fmt(work/1e9,2)} billion matrix multiply-adds on this CPU.
        This reads the full checkpoint in small pieces. Leave the files unchanged until it finishes.</p>
        <p>Answer tokens ${design.labels.map((word,i)=>'<code>'+esc(word)+' · '+checked.tokens[i]+'</code>').join(', ')}</p>`
      action('run').hidden=false
      action('run').focus()
    }catch(err){
      if(revision===ticket)error(err)
    }
  }
  async function measure(){
    const ticket=revision
    action('run').hidden=true
    action('cancel').focus()
    get('ready').hidden=true
    announce('Reading model layers on this device…')
    heartbeat()
    try{
      const result=await job.send('measure')
      if(closed||revision!==ticket)return
      cleanup()
      pack=result
      hide('review')
      show('finish')
      editor.inert=false
      action('use').focus()
    }catch(err){
      if(revision===ticket)error(err)
    }
  }

  editor.addEventListener('submit',event=>{
    event.preventDefault()
    event.stopPropagation()
    show('ready')
    plan().catch(error)
  },{signal})
  editor.addEventListener('input',()=>{
    if(job||pack)reset()
  },{signal})
  editor.addEventListener('change',({target})=>{
    if(target.id==='decoder-mode'){
      const file=target.value==='file'
      get('import').hidden=!file
      get('questions').hidden=file
      get('lesson').disabled=!file
      get('lesson').required=file
      for(const input of get('questions').querySelectorAll('input'))input.disabled=file
    }
    if(target.id==='decoder-files'){
      const files=[...target.files]
      get('selected').textContent=files.length+' files selected · '+fmt(files.reduce((s,x)=>s+x.size,0)/1024**2,1)+' MiB'
    }
  },{signal})
  get('channel').addEventListener('input',updateValue,{signal})
  get('layer').addEventListener('input',updateValue,{signal})
  panel.addEventListener('click',event=>{
    const key=event.target.closest('[data-decoder]')?.dataset.decoder
    if(!key)return
    const handle=async()=>{
      if(key==='close')back()
      if(key==='save'){
        const plan=await lesson(panel)
        download('my-lesson.json',JSON.stringify(plan,null,2))
      }
      if(key==='cancel'){
        reset()
        get('check').focus()
        notify('Stopped. Your earlier experiment is unchanged.')
      }
      if(key==='run')await measure()
      if(key==='download'&&pack)download('local-features.json',pack)
      if(key==='use'&&pack){
        action('use').disabled=true
        try{await open(pack)}
        finally{if(!closed)action('use').disabled=false}
      }
    }
    handle().catch(error)
  },{signal})
  get('panel').focus({preventScroll:true})
  get('panel').scrollIntoView({block:'start'})
  return ()=>{
    closed=true
    cleanup()
    cancelEvents.abort()
    panel.replaceChildren()
  }
}
