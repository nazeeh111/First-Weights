import { channelPanel } from './channel-panel.js'
import { challenge,comparisonPanel } from './challenge.js'
import { localModel } from './decoder-panel.js'
import { Client } from './client.js'
import { asset } from './source.js'
import { activityDeadline } from './deadline.js'
import { download } from './storage.js'
import { publicBase } from './guided.js'
import { esc,icon,button } from './ui.js'
import { designStudio,paintStudio,explainStudio,omissionResult,firstSplit } from './world.js'
import { studioRoute,studioHash,lessonLimit } from '../engine/readout-run.js'
import { requireThat } from '../engine/data.js'

let memory
const special='#studio'

// Cache only in this tab's memory. Navigating back rebuilds the optimizer
// from the same measurements, seed, lesson and reached step.
export function mountStudio(root,notice){
  const requested=studioRoute(location.hash)
  if(!requested&&location.protocol!=='file:')window.history.replaceState(null,'',special)
  const host=document.createElement('div')
  const find=selector=>host.querySelector(selector)
  const cmd=s=>find('[data-studio="'+s+'"]')
  const abort=new AbortController()
  const {signal}=abort
  let paintChannels,leaveFiles, closed=false, serial=0, flow=0, worker, model, source, undo
  let playing=false,timer,settle,locked=false,advancing=false,queued
  let prior=memory?.alternate
  root.replaceChildren(host)
  const focus=selector=>find(selector)?.focus({preventScroll:true})

  function remember(){
    if(!model)return
    memory={source,config:model.config,omit:model.omit,view:{...model.view},
      end:model.trajectory.length-1,alternate:prior,undo}
  }
  function stop(){
    playing=false
    clearTimeout(timer)
    flow++
  }
  function pause(){
    stop()
    if(model&&cmd('go'))paint()
  }
  function fail(error){
    if(closed)return
    stop()
    if(!model||worker?.closed){
      host.innerHTML='<section class="v-failure"><h1>Lesson unavailable</h1><p role="alert"></p>'+
        '<button data-studio="retry" class="primary">Retry</button>'+
        button('lab','Back to the lab','prev','link')+'</section>'
      find('[role=alert]').textContent=error.message
    }else{
      paint()
      const warning=find('#v-warning')
      warning.hidden=false
      warning.textContent=error.message
      warning.scrollIntoView({block:'nearest'})
    }
  }
  async function send(type,options,client=worker){
    const cancel=activityDeadline(()=>client.close('Training stopped responding. Reopen the lesson to recover.'),30000)
    try {return await client.send(type,options)}
    finally {cancel()}
  }
  function paint(){
    if(closed||!model)return
    const summary=paintStudio(host,model,playing,!!undo)
    paintChannels?.()
    const active=playing||advancing
    clearTimeout(settle)
    if(!active)settle=setTimeout(()=>{
      if(closed||playing)return
      const status=find('.v-live')
      if(status&&status.textContent!==summary)status.textContent=summary
    },140)
    remember()
  }
  function refresh(keep){
    const pace=find('#v-pace')?.value
    const setup=find('.v-options')?.open
    const active=keep??(document.activeElement?.dataset.studio?'[data-studio="'+document.activeElement.dataset.studio+'"]':null)
    host.innerHTML=designStudio(model)
    paintChannels=channelPanel(find('#v-channels'),model,options=>send('channels',options),fail,()=>{
      if(playing||advancing)pause()
    })
    if(pace)find('#v-pace').value=pace
    if(setup)find('.v-options').open=true
    if(prior){
      const restore=document.createElement('button')
      restore.type='button'
      restore.className='link'
      restore.dataset.studio='previous'
      restore.textContent='Return to previous lesson'
      find('.v-tools').append(restore)
    }
    paint()
    if(active)focus(active)
  }

  function clearLink(){
    const path=model?.badge?'#studio/lunar/'+model.badge:special
    if(location.protocol!=='file:'&&location.hash!==path)window.history.replaceState(null,'',path)
  }

  async function load(input,keepPrior=false){
    stop()
    const old=memory
    const client=new Client('./readout-worker.js',event=>{
      if(event.type==='fatal'&&worker===client)fail(Error('The local training worker stopped.'))
    })
    try{
      if(!input.source){
        const response=await asset(input.badge?'./runs/lunar.json':'./runs/vela.json',{signal})
        requireThat(response.ok,'The built-in measurements could not be read.')
        const text=await response.text()
        requireThat(text.length<=lessonLimit,'The built-in measurements are too large.')
        input={...input,source:{type:'public',text,badge:input.badge}}
      }
      const {type,text}=input.source
      const init=await send(type,{text,badge:input.source.badge,config:input.config,view:input.view,omit:input.omit},client)
      const updated=type==='open'&&input.config?
        await send('configure',{config:input.config,view:input.view,omit:input.omit},client):init
      if(input.end>=updated.trajectory.length){
        const extra=await send('train',{start:updated.trajectory.length,pass:input.end},client)
        updated.trajectory.push(...extra)
      }
      if(closed)return client.close()
      worker?.close()
      serial++
      worker=client
      source=input.source
      model=updated
      undo=input.undo
      prior=keepPrior&&old?{...old,alternate:null}:input.alternate
      refresh()
    }catch(error){
      client.close()
      throw error
    }
  }

  async function configure(options,keep){
    const before={config:model.config,view:model.view,omit:model.omit,end:model.trajectory.length-1}
    const next=await send('configure',options)
    if(closed)return
    model=next
    undo=before
    if(options.end>=model.trajectory.length){
      const more=await send('train',{start:model.trajectory.length,pass:options.end})
      model.trajectory.push(...more)
    }
    serial++
    clearLink()
    refresh(keep)
  }

  function cleanDetail(){
    serial++
    const reason=find('#v-delta')
    reason.hidden=true
    reason.replaceChildren()
    const panel=find('#v-challenge')
    panel.hidden=true
    panel.replaceChildren()
    find('#v-share').hidden=true
    find('#v-warning').hidden=true
  }

  function schedule(){
    clearTimeout(timer)
    const pace=Number(find('#v-pace').value)
    timer=setTimeout(()=>{if(playing)seek(model.view.pass+1)},105/pace)
  }

  async function seek(pass){
    pass=Math.max(0,Math.min(model.view.steps,pass))
    if(advancing){queued=pass;return}
    const m=model, generation=flow
    advancing=true
    cleanDetail()
    try{
      if(pass>=m.trajectory.length){
        const more=await send('train',{start:m.trajectory.length,pass})
        if(m!==model||closed)return
        m.trajectory.push(...more)
      }
      if(generation===flow)m.view.pass=pass
      if(m.view.pass===m.view.steps)stop()
    }catch(error){fail(error)}
    finally{
      advancing=false
      if(!closed&&m===model&&!worker.closed){
        if(queued!=null){
          const target=queued
          queued=null
          seek(target)
        }else{
          paint()
          if(playing)schedule()
        }
      }
    }
  }

  function choose(set){
    const subject=model.pack.rows[model.view.id].subject
    model.view.id=model.indices[set].find(j=>model.pack.rows[j].subject===subject)
    paint()
  }
  function own(){
    const back=()=>{
      leaveFiles?.()
      leaveFiles=null
      find('.vela').hidden=false
      focus('[data-studio=own]')
      window.scrollTo(0,0)
    }
    const panel=document.createElement('div')
    host.prepend(panel)
    find('.vela').hidden=true
    const unmount=localModel(panel,{back,notify:notice,open:async text=>{
      if(locked||closed)return
      locked=true
      try{
        await load({source:{type:'open',text}},true)
        if(closed)return
        clearLink()
        leaveFiles?.()
        leaveFiles=null
        window.scrollTo(0,0)
        focus('[data-studio=go]')
      }finally{locked=false}
    }})
    leaveFiles=()=>{unmount();panel.remove()}
  }
  function share(){
    requireThat(model.linkable,'Links can only use the built-in lesson.')
    const url=publicBase()+studioHash(model.config,model.view,model.omit,model.badge)
    const panel=find('#v-share')
    panel.innerHTML=`<label>Replay this public lesson at step ${model.view.pass}
      <input readonly id="v-address" value="${esc(url)}"></label>
      <button type="button" data-studio="copy" class="secondary">Copy link</button>`
    panel.hidden=false
    find('#v-address').select()
  }
  async function copy(){
    const field=find('#v-address')
    try{await navigator.clipboard.writeText(field.value);notice('Link copied.')}
    catch{field.select();notice('Copy the selected link.')}
  }
  function play(){
    if(playing)return pause()
    if(model.view.pass===model.view.steps)model.view.pass=0
    playing=true
    paint()
    schedule()
  }

  async function audit(){
    const panel=find('#v-challenge')
    const stamp=serial,pass=model.view.pass
    panel.innerHTML=challenge(pass)
    panel.hidden=false
    panel.focus({preventScroll:true})
    panel.scrollIntoView({block:'start'})
    const rule=find('#v-rule')
    const run=async()=>{
      const value=rule.value
      const scores=find('#v-scores')
      scores.innerHTML='<p role="status">Replaying the matched histories…</p>'
      const response=await asset('./runs/velaextra.json',{signal})
      requireThat(response.ok,'The extra measurements could not be opened.')
      const text=await response.text()
      if(stamp!==serial||closed||value!==rule.value)return
      const models=await send('challenge',{method:value,pass,text})
      if(stamp!==serial||closed||value!==rule.value)return
      comparisonPanel(panel,models)
    }
    rule.onchange=()=>run().catch(fail)
    await run()
  }

  async function operate(el){
    const key=el.dataset.studio
    if(key==='retry')return begin()
    if(!model)return
    if(key==='go')return play()
    pause()
    const {config,view,pack,omit}=model
    const {pass,id,side,steps}=view
    const start={...view,pass:0}
    if(key!=='omit'&&key!=='copy')cleanDetail()
    switch(key){
      case 'challenge':return audit()
      case 'return':return focus('[data-studio=challenge]')
      case 'prev':return seek(pass-1)
      case 'next':return seek(pass+1)
      case 'end':return seek(steps)
      case 'jump':return seek(+el.dataset.step)
      case 'split':return seek(firstSplit(model))
      case 'side':view.side=el.dataset.side;break
      case 'set':case 'test':return choose(el.dataset.set)
      case 'subject':view.id=+el.dataset.id;break
      case 'cycle':{
        const ids=pack.rows.flatMap((r,j)=>r.subject===pack.rows[id].subject?[j]:[])
        view.id=ids[(ids.indexOf(id)+1)%ids.length]
        break
      }
      case 'shuffle':{
        const targets=config.targets.map(j=>(j+1+Math.floor(Math.random()*(pack.labels.length-1)))%pack.labels.length)
        return configure({config:{...config,targets},view:start,omit})
      }
      case 'undo':return undo&&configure(undo,'[data-studio=undo]')
      case 'save':{
        const text=await send('save',view)
        if(!closed)download('first-weights-'+pass+'.lesson.json',text)
        return
      }
      case 'download':{
        const zip=await send('export',view)
        if(!closed)download('first-weights-'+side+'-'+pass+'.zip',zip,'application/zip')
        return
      }
      case 'open':return find('#v-file').click()
      case 'public':await load({},true);clearLink();return
      case 'previous':await load(prior,true);clearLink();return
      case 'share':return share()
      case 'copy':return copy()
      case 'badge':{
        const badge=Number(el.dataset.size)
        if(model.badge===badge)return
        const keep=model.badge?{config,view,omit,end:model.trajectory.length-1,alternate:prior}:{}
        await load({badge,...keep},!model.badge)
        clearLink()
        focus('[data-size="'+badge+'"]')
        return
      }
      case 'own':return own()
      case 'template':{
        const response=await asset('./runs/vela.json',{signal})
        requireThat(response.ok,'Could not load the example lesson.')
        const sample=await response.json()
        const labels=sample.labels.map(v=>v.text)
        const lessons=sample.subjects.map(({name,target},j)=>{
          const item={name,target}
          for(const role of ['teach','test','guard','check']){
            item[role]=sample.rows.filter(r=>r.subject===j&&r.role===role).map(r=>r.prompt)
          }
          return item
        })
        download('vela-template.json',JSON.stringify({name:'Vela',labels,lessons},null,2))
        return
      }
      case 'why':{
        const stamp=serial
        const details=await send('read',view)
        if(closed||stamp!==serial)return
        const panel=find('#v-delta')
        panel.innerHTML=explainStudio(model,details)
        panel.hidden=false
        focus('#v-delta')
        panel.scrollIntoView({block:'start'})
        return
      }
      case 'hide':return focus('[data-studio=why]')
      case 'omit':{
        const stamp=serial, which=+el.dataset.omit
        const result=await send('without',{...view,omit:which})
        if(closed||stamp!==serial)return
        const panel=find('#v-replay')
        panel.innerHTML=omissionResult(model,which,result)
        panel.scrollIntoView({block:'nearest'})
        focus('[data-studio=adopt]')
        return
      }
      case 'adopt':case 'restore':
        await configure({config,view,omit:key==='adopt'?+el.dataset.omit:-1},'[data-studio=go]')
        find('.v-board').scrollIntoView({block:'start'})
        return
    }
    paint()
  }

  async function guard(fn){
    if(locked||closed)return
    try{locked=true;await fn()}
    catch(error){fail(error)}
    finally{locked=false}
  }
  host.addEventListener('click',event=>{
    const el=event.target.closest('[data-studio]')
    if(el)guard(()=>operate(el))
    if(event.target.closest('#v-plot')&&!locked){
      const rect=find('#v-plot').querySelector('svg').getBoundingClientRect()
      stop()
      seek(Math.round((event.clientX-rect.x)/rect.width*model.view.steps))
    }
  },{signal})
  host.addEventListener('input',({target})=>{
    if(!locked&&target.id==='v-scrub'){
      stop()
      seek(Number(target.value))
    }
  },{signal})
  host.addEventListener('change',({target})=>{
    if(!target.matches('#v-file,#v-prompt,[data-lesson]'))return
    guard(async()=>{
      const {view,config,omit}=model
      if(target.id==='v-file'){
        const file=target.files[0]
        target.value=''
        if(!file)return
        pause()
        requireThat(file.size<=lessonLimit,'Choose a lesson under 6 MiB.')
        const text=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer())
        if(closed)return
        await load({source:{type:'open',text}},true)
        clearLink()
        return
      }
      if(target.id==='v-prompt'){
        stop()
        cleanDetail()
        view.id=Number(target.value)
        paint()
      }else if(target.hasAttribute('data-lesson')){
        stop()
        const j=Number(target.dataset.lesson)
        const targets=config.targets.slice()
        targets[j]=Number(target.value)
        const id=model.indices.teach.find(i=>model.pack.rows[i].subject===j)
        await configure({config:{...config,targets},view:{...view,id,pass:0},omit},'[data-lesson="'+j+'"]')
      }
    })
  },{signal})
  host.addEventListener('submit',event=>{
    if(event.target.id!=='v-config')return
    event.preventDefault()
    event.stopPropagation()
    guard(()=>{
      stop()
      const form=new FormData(event.target)
      const config={...model.config}
      for(const key of ['rate','momentum','rank','seed'])config[key]=Number(form.get(key))
      return configure({config,view:{...model.view,steps:Number(form.get('steps')),pass:0},omit:model.omit},'#v-config button')
    })
  },{signal})
  async function begin(){
    host.innerHTML='<h1>Teach a 1.7B model</h1><p role="status">Verifying the local measurements…</p>'
    const linked=requested?.config||requested?.badge
    await load(linked?requested:memory??{},!!linked)
  }
  guard(begin)
  return ()=>{
    closed=true
    leaveFiles?.()
    remember()
    stop()
    abort.abort()
    clearTimeout(settle)
    worker?.close()
  }
}
