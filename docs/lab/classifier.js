import {inboxAddress} from './inbox-history.js'
import {recordedPanel,mountReplay,bindComparison} from './inbox-replay.js'
import {initialEpoch,traceSheet,traceWaiting} from './label-trace.js'
import {scalePanel,setupScale} from './scale.js'
import {Client} from './client.js'
import {download} from './storage.js'
import {activityDeadline} from './deadline.js'
import {render} from './render.js'
import {esc,pct,fmt,num,icon} from './ui.js'
import {inboxCSV,inboxProbe} from './text-sample.js'
import {modelShell,action,datasetCard,description,prediction,progressChart,compareTable,scoreChanges,short} from './classifier-view.js'
import {shell,modelExports,settingsPanel,dataEditor,batchPanel,reviewPanel,rowsPanel,forkPanel} from './classifier-dialog.js'
import {defaultClassifier} from '../engine/text-trainer.js'
import {datasetJSONL,datasetLimit} from '../engine/text-data.js'
import {projectLimit} from '../engine/text-project.js'
import {requireThat} from '../engine/data.js'

let resident
const examples=[inboxProbe,'My order is a week late','The reset link expired','I got a damaged item and want a replacement','I am just looking around']
const types={
  app:['text-classifier.html','text/html'],module:['classifier.predict.mjs','text/javascript'],
  model:['classifier.fwmodel.json'],project:['classifier.fwproject.json'],metrics:['classifier-metrics.csv','text/csv'],
  data:['training.examples.jsonl','application/x-ndjson']
}

async function readText(file,limit){
  requireThat(file?.size>0&&file.size<=limit,'Choose a nonempty UTF-8 file up to '+(limit/1048576)+' MiB.')
  try{return new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer())}
  catch{throw Error('Cannot read this file. Try a UTF-8 text export.')}
}

function createBuilder(){
  const host=document.createElement('div')
  host.className='model-builder'
  host.innerHTML=modelShell()
  const get=s=>host.querySelector(s),cmd=id=>get('[data-build="'+id+'"]')
  const prompt=get('#model-message'),dialog=get('#model-dialog')
  const live=get('#model-live'),alert=get('#model-alert')
  let client,meta,state,training=false,fast=false,stop=false,locking=false,active=true
  let playId=0,playTimer,replaying=false
  let timer,probeTimer,position=null,example=0,metric='message',sample=true,backend='cpu'
  let revision=0,probeId=0,threshold=.65,reviewLabel='',testUsed=false,job=0
  let traceReport,tracing=false,leaveTrace
  let lastRows=[],filter={},batchCSV='',attempt,leaveScale,leaveReplay
  function announce(text){live.textContent=text}
  function showProblem(error){
    const target=dialog.open?get('#dialog-problem'):alert
    target.textContent=error.message
    target.hidden=false
    target.scrollIntoView({block:'nearest'})
  }
  function close(){
    if(tracing&&client&&!client.closed)client.send('cancelTrace').catch(()=>{})
    tracing=false
    traceReport=null
    leaveTrace?.()
    leaveTrace=null
    if((leaveScale||leaveReplay)&&(location.hash==='#build/scale'||inboxAddress(location.hash))&&location.protocol!=='file:')window.history.replaceState(null,'','#build')
    leaveReplay?.()
    leaveReplay=null
    leaveScale?.()
    leaveScale=null
    if(dialog.open)dialog.close()
    dialog.replaceChildren()
    lastRows=[]
    job++
    batchCSV=''
  }
  function open(title,html,initial){
    job++
    leaveTrace?.()
    leaveTrace=null
    dialog.innerHTML=shell(title,html)
    if(!dialog.open)dialog.showModal()
    dialog.scrollTop=0
    const focus=initial&&get(initial)
    if(focus)focus.focus({preventScroll:true})
    else cmd('close').focus({preventScroll:true})
  }
  function recover(message){
    training=false
    playId++
    replaying=false
    clearTimeout(playTimer)
    locking=false
    clearTimeout(timer)
    revision++
    close()
    get('.model-grid').hidden=true
    for(const name of ['save','export'])cmd(name).disabled=true
    cmd('open').disabled=false
    const target=get('#model-loading')
    target.hidden=false
    target.innerHTML='<h2>Training stopped</h2><p>'+esc(message)+'</p>'+
      action('retry','Retry on CPU','undo','secondary')+action('sample','Start with the example','','link')
  }
  function makeClient(){
    const instance=new Client('./text-worker.js',event=>{
      if(event.type==='tracing'&&tracing&&client===instance&&dialog.open&&get('#label-progress')){
        get('#label-phase').textContent=(event.phase==='scan'?'Replaying updates':'Testing labels')+' · '+event.value+' of '+event.total
        get('#label-progress').max=event.total
        get('#label-progress').value=event.value
      }
      if(event.type==='fatal'&&client===instance)recover('The worker closed. Reopen a project to recover saved weights or restart from the last input.')
    })
    return instance
  }
  async function send(type,opts={},dest=client){
    const cancel=activityDeadline(()=>dest.close('Training took too long. Try fewer examples, a shorter context or a smaller model.'),60000)
    try{return await dest.send(type,opts)}
    finally{cancel()}
  }
  function pending(){
    const busy=locking||training
    for(const key of ['open','data','edit','rows','settings','restart','native'])cmd(key).disabled=busy
    cmd('save').disabled=busy||!state
    if(!state)return
    const ready=state.index>0||state.algorithm==='bayes'
    for(const key of ['batch','export'])cmd(key).disabled=busy||!ready
    cmd('export').className=state.done&&!busy?'primary':'secondary'
    cmd('fork').disabled=busy||!state.done||!!meta.treatment
    cmd('original').hidden=!meta.treatment
    cmd('original').disabled=busy
    cmd('why').disabled=busy||!state.answer.used
    cmd('trace').hidden=!state.done||state.algorithm!=='transformer'||!!meta.treatment
    cmd('trace').disabled=busy||!state.answer.used
    cmd('recorded').hidden=!sample||!!state.step||training||state.algorithm!=='transformer'
    cmd('test').disabled=busy||!state.done||!meta.test
    cmd('test').textContent=testUsed?'Review test':'Final test'
    cmd('validation').disabled=busy
    cmd('example').disabled=!sample
    cmd('example').hidden=!sample
    for(const el of host.querySelectorAll('[data-build=event]'))el.disabled=busy
    cmd('train').disabled=locking||stop
    cmd('train').hidden=state.done&&!training
    cmd('restart').hidden=!state.done||training
    cmd('replay').hidden=!state.done||training
    cmd('replay').disabled=locking
    cmd('replay').dataset.playing=String(replaying)
    const label=replaying?'Pause replay':state.algorithm==='bayes'?'Replay transformer':'Replay learning'
    if(cmd('replay').textContent!==label)cmd('replay').innerHTML=icon(replaying?'pause':'play')+label
    cmd('step').disabled=locking||stop
    cmd('step').hidden=state.done
    cmd('step').textContent=training?(fast?'Training fast':'Finish faster'):'One epoch'
    get('#model-time').disabled=busy||!state.trained||state.algorithm==='bayes'
    cmd('best').disabled=busy||!state.trained||state.algorithm==='bayes'
    for(const node of host.querySelectorAll('[data-build="algorithm"]'))node.disabled=busy
  }
  function paintProbe(){
    render(get('#model-result'),prediction(meta,state,position))
    const point=position==null?null:state.prefixes[position]
    const a=point?{...point,label:meta.labels[point.top],score:point.probabilities[point.top]}:state.answer
    const caution=!a.used?'No known words':a.truncated?'Input truncated':
      a.matched*2<a.words?'Too few known words':reviewLabel===a.label?'Review label':a.score<threshold?'Low score':''
    const detail=point?' · Through word '+point.length:''
    get('#model-caveat').textContent=a.words?a.matched+' of '+a.words+' words recognized'+
      (caution?' · Review: '+caution:'')+detail:''
    const why=point?'Explain full message':'Why this label?'
    if(cmd('why').textContent!==why)cmd('why').innerHTML=icon('target')+why
    cmd('why').disabled=training||locking||!state.answer.used
  }
  function paint(){
    if(!state)return
    const s=state
    const stopped=stop&&training
    const button=cmd('train')
    const was=button.textContent
    const text=stopped?'Pausing…':training?'Pause':s.step?'Resume training':'Train model'
    if(was!==text)button.innerHTML=icon(training?'pause':'play')+text
    render(get('#model-description'),description(meta,s.step?s.backend:backend))
    get('#model-phase').textContent=num(s.step)+' / '+num(meta.steps)+' updates'
    const bar=get('progress')
    bar.max=meta.steps
    bar.value=replaying?s.orderStep:s.step
    if(replaying)get('#model-phase').textContent='Step '+s.orderStep
    const msg=get('#model-notice')
    msg.textContent=replaying?'Replay · epoch '+s.index+' of '+s.trained+'. Weights are unchanged.':s.warning||(s.done?'Training complete. Best validation loss at epoch '+s.best+'.':
      training?'Learning from training rows only.':s.batch?'Paused inside epoch '+(s.trained+1)+'. Showing the last completed epoch.':
        s.step?'Paused at epoch '+s.trained+'.':'Runs on this device. No model download.')
    paintProbe()
    const mode=s.algorithm==='bayes'&&metric==='message'?'accuracy':metric
    render(get('#model-curve'),progressChart(meta,{...s,pending:training},mode))
    for(const key of ['message','accuracy','loss'])cmd(key).setAttribute('aria-pressed',String(mode===key))
    cmd('message').disabled=s.algorithm==='bayes'
    const seek=get('#model-time')
    seek.max=s.available.length-1
    seek.value=Math.max(0,s.available.indexOf(s.index))
    const label='Epoch '+s.index+' / '+meta.settings.epochs
    get('#model-epoch').textContent=label
    seek.setAttribute('aria-valuetext',label)
    render(get('#model-table'),compareTable(s))
    get('#model-report-note').textContent='Select a predictor to use it. The word model is Naive Bayes, fitted from the same training data. '+
      (s.algorithm==='bayes'?'The curve tracks the transformer. ':'')+
      (testUsed?'Your test set has been viewed.':meta.test?'The final test stays separate from validation.':'No test split. Import more examples for a separate final check.')
    render(get('#model-reference'),s.original?
      '<p>Original at epoch '+s.index+' · '+s.original.correct+'/'+meta.validation+' correct · loss '+fmt(s.original.loss)+
      (s.reference?' · '+esc(s.reference.label)+' '+pct(s.reference.score)+' on this message':'')+'</p>':'')
    pending()
  }
  async function prepare(input,defaults={}){
    const next=makeClient()
    const isDemo=input.rows===inboxCSV
    const message=defaults.prompt??(isDemo?examples[0]:'')
    const ticket=++revision
    announce('Preparing data.')
    try{
      const result=await send('prepare',{...input,prompt:message,testUsed:defaults.testUsed},next)
      if(ticket!==revision){next.close();return}
      clearTimeout(probeTimer)
      probeId++
      client?.close()
      client=next
      attempt=input
      state=result.snapshot
      meta=result.meta
      sample=isDemo
      backend=defaults.backend??'cpu'
      reviewLabel=meta.reviewLabel
      threshold=meta.threshold
      testUsed=meta.testUsed||!!defaults.testUsed
      prompt.value=message
      example=0
      position=null
      close()
      render(get('#model-dataset'),datasetCard(meta,sample))
      cmd('setup').innerHTML=icon('down')+(sample?'Support inbox':'My data')+' · '+num(meta.rows)
      cmd('setup').setAttribute('aria-expanded','false')
      get('#model-loading').hidden=true
      get('.model-grid').hidden=false
      // Commit a complete UI snapshot in the same turn. Leave private
      // training examples out of the placeholder, including on restoration.
      prompt.placeholder='Try a new message'
      alert.hidden=true
      paint()
      announce('Ready. '+meta.train+' examples for training, '+meta.validation+' for validation and '+meta.test+' for testing.')
    }catch(e){
      next.close()
      if(!client||client.closed)recover(e.message)
      else throw e
    }
  }
  async function inspect(epoch=state.index,algorithm=state.algorithm){
    if(training||!state||!client||client.closed)return
    const ticket=++probeId,source=client
    const result=await send('inspect',{text:prompt.value,epoch,algorithm})
    if(ticket!==probeId||source!==client||training)return
    state=result
    position=null
    paint()
    const a=state.answer
    if(!replaying&&active)announce(a.used?'Epoch '+epoch+'. '+a.label+', '+pct(a.score)+'. '+state.validation.correct+' of '+meta.validation+' correct.':'Type a message with known words.')
  }
  function stopReplay(){
    if(!replaying)return
    replaying=false
    playId++
    probeId++
    clearTimeout(playTimer)
    paint()
  }
  async function replay(){
    if(replaying){stopReplay();return}
    if(loading()||!state?.done)return
    clearTimeout(probeTimer)
    const token=++playId,steps=state.available.slice()
    const back=state.index
    replaying=true
    let frame=0
    const show=async()=>{
      if(token!==playId||!active)return
      if(document.hidden){stopReplay();return}
      const finish=frame===steps.length
      if(finish)replaying=false
      try{
        await inspect(finish?back:steps[frame++],'transformer')
        if(playId!==token||!active)return
        if(finish){
          announce('Replay complete. Returned to epoch '+back+'.')
          cmd('replay').focus({preventScroll:true})
        }else playTimer=setTimeout(show,frame===1?700:500)
      }catch(error){
        stopReplay()
        showProblem(error)
      }
    }
    paint()
    announce('Replaying saved epochs for the current message.')
    await show()
  }
  async function train(single=false){
    if(training){stop=true;paint();return}
    if(!state||state.done||locking)return
    training=true
    stop=false
    fast=false
    position=null
    probeId++
    clearTimeout(probeTimer)
    const source=client
    const goal=single?state.trained+1:meta.settings.epochs
    paint()
    announce('Training started.')
    try{
      const device=await send('start',{backend})
      if(device.warning)announce(device.warning)
      while(!stop&&!state.done&&state.trained<goal&&source===client&&active){
        const start=performance.now(),before=state.trained,text=prompt.value
        const result=await send('advance',{text,fast})
        if(source!==client)return
        state=result
        position=null
        if(text===prompt.value)paint()
        if(!state.done&&!stop&&state.trained<goal){
          const hold=fast||before===state.trained?0:Math.max(0,180-(performance.now()-start))
          await new Promise(resolve=>{timer=setTimeout(resolve,hold)})
        }
      }
      await send('pause')
      training=false
      stop=false
      const epoch=state.done?state.best:state.trained
      await inspect(epoch,'transformer')
      announce((state.done?'Training complete. Selected epoch '+state.best:'Training paused after '+state.step+' updates')+
        '. '+state.validation.correct+' of '+meta.validation+' correct on validation.')
    }catch(e){
      training=false
      stop=false
      if(source.closed)recover(e.message)
      else{paint();showProblem(e)}
    }
  }
  function inputChanged(){
    stopReplay()
    clearTimeout(probeTimer)
    position=null
    probeId++
    if(!training)probeTimer=setTimeout(()=>inspect().catch(showProblem),100)
  }
  async function exportFile(kind){
    const source=client
    const data=await send('export',{kind,threshold,reviewLabel})
    if(!active||source!==client)return
    const [name,type]=types[kind]
    download(name,data,type)
    announce(name+' ready.')
    if(kind!=='data'||!leaveScale)close()
  }
  async function showRows(from=0){
    const q=get('#model-query').value
    const id=++job
    const result=await send('rows',{from,query:q})
    if(id!==job||!dialog.open)return
    lastRows=result.rows
    render(get('#model-row-content'),rowsPanel(result,state.done&&!meta.treatment))
  }
  async function showReport(opts){
    filter=opts
    const result=await send('review',filter)
    if(!active)return
    if(filter.split==='test'){
      testUsed=true
      paint()
    }
    lastRows=result.rows
    open(result.split==='test'?'Final test':'Validation results',reviewPanel(result,meta,state))
  }
  async function showTrace(epoch=initialEpoch(state.probes,state.index),step){
    requireThat(!state.traceLimit,state.traceLimit)
    requireThat(epoch,'This analysis needs two consecutive saved epochs.')
    const text=prompt.value
    open('Trace a training step',traceWaiting())
    const id=job
    tracing=true
    try{
      const result=await client.send('trace',{text,epoch,step})
      if(id!==job||!dialog.open||!active)return
      traceReport=result.report
      open('Trace a training step',traceSheet(result,meta,state.available,text))
      // Verify the project in a separate worker before the paired replay.
      leaveTrace=bindComparison(dialog,result,meta.labels,async()=>({project:await client.send('export',{kind:'project'})}),text)
    }catch(error){
      if(id===job&&dialog.open){
        get('#label-phase').textContent='Replay stopped.'
        get('#label-progress').hidden=true
        throw error
      }
    }finally{tracing=false}
  }
  async function batch(){
    const source=get('#batch-messages')
    const lines=source.value.split(/\r?\n/).map(v=>v.trim()).filter(Boolean)
    requireThat(lines.length>0&&lines.length<=2000,'Enter 1 to 2,000 messages.')
    const status=get('#batch-status')
    const id=++job
    let csv='',reviews=0
    const shown=[]
    cmd('predictions').disabled=true
    for(let i=0;i<lines.length;i+=32){
      const item=await send('predict',{lines:lines.slice(i,i+32),threshold,reviewLabel})
      if(id!==job||!dialog.open)return
      if(i===0)csv=item.csv
      else csv+=item.csv.slice(item.csv.indexOf('\n')+1)
      reviews+=item.results.filter(r=>r.review).length
      shown.push(...item.results.slice(0,Math.max(0,20-shown.length)))
      status.textContent=Math.min(lines.length,i+32)+' of '+lines.length+' processed'
    }
    batchCSV=csv
    cmd('predictions').disabled=false
    status.textContent=lines.length+' messages · '+reviews+' for review.'+(lines.length>20?' Showing the first 20.':'')
    render(get('#batch-preview'),shown.map(r=>'<p>'+esc(short(r.text,100))+'<br><b>'+esc(r.label)+' · '+pct(r.score)+'</b> '+(r.review?' · Review · '+r.reason:'')+'</p>').join(''))
  }
  async function doAction(el){
    const key=el.dataset.build
    if(key==='replay')return replay()
    if(key==='setup'){
      el.setAttribute('aria-expanded',String(el.getAttribute('aria-expanded')!=='true'))
      return
    }
    stopReplay()
    if(key==='close'){close();return}
    if(key==='train')return train()
    if(key==='step'&&training){fast=true;pending();return}
    if(key==='step')return train(true)
    if(key==='prefix'){
      const i=Number(el.dataset.position)
      position=i===position?null:i
      return paintProbe()
    }
    if(['message','accuracy','loss'].includes(key)){metric=key;return paint()}
    if(key==='event')return inspect(Number(el.dataset.epoch),'transformer')
    if(key==='example'){
      prompt.value=examples[example=(example+1)%examples.length]
      return inputChanged()
    }
    if(loading())return
    await lock(async()=>{
      switch(key){
        case 'retry':return prepare(attempt??{rows:inboxCSV})
        case 'sample':case 'demo':return prepare({rows:inboxCSV})
        case 'open':return get('#model-file').click()
        case 'save':return exportFile('project')
        case 'data':return open('Use your own messages',dataEditor('',state.step),'#model-input')
        case 'edit':{
          const rows=await send('data')
          return open('Edit your dataset',dataEditor(datasetJSONL(rows),state.step),'#model-input')
        }
        case 'template':return download('support-inbox.csv',inboxCSV,'text/csv')
        case 'rows':
          open('Training examples',`<p>These rows train the model. Validation and test messages are separate. Finish training to omit an example and replay.</p>
            <label>Search training text<input id="model-query" type="search" autocomplete="off"></label><div id="model-row-content"></div>`,'#model-query')
          return showRows()
        case 'train-page':return showRows(Number(el.dataset.from))
        case 'settings':case 'restart':return open('Training settings',settingsPanel(meta,backend))
        case 'defaults':return open('Training settings',settingsPanel({settings:defaultClassifier},'cpu'))
        case 'why':{
          position=null
          paintProbe()
          const result=await send('inspect',{text:prompt.value,epoch:state.index,algorithm:state.algorithm,explain:true})
          return open('Why this label?',scoreChanges(meta,result))
        }
        case 'recorded':{
          if(location.protocol!=='file:'&&location.hash==='#build')window.history.replaceState(null,'','#build/trace')
          const example=recordedPanel()
          open('Can one label change the answer?',example.html)
          leaveReplay=mountReplay(dialog,example)
          return
        }
        case 'trace':return showTrace()
        case 'trace-json':return download('label-trace.json',JSON.stringify(traceReport)+'\n')
        case 'trace-fork':return open('Replay a change',forkPanel(meta,state,+el.dataset.row,traceReport.epoch-1))
        case 'export':return open('Export model',modelExports(meta,state,threshold,reviewLabel))
        case 'download':return exportFile(el.dataset.kind)
        case 'batch':return open('Classify a list',batchPanel(threshold,reviewLabel),'#batch-messages')
        case 'predictions':return download('predictions.csv',batchCSV,'text/csv')
        case 'algorithm':return inspect(state.index,el.dataset.algorithm)
        case 'best':return inspect(state.best)
        case 'validation':return showReport({split:'validation'})
        case 'test':
          return open('Use the final test set?',`<p>Score these ${meta.test} examples only after choosing a model. Using the results to tune it makes this set part of development.</p>
          ${action('confirm-test',testUsed?'Review test again':'Evaluate test set','target','primary')}`)
        case 'confirm-test':return showReport({split:'test'})
        case 'all':case 'wrong':return showReport({split:filter.split,wrong:key==='wrong'})
        case 'cell':return showReport({split:filter.split,expected:+el.dataset.row,predicted:+el.dataset.col})
        case 'page':return showReport({...filter,from:+el.dataset.from})
        case 'read':
          prompt.value=lastRows[+el.dataset.index].text
          close()
          prompt.focus()
          return inspect()
        case 'fork':case 'omit':
          return open('Replay a change',forkPanel(meta,state,key==='omit'?+el.dataset.row:null))
        case 'original':
          return open('Return to the original?',`<p>Save the project first to keep both histories. Returning discards the changed branch in this tab.</p>
            <div class="actions">${action('confirm-original','Return and discard fork','undo','secondary')}${action('save','Save both branches','save','primary')}</div>`)
        case 'confirm-original':
          meta=await send('original')
          close()
          return inspect(meta.restore.epoch,meta.restore.algorithm)
        case 'native':
          if(location.protocol!=='file:'&&location.hash==='#build')window.history.replaceState(null,'','#build/scale')
          open('Larger classifiers',scalePanel(meta))
          leaveScale=setupScale(get('#scale'))
          return
      }
    })
  }
  function loading(){return training||locking}
  async function lock(fn){
    if(loading())return
    locking=true
    pending()
    alert.hidden=true
    if(dialog.open)get('#dialog-problem').hidden=true
    try{await fn()}
    catch(e){if(client?.closed)recover(e.message);else showProblem(e)}
    finally{locking=false;pending()}
  }
  host.addEventListener('click',e=>{
    const target=e.target.closest('[data-build]')
    if(target&&!target.disabled){
      e.preventDefault()
      doAction(target).catch(showProblem)
      return
    }
    const plot=e.target.closest('[data-plot]')
    if(plot){
      stopReplay()
      const rect=plot.getBoundingClientRect()
      const n=state.prefixes.length
      position=Math.max(0,Math.min(n-1,Math.floor(n*(e.clientX-rect.left)/rect.width)))
      paintProbe()
    }
  })
  host.addEventListener('submit',e=>{
    e.preventDefault()
    e.stopPropagation()
    const form=e.target
    const values=Object.fromEntries(new FormData(form))
    const fork=form.id==='model-fork-form'
    let created=false
    lock(async()=>{
      if(form.id==='model-input-form')return prepare({rows:get('#model-input').value})
      if(form.id==='model-settings-form'){
        const {backend:device,...cfg}=values
        const settings=Object.fromEntries(Object.entries(cfg).map(([k,v])=>[k,Number(v)]))
        return prepare({settings,rows:sample?inboxCSV:await send('data')},{backend:device,prompt:prompt.value,testUsed})
      }
      if(form.id==='model-batch')return batch()
      if(form.id==='trace-select')return showTrace(+values['trace-epoch'],values['trace-step']?+values['trace-step']:undefined)
      if(fork){
        const treatment=values.omit==null?{kind:'rate',rate:Number(values.rate)}:{kind:'omit',row:Number(values.omit)}
        meta=await send('fork',{epoch:Number(values.epoch),treatment})
        close()
        await inspect(Number(values.epoch),'transformer')
        created=true
      }
    }).then(()=>{if(created&&active)train()})
  })
  host.addEventListener('input',({target})=>{
    if(target===prompt)inputChanged()
    if(target.name==='trace-epoch'){
      const select=get('[name=trace-step]')
      select.disabled=Number(target.value)!==traceReport.epoch
      if(select.disabled)select.replaceChildren(new Option('First switch or biggest shift',''))
      else{
        select.replaceChildren(...traceReport.history.slice(1).map((point,i)=>new Option('Step '+num(point.step)+
          (point.top!==traceReport.history[i].top?' · switched':''),String(point.step))))
        select.value=String(traceReport.step)
      }
    }
    if(target.id==='model-query'){
      clearTimeout(probeTimer)
      probeTimer=setTimeout(()=>{if(dialog.open&&get('#model-query'))showRows().catch(showProblem)},140)
    }
    if(target.id==='review-label'){reviewLabel=target.value;paintProbe()}
    if(target.id==='model-cutoff'){
      threshold=target.valueAsNumber/100
      get('#review-percent').textContent=target.value+'%'
      paintProbe()
    }
    if(target.id==='model-time'&&!loading()){
      const epoch=state.available[target.valueAsNumber]
      stopReplay()
      inspect(epoch).catch(showProblem)
    }
    if(target.id==='batch-messages'){
      job++
      cmd('predictions').disabled=true
      get('#batch-preview').replaceChildren()
      get('#batch-status').textContent=''
    }
  })
  host.addEventListener('change',({target})=>{
    if(!['model-file','model-input-file','batch-file'].includes(target.id))return
    const f=target.files?.[0]
    target.value=''
    if(!f)return
    lock(async()=>{
      const raw=await readText(f,target.id==='model-file'?projectLimit:datasetLimit)
      if(target.id==='model-file')return prepare({project:raw})
      if(target.id==='model-input-file')get('#model-input').value=raw
      else{get('#batch-messages').value=raw;cmd('predictions').disabled=true;get('#batch-preview').replaceChildren()}
    })
  })
  dialog.oncancel=e=>{e.preventDefault();close()}
  return {host,enter(){
    active=true
    const showLinkedTool=()=>{
      if(!active||!state||dialog.open||loading())return
      if(location.hash==='#build/scale')cmd('native').click()
      if(inboxAddress(location.hash))cmd('recorded').click()
    }
    if(!client&&!locking)lock(()=>prepare({rows:inboxCSV})).then(showLinkedTool)
    else if(state){paint();showLinkedTool()}
  },leave(){
    active=false
    stopReplay()
    stop=training
    close()
    clearTimeout(probeTimer)
  }}
}

export function mountBuilder(root){
  resident??=createBuilder()
  root.replaceChildren(resident.host)
  resident.enter()
  return resident.leave
}
