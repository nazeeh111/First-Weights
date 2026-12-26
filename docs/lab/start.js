// Keep a useful retry path even when a static module is missing or slow.
// The offline export replaces this loader with its self-contained launcher.
const opening=document.getElementById('startup')
const note=opening.querySelector('[role=status]')
const retry=document.getElementById('startup-retry')
const title=opening.querySelector('h1')
if(location.hash.startsWith('#build'))title.textContent='Build a text classifier'
else if(location.hash.startsWith('#studio'))title.textContent='Teach a language model'
else if(/^#sky(?:\/|$)/.test(location.hash))title.textContent='The color of the sky'
else if(location.hash==='#selection')title.textContent='Inspect a training decision'
function issue(failed){
  if(!opening.isConnected)return
  note.textContent=failed?'The lab could not finish loading. Check your connection and reload.':
    'Still loading the lab. You can wait or reload this page.'
  retry.hidden=false
}
retry.hidden=true
retry.onclick=event=>{event.preventDefault();location.reload()}
const timer=setTimeout(()=>issue(false),12000)
// Request the large training preview in parallel only on the recorded path.
if(!/^#(?:build|studio|selection|answers|lora|scale|badges|sky)(?:\/|$)/.test(location.hash))
  import('./source.js').then(module=>module.ensureFrames()).catch(()=>{})
import('./app.js').then(()=>clearTimeout(timer),()=>{
  clearTimeout(timer)
  issue(true)
})
