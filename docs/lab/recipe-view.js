import {continuations,leakage,editable,maxRecipe} from './recipe.js'
import {customTests} from './lessons.js'
import {icon,num,pct,token,fullPrompt,esc,onSheetClose} from './ui.js'
import {Client} from './client.js'
import {download} from './storage.js'

const treatments=new WeakMap()
export const treatmentFor=form=>treatments.get(form)

export function setTreatment(form,rule) {
  const box=form.querySelector('#built-rule')
  if(rule)treatments.set(form,rule)
  else treatments.delete(form)
  box.hidden=!rule
  if(!rule){box.replaceChildren();return}
  const label={corpus:'Two training texts',example:'One replacement example',omit:'One skipped answer',
    once:rule.rate==null?'One changed batch':'One changed rate'}[rule.kind]
  box.innerHTML='<strong>'+label+'</strong><p>The imported comparison uses a fixed intervention. Keep both learning rates equal. Inspect its inputs before training.</p>'+
    '<details><summary>Inspect the intervention</summary><pre>'+esc(JSON.stringify(rule,null,2))+'</pre></details>'+
    '<button type="button" class="secondary" data-action="removeTreatment">Remove intervention</button>'
}

export function evidenceView(text,form,spec,vocab,treated) {
  if(treated)return '<p>Counts for a single training stream would omit the imported intervention. Inspect both streams below.</p>'
  const prompt=form.get('prompt')
  if(!prompt)return '<p>Enter a prompt to check what the training split contains.</p>'
  const {needle,total,truncated,counts}=continuations(text,prompt,spec.context)
  const message=total?num(total)+' completed '+(total===1?'match':'matches'):'No completed match'
  const unknown=[...needle].some(ch=>!vocab.includes(ch))
  let report=''
  if(form.get('tests')){
    try {
      const tests=customTests(form.get('tests'),vocab,spec.context)
      const n=leakage(text,tests)
      report=`<p class="${n?'exposed':''}">${n} of ${tests.length} complete test sequences appear in training.${n?' These can measure recall.':''}</p>`
    }catch(err){report='<p class="exposed">'+esc(err.message)+'</p>'}
  }
  const dist=counts.slice(0,5).map(([c,n])=>
    `<li><bdi>${token(c)}</bdi><span>${num(n)}</span><small>${pct(n/total)}</small></li>`).join('')
  return `<div class="spread"><strong>After ${fullPrompt(needle)}</strong><span>${message}</span></div>
    ${unknown?'<p class="exposed">The prompt contains a character outside the training alphabet. It will map to UNK.</p>':''}
    ${truncated?'<p>The prompt exceeds the context. Only the suffix shown above is used.</p>':''}
    ${dist?'<ul class="next-counts">'+dist+'</ul>':''}
    <p>${counts.length>5?'Five most common continuations. ':''}${total?'These frequencies count characters in training. The model starts with random weights.':'The model needs to use shorter fragments or learn a rule.'}</p>
    ${report}`
}

// Import only into an explicit split, so the validation suffix cannot be
// recomputed or merged into training when the user changes context length.
export function fillRecipe(form,c) {
  const {spec,tests,texts,treatment}=c
  const tuning=spec.tuning
  const fields=form.elements
  const values={source:'separate',title:c.title,prompt:c.prompt,rateA:c.rateA,rateB:c.rateB,
    initialRate:c.initialRate,warmup:c.warmup,updates:c.updates,guess:'',backend:'cpu',
    corpus:texts.train,validation:texts.validation,tests:tests?.map(t=>t.prompt+t.answer).join('\n')??'',
    layers:spec.layers,heads:spec.heads,context:spec.context,width:spec.width,batch:spec.batch,seed:spec.seed,
    ramp:tuning?.ramp??0,clip:tuning?.clip??1,decay:tuning?.decay??0,
    schedule:tuning?.cosine?'cosine':'flat',duration:tuning?.end??''}
  for(const [key,value] of Object.entries(values))fields[key].value=String(value)
  form.querySelector('#challenges').open=!!tests
  form.querySelector('#optimizer').open=!!tuning
  setTreatment(form,treatment)
}

const action=(op,label,style='secondary')=>'<button type="button" class="'+style+'" data-recipe="'+op+'">'+label+'</button>'

export function recipeSheet({dialog,show,config,apply,prepare,notify}) {
  show('Training recipe',`<div id="recipe-sheet">
    <p>Move between this builder and the command line. A recipe includes the text, split, tests, model shape, optimizer and seed. Start again from random weights. For trained weights, use Files.</p>
    <section>
      <h3>Save the current setup</h3><p>This unencrypted file includes any private training and validation text.</p>
      ${action('export',icon('export')+'Download recipe','primary')}
      <details><summary>Run from a checkout</summary><pre>node scripts/lab.mjs train first-weights.recipe.json --out trial.fw.json</pre>
      <p>Open the resulting experiment in Files. Backend preference and personal guesses stay out of the recipe.</p></details>
    </section>
    <section><h3>Load a recipe</h3>
      <label class="file">Choose a local JSON file<input type="file" id="recipe-file" accept=".json,application/json"></label>
      <p aria-live="polite" id="recipe-confirm">You can review the file before replacing this draft.</p>
      <div id="recipe-buttons" class="actions"></div>
    </section></div>`)
  const root=dialog.querySelector('#recipe-sheet')
  const status=root.querySelector('#recipe-confirm')
  const box=root.querySelector('#recipe-buttons')
  const warning=dialog.querySelector('#dialog-error')
  const file=root.querySelector('#recipe-file')
  const active=()=>dialog.open && root.isConnected
  let next,worker,busy=false
  onSheetClose(dialog,root,()=>{worker?.close();next=null})
  async function check(read,save=false) {
    if(busy)return
    busy=true
    file.disabled=true
    const button=root.querySelector('[data-recipe="export"]')
    button.disabled=true
    warning.hidden=true
    box.replaceChildren()
    status.textContent='Checking the model, vocabulary and data split…'
    next=null
    try {
      const raw=await read()
      if(!active())return
      worker=new Client('./worker.js',()=>{})
      const checked=await worker.send('recipe',{raw})
      if(!active())return
      if(save){
        download('first-weights.recipe.json',JSON.stringify(checked,null,2)+'\n')
        dialog.close()
        notify('Recipe prepared with its training and validation text.')
        return
      }
      next=checked
      const change=editable(checked)
      const size=checked.spec
      status.textContent=checked.title+' · '+size.layers+' layers · '+size.heads+' heads · seed '+size.seed+
        ' · '+num([...checked.texts.train].length)+' training characters · '+num([...checked.texts.validation].length)+' held out.'+
        (change?' Apply to replace this draft.':' This file uses line breaks that the form cannot preserve. Open it unchanged and paused.')
      box.innerHTML=change?action('apply','Use recipe','primary'):action('prepare','Open paused','primary')
      box.querySelector('button').focus()
    } catch(err) {
      if(!active())return
      warning.textContent=err.message
      warning.hidden=false
      status.textContent='The original draft is unchanged.'
      file.focus()
    } finally{
      worker?.close()
      busy=false
      file.disabled=false
      button.disabled=false
    }
  }
  file.addEventListener('change',()=>{
    const [chosen]=file.files
    file.value=''
    if(chosen)check(async()=>{
      if(chosen.size>maxRecipe)throw Error('Choose a recipe file of at most 2 MiB.')
      return new TextDecoder('utf-8',{fatal:true}).decode(await chosen.arrayBuffer())
    })
  })
  root.addEventListener('click',e=>{
    const op=e.target.closest('[data-recipe]')?.dataset.recipe
    if(!op || !active() || busy)return
    if(op==='export')return check(config,true)
    if(!next)return
    const approved=next
    if(op==='apply'||op==='prepare'){
      dialog.close()
      if(op==='apply')apply(approved)
      else prepare(approved)
    }
  })
}
