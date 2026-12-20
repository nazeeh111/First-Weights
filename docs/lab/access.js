import { esc, token, fullPrompt, pct, fmt, signed } from './ui.js'

// The same description drives automatic announcements and the numeric view.
// A predicted character and a branch name never have to be inferred from color.
export function checkpointText({step,side,shared,vocab,probe,source,first,other}) {
  const label=id=>({ '':'unknown token', ' ':'space', '\n':'line break', '\t':'tab' })[vocab[id]]??'“'+vocab[id]+'”'
  const pick=p=>label(p.top)+' at '+pct(p.probs[p.top])
  const stem=(source?source+'. ':'')+'Step '+step+'. '
  if(first && other)return stem+'First disagreement. Branch A predicts '+pick(side==='A'?probe:other)+
    '. Branch B predicts '+pick(side==='B'?probe:other)+'.'
  return stem+(shared?'Shared model':'Branch '+side)+' predicts '+pick(probe)+'.'
}

const percent=p=>fmt(p*100,3)+'%'

function attentionRows(probe,ids,spec,lens,vocab,edited){
  const {layer,head}=lens
  const row=Array.isArray(probe.attention[0][0])?probe.attention[layer][head]:probe.attention[layer*spec.heads+head]
  // Head patches may only have a trailing crop. Do not treat hidden keys
  // as zero or normalize over the part that happens to fit in the diagram.
  const flow=edited?.flow
  const after=edited?.attention?.[layer]?.[head] ??
    (flow?.from===0 ? flow.layers[layer+1].matrices[head].slice(-ids.length) : null)
  return `<table class="read-table"><caption>${edited&&!after?'Original attention':'Attention'} from the last token · layer ${layer+1}, head ${head+1}</caption>
    <thead><tr><th scope="col">Position</th><th scope="col">Input</th>${after?
      '<th scope="col">Before</th><th scope="col">Edited</th>':'<th scope="col">Attention</th>'}</tr></thead>
    <tbody>${row.map((value,k)=>`<tr><th scope="row">${k+1}</th>
      <td><bdi>${token(vocab[ids[k]])}</bdi></td><td>${percent(value)}</td>${after?'<td>'+percent(after[k])+'</td>':''}</tr>`).join('')}</tbody></table>`
}

function predictionTable(probe,vocab,comparison,edited) {
  const scores=Array.from(probe.probs.keys()).sort((a,b)=>probe.probs[b]-probe.probs[a])
  const columns=comparison.filter(Boolean)
  return `<table class="read-table next-tokens"><caption>Next-token probabilities</caption>
    <thead><tr><th scope="col">Token</th>${columns.map(([name])=>'<th scope="col">'+name+'</th>').join('')}${edited?'<th scope="col">Δ pp</th>':''}</tr></thead>
    <tbody>${scores.map(i=>`<tr><th scope="row"><bdi>${token(vocab[i])}</bdi></th>${columns.map(([,p])=>{
      return p.top===i?'<td class="leads"><span class="sr-only">Top pick </span>'+percent(p.probs[i])+'</td>':
        '<td>'+percent(p.probs[i])+'</td>'
    }).join('')}${edited?'<td>'+signed(100*(edited.probs[i]-probe.probs[i]),3)+'</td>':''}</tr>`).join('')}</tbody></table>`
}

function activationTable(flow,ids,vocab,label) {
  return `<details><summary>${label}</summary>
    <p>The picture groups wide vectors and compresses them to eight-bit intensities with tanh. These signed display values range from −127 to +127. Use the attention inspector for uncompressed vectors.</p>
    ${flow.layers.map(({stripe},k)=>{
      const pixels=atob(stripe.pixels)
      return `<h3>${k?'After layer '+k:'After embedding'}</h3>
        <pre>${Array.from({length:stripe.h},(_,j)=>{
          const i=flow.from+j
          return 'Position '+(i+1)+' ('+token(vocab[ids[i]])+')  '+Array.from(pixels.slice(j*stripe.w,(j+1)*stripe.w),x=>x.charCodeAt(0)-128).join(' ')
        }).join('\n')}</pre>`
    }).join('')}</details>`
}

export function numericView({step,side,shared,vocab,probe,other,source,first,spec,lens,prompt,edited}) {
  const ids=probe.ids??[...prompt].slice(-spec.context).map(c=>Math.max(0,vocab.indexOf(c)))
  const title=checkpointText({step,side,shared,vocab,probe,source,first,other})
  const before=probe.stats?.previous
  const name=shared?'Now':'Branch '+side
  const columns=edited?[['Before',probe],['Edited',edited]]:[
    [name,probe],!shared && other && ['Branch '+(side==='A'?'B':'A'),other],before && ['Step '+(step-1),before]]
  const readout=row=>'<bdi>'+token(vocab[row.top])+'</bdi> '+percent(row.confidence)
  return `<div id="numbers"><p>${esc(title)} Input ${fullPrompt([...prompt].slice(-spec.context).join(''))}.</p>
    ${edited?`<p class="edit-summary">After the edit, ${shared?'the model':'branch '+side} predicts <bdi>${token(vocab[edited.top])}</bdi> at ${percent(edited.probs[edited.top])}.</p>`:''}
    <p class="small">${edited?'Δ pp is the change in percentage points from the original prediction.':'Step comparisons use the original checkpoint.'} Underlining marks each top pick. Temperature is 1.</p>
    <div class="numeric-grids">${predictionTable(probe,vocab,columns,edited)}
      <div>${attentionRows(probe,ids,spec,lens,vocab,edited)}
      <p class="small">Attention weights describe a computation. Muting a head tests its effect.</p>
      <table class="read-table"><caption>${edited&&!edited.flow?'Original readout':'Readout'} after each block</caption>
        <thead><tr><th scope="col">Depth</th>${edited?.flow?'<th scope="col">Before</th><th scope="col">Edited</th>':
          '<th scope="col">Top token</th><th scope="col">Probability</th>'}</tr></thead>
        <tbody>${probe.flow.layers.map((row,k)=>`<tr><th scope="row">${k?'Layer '+k:'Input'}</th>${edited?.flow?
          '<td>'+readout(row)+'</td><td>'+readout(edited.flow.layers[k])+'</td>':
          '<td><bdi>'+token(vocab[row.top])+'</bdi></td><td>'+percent(row.confidence)+'</td>'}</tr>`).join('')}</tbody></table>
        <p class="small">Earlier rows project intermediate activations through the final output weights. Only the last layer gives the model’s actual prediction.</p></div>
    </div>
    ${before&&!edited?`<p>${shared?'On the shared model':'On branch '+side}, P(${token(vocab[probe.top])}) changed by ${signed(100*(probe.probs[probe.top]-before.probs[probe.top]),3)} percentage points since step ${step-1}.</p>`:''}
    ${activationTable(probe.flow,ids,vocab,edited?'Original activation values':'Activation values in the diagram')}
    ${edited?.flow?activationTable(edited.flow,ids,vocab,'Edited activation values'):''}</div>`
}

export const keyGuide=`<p>Use Tab and Shift + Tab to move between controls. When a group has one tab stop, use the arrow keys to move within it.</p>
<table class="read-table"><caption>While exploring the experiment</caption><tbody>
<tr><th scope="row">Play or pause the recording</th><td>Space</td></tr>
<tr><th scope="row">Previous or next step</th><td>← / →</td></tr>
<tr><th scope="row">Previous or next test sample</th><td>Shift + ← / →</td></tr>
<tr><th scope="row">First or last step on a slider</th><td>Home / End</td></tr>
<tr><th scope="row">Choose a control or cell</th><td>Enter</td></tr>
<tr><th scope="row">Close this window</th><td>Esc</td></tr></tbody></table>
<p>Page shortcuts work outside forms and buttons. Preview arrows visit recorded samples. After opening a checkpoint, arrows visit individual steps.</p>
<p>Use <strong>Numbers</strong> for a table of all token probabilities and attention weights. Use <strong>Replay one change</strong> to compare individual updates. The original checkpoint stays intact.</p>`

// Restore the same logical control after a redraw, without forcing focus
// back if a user has already moved to a different part of the page.
export function focusIdentity(root) {
  const active=document.activeElement
  if(!active || active===root || !root.contains(active))return null
  if(active.id){
    const id=active.id
    return node=>node.id===id
  }
  if(!active.dataset.action && !active.name)return null
  const region='#causality,.analysis,#spotlight,#labScope,#movie,#top,#inspector'
  const area=node=>{
    const part=node.closest(region)
    return part?.id || (part?.matches('.analysis')?'analysis':'')
  }
  const at=area(active), tag=active.tagName
  // Mute and Swap are replaced by Restore. Follow the reversible action
  // in the same panel instead of jumping to the detailed inspector below.
  const action=active.dataset.action
  if(active.closest('.model-tools') && ['mute','swap','patch','undo'].includes(action)){
    const alternate=action==='undo'?active.dataset.back:'undo'
    return node=>area(node)===at && !!node.closest('.model-tools') &&
      (node.dataset.action===action || node.dataset.action===alternate)
  }
  if(active.closest('.time-note') && (action==='exchange'||action==='undo'))
    return node=>area(node)===at && !!node.closest('.time-note') && ['exchange','undo'].includes(node.dataset.action)
  const identity=[...active.attributes]
    .filter(attr=>attr.name==='name'||attr.name.startsWith('data-'))
    .map(attr=>[attr.name,attr.value])
  return node=>node.tagName===tag && area(node)===at &&
    identity.every(([k,value])=>node.getAttribute(k)===value)
}

export function recoverFocus(root,identity,fallback) {
  if(!identity || document.activeElement!==document.body)return
  const target=[...root.querySelectorAll('button,input,select,textarea,a,summary,[tabindex]')]
    .find(node=>identity(node)&&!node.disabled&&node.getClientRects().length)
  const next=target??(fallback && root.querySelector(fallback))
  next?.focus({preventScroll:true})
  if(next?.matches(':focus-visible'))next.scrollIntoView({block:'nearest',inline:'nearest'})
}

export function toolbarMove(event) {
  const active=event.target.closest('[data-roving] button')
  if(!active || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey)return false
  const group=active.closest('[data-roving]')
  const controls=[...group.querySelectorAll('button:enabled')].filter(el=>el.getClientRects().length)
  const size=controls.length
  const index=controls.indexOf(active)
  if(index<0)return false
  const target={ArrowRight:(index+1)%size,ArrowLeft:(index+size-1)%size,Home:0,End:size-1}[event.key]
  if(!Number.isInteger(target))return false
  event.preventDefault()
  controls.forEach((el,k)=>el.tabIndex=k===target?0:-1)
  controls[target].focus()
  return true
}
