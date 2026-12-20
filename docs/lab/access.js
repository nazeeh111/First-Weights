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

function attentionRows(probe,ids,spec,lens,vocab){
  const {layer,head}=lens
  const row=Array.isArray(probe.attention[0][0])?probe.attention[layer][head]:probe.attention[layer*spec.heads+head]
  return `<table class="read-table"><caption>Attention from the last token · layer ${layer+1}, head ${head+1}</caption>
    <thead><tr><th scope="col">Position</th><th scope="col">Input</th><th scope="col">Attention</th></tr></thead>
    <tbody>${row.map((value,k)=>`<tr><th scope="row">${k+1}</th>
      <td><bdi>${token(vocab[ids[k]])}</bdi></td><td>${fmt(value*100,3)}%</td></tr>`).join('')}</tbody></table>`
}

export function numericView({step,side,shared,vocab,probe,other,source,first,spec,lens,prompt}) {
  const ids=probe.ids??[...prompt].slice(-spec.context).map(c=>Math.max(0,vocab.indexOf(c)))
  const title=checkpointText({step,side,shared,vocab,probe,source,first,other})
  const before=probe.stats.previous
  const name=shared?'Now':'Branch '+side
  const compare=!shared && other
  const scores=Array.from(probe.probs.keys()).sort((a,b)=>probe.probs[b]-probe.probs[a])
  const value=p=>fmt(100*p,3)+'%'
  return `<div id="numbers"><p>${esc(title)} Input ${fullPrompt([...prompt].slice(-spec.context).join(''))}.</p>
    <p class="small">Original predictions before any temporary edit. All probabilities use temperature 1.</p>
    <div class="numeric-grids"><table class="read-table">
      <caption>Next-token probabilities</caption>
      <thead><tr><th scope="col">Token</th><th scope="col">${name}</th>${compare?'<th scope="col">Branch '+(side==='A'?'B':'A')+'</th>':''}
      ${before?'<th scope="col">Step '+(step-1)+'</th>':''}</tr></thead>
      <tbody>${scores.map(i=>`<tr><th scope="row"><bdi>${token(vocab[i])}</bdi></th><td>${value(probe.probs[i])}</td>
        ${compare?'<td>'+value(other.probs[i])+'</td>':''}${before?'<td>'+value(before.probs[i])+'</td>':''}</tr>`).join('')}</tbody></table>
      <div>${attentionRows(probe,ids,spec,lens,vocab)}
      <p class="small">Attention weights describe a computation. Muting a head tests its effect.</p>
      <table class="read-table"><caption>Readout after each block</caption>
        <thead><tr><th scope="col">Depth</th><th scope="col">Top token</th><th scope="col">Probability</th></tr></thead>
        <tbody>${probe.flow.layers.map(({top,confidence},k)=>`<tr><th scope="row">${k?'Layer '+k:'Input'}</th>
          <td><bdi>${token(vocab[top])}</bdi></td><td>${value(confidence)}</td></tr>`).join('')}</tbody></table>
        <p class="small">Earlier rows project intermediate activations through the final output weights. Only the last layer gives the model’s actual prediction.</p></div>
    </div>
    ${before?`<p>On ${name.toLowerCase()}, P(${token(vocab[probe.top])}) changed by ${signed(100*(probe.probs[probe.top]-before.probs[probe.top]),3)} percentage points since step ${step-1}.</p>`:''}
    <details><summary>Activation values in the diagram</summary>
    <p>The picture groups wide vectors and compresses them to eight-bit intensities with tanh. These signed display values range from −127 to +127. Use the attention inspector for uncompressed vectors.</p>
    ${probe.flow.layers.map(({stripe},k)=>{
      const pixels=atob(stripe.pixels)
      return `<h3>${k?'After layer '+k:'After embedding'}</h3>
        <pre>${Array.from({length:stripe.h},(_,j)=>{
          const i=probe.flow.from+j
          return 'Position '+(i+1)+' ('+token(vocab[ids[i]])+')  '+Array.from(pixels.slice(j*stripe.w,(j+1)*stripe.w),x=>x.charCodeAt(0)-128).join(' ')
        }).join('\n')}</pre>`
    }).join('')}</details></div>`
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
