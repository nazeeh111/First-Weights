import {icon,esc,pct,num,fmt,signed} from './ui.js'

const colors=['#75b4ff','#85e4ca','#ffab7f','#c6a1ff','#e4c979','#ffa1ba','#92d9f0','#bddc85']
export const paintFor=i=>colors[i%colors.length]
export function action(id,label,glyph='',kind='secondary',extra=''){
  return `<button type="button" data-build="${id}" class="${kind}" ${extra}>${glyph?icon(glyph):''}${label}</button>`
}
const option=(id,text,kind,attrs='')=>action(id,text,'',kind,attrs)
export const short=(s,n=55)=>s.length>n?Array.from(s).slice(0,n).join('')+'…':s

export function modelShell(){
  return `<div class="model-heading spread">
    <div class="model-intro">
      <div><h1>Build a text classifier</h1>${action('native','Larger models','lora','link','aria-label="Larger models · compare, train and test SmolLM2"')}</div>
      <p>Train on examples. Export a working app or use the model in JavaScript.</p>
    </div>
    <div class="actions">
      ${action('open','Open','files','secondary','title="Open a saved training project"')}
      ${action('save','Save project','save','secondary','disabled')}
      ${action('export','Export model','export','secondary','disabled')}
    </div>
  </div>
  <div id="model-alert" role="alert" hidden></div>
  <div id="model-live" class="sr-only" role="status" aria-atomic="true"></div>
  <div id="model-loading" role="status">Preparing the model on this device…</div>
  <div class="model-grid" hidden>
    <aside class="model-config">
      <div class="model-controls">
        <div class="model-run">
          ${action('train','Train model','play','primary')}
          ${action('replay','Replay learning','undo','secondary','hidden')}
        </div>
        <div class="model-progress">
          <div class="spread" id="training-progress">
            <span id="model-phase"></span>
            ${action('step','One epoch','next','link')}
            ${action('restart','Start over','controls','link','hidden')}
          </div>
          <progress aria-label="Model training progress" value="0" max="1"></progress>
        </div>
        <p class="small" id="model-notice"></p>
      </div>
      <div class="model-source">
        ${action('setup','Training setup','down','link','aria-controls="model-options" aria-expanded="false"')}
        ${action('data','Use my data','import')}
        ${action('settings','Settings','controls','link')}
      </div>
      <div id="model-options">
        <div class="spread"><h2>Training data</h2>${action('edit','Edit data','controls','link')}</div>
        <div id="model-dataset"></div>
        ${action('rows','View training rows','table','link')}
        <div class="model-settings">
          <h2>Transformer</h2>
          <div id="model-description"></div>
        </div>
      </div>
    </aside>
    <div class="model-lab">
      <section class="model-predict">
        <div class="spread">
          <h2><label for="model-message">Try a message</label></h2>
          <div class="actions">
            ${action('batch','Classify a list','table','link','disabled')}
            ${action('example','Next example','arrow','link')}
          </div>
        </div>
        <textarea id="model-message" maxlength="4096" rows="2" autocomplete="off" autocorrect="off" spellcheck="false" placeholder="Type a new message to see which label wins"></textarea>
        <div id="model-result"></div>
        <div class="spread model-foot">
          <span id="model-caveat" class="small"></span>
          <div class="actions">${action('recorded','Try step 10','undo','link','hidden')}${action('trace','Trace update','fork','link','hidden')}${action('why','Why this label?','target','link')}</div>
        </div>
      </section>
      <section class="model-history">
        <div class="spread">
          <h2>Learning curve</h2>
          <div class="actions">
            ${action('message','This message','','pick','aria-pressed="true"')}${action('accuracy','Accuracy','','pick','aria-pressed="false"')}${action('loss','Loss','','pick','aria-pressed="false"')}
          </div>
        </div>
        <div id="model-curve"></div>
        <div class="timeline">
          <span id="model-epoch"></span>
          <input aria-label="Inspect saved epoch" type="range" id="model-time" min="0" max="0" value="0" disabled>
          ${action('best','Best epoch','target','link','disabled')}
        </div>
      </section>
      <section class="model-report">
        <div class="spread"><h2>Compare on validation</h2>
          <div class="actions">${action('validation','Inspect results','table','link')}${action('test','Final test','target','secondary','disabled')}</div>
        </div>
        <div id="model-table"></div>
        <p class="small" id="model-report-note"></p>
        <div class="actions" id="model-fork">
          ${action('fork','Fork training','fork','secondary','disabled')}${action('original','Return to original','undo','link','hidden')}
        </div>
        <div id="model-reference"></div>
      </section>
    </div>
  </div>
  <nav class="model-links" aria-label="Other training options">
    <h2>Other training options</h2>
    <button type="button" data-action="new">${icon('new')} Next-token experiment</button>
    <button type="button" data-action="lora">${icon('lora')} Fine-tune with LoRA</button>
  </nav>
  <input type="file" id="model-file" accept=".json" hidden>
  <dialog id="model-dialog" aria-labelledby="model-dialog-title"></dialog>`
}

export function datasetCard(meta,sample){
  return `<div class="dataset-name">${sample?'Support inbox':'My dataset'}</div>
    <p>${num(meta.rows)} messages · ${meta.labels.length} labels</p>
    <div class="dataset-bar" aria-hidden="true">${['train','validation','test'].map(key=>`<i style="flex:${meta[key]}"></i>`).join('')}</div>
    <div class="dataset-counts">${[['train','Train'],['validation','Validation'],['test','Test']].map(([key,name])=>
      `<span><b>${num(meta[key])}</b>${name}</span>`).join('')}</div>
    ${meta.duplicates?`<p class="small">${num(meta.duplicates)} duplicate rows skipped.</p>`:''}
    ${meta.shortened?`<p class="small">${num(meta.shortened)} training rows cut to context. Increase it in Settings.</p>`:''}`
}

export function description(meta,backend){
  const s=meta.settings
  return `<p>${num(meta.params)} parameters · ${backend==='webgpu'?'WebGPU':'CPU'}</p>
    <dl class="config-list">
     <div><dt>Layers / heads</dt><dd>${s.layers} / ${s.heads}</dd></div>
     <div><dt>Learning rate</dt><dd>${meta.treatment?.rate??s.rate}</dd></div>
     <div><dt>Training passes</dt><dd>${s.epochs}</dd></div>
    </dl>
    ${meta.treatment?`<p class="small">Fork from epoch ${meta.treatment.epoch}. ${meta.treatment.kind==='omit'?'Omit the label for row '+(meta.treatment.row+1)+'.':'Change only the peak rate.'}</p>`:''}`
}

function distribution(meta,answer){
  const {labels}=meta
  return `<ol class="model-bars" tabindex="0" aria-label="Label scores">${labels.map((label,j)=>{
    const value=answer.probabilities[j]
    return `<li style="--cat:${paintFor(j)}" class="${answer.top===j?'current':''}"><div>
      <bdi>${esc(label)}</bdi><b>${value<.001?'&lt;0.1%':pct(value)}</b></div><span><i style="width:${value*100}%"></i></span></li>`
  }).join('')}</ol>`
}

// A vertical slice at a word is the score distribution on exactly that
// prefix. Cubic joins connect observations. They are not intermediate scores.
export function prefixBands(prefixes,labels,active){
  const n=prefixes.length
  if(!n)return ''
  const width=600,height=176
  const x=i=>width*(i+.5)/n
  const y=new Array(n).fill(0)
  function edge(values,reverse){
    const path=[]
    for(let j=0;j<n;j++){
      const i=reverse?n-1-j:j
      if(!j)path.push((reverse?'L':'M')+(reverse?width:0)+' '+values[i]+' L'+x(i)+' '+values[i])
      else{
        const before=i+(reverse?1:-1)
        const mid=(x(i)+x(before))*.5
        path.push('C'+mid+' '+values[before]+' '+mid+' '+values[i]+' '+x(i)+' '+values[i])
      }
    }
    return path.join(' ')+' L'+(reverse?0:width)+' '+values[reverse?0:n-1]
  }
  const flows=labels.map((_,j)=>{
    const top=edge(y,false)
    for(let i=0;i<n;i++)y[i]=j===labels.length-1?height:y[i]+height*prefixes[i].probabilities[j]
    return `<path d="${top} ${edge(y,true)} Z" fill="${paintFor(j)}" stroke="#15191e" stroke-width=".85"/>`
  }).join('')
  const current=prefixes[active]
  const label=labels[current.top]
  return `<div class="model-river" style="--count:${n}">
    <div class="spread"><span>Word by word</span><span>Through “${esc(short(current.word,15))}” · ${current.length}</span></div>
    <div class="prefix-plot" data-plot>
      <svg preserveAspectRatio="none" viewBox="0 0 ${width} ${height}" role="img"
       aria-label="Each word shows the predictions up to that point. ${esc(label)} leads at ${pct(current.probabilities[current.top])}.">${flows}
      ${prefixes.map((_,i)=>`<path d="M${x(i)} 0V${height}" stroke="#11191d" opacity="${i===active?'.72':'.28'}" stroke-width="${i===active?2:1}" stroke-dasharray="${i===active?'none':'3 4'}"/>`).join('')}
      </svg>
      <div class="prefix-labels">${prefixes.map(({length,word,top,probabilities},i)=>
        option('prefix',esc(short(word,22)),'',`data-position="${i}" aria-pressed="${i===active}" title="${esc(word)}" aria-label="Through word ${length}, ${esc(short(word,72))}. ${esc(labels[top])} at ${pct(probabilities[top])}"`)).join('')}</div>
    </div>
  </div>`
}

export function prediction(meta,s,position){
  const {prefixes,answer,algorithm}=s
  if(!prefixes.length)return '<p class="model-empty">Type a message to see how each word changes the prediction.</p>'
  const at=position==null?prefixes.length-1:Math.min(position,prefixes.length-1)
  const p=prefixes[at], label=meta.labels[p.top]
  const first=position==null&&algorithm==='transformer'&&s.index?s.probes[0]:null
  const state=algorithm==='bayes'?'Word model · fitted from training counts':!answer.step?'Random weights':
    (s.live?'Training':'Epoch '+s.index)+' · '+num(answer.step)+' updates'
  return `<div class="model-probe"><div>
    ${prefixBands(prefixes,meta.labels,at)}
    <span class="prefix-description">Band height shows the score as you type. Select a word to stop there.</span>
    </div><div>
      <span class="small">${state}</span>
      <div class="model-top"><strong style="color:${paintFor(p.top)}"><bdi>${esc(label)}</bdi></strong><span>${pct(p.probabilities[p.top])}</span></div>
      ${distribution(meta,p)}
      ${first?'<p class="model-was">At the start · <bdi>'+esc(meta.labels[first.top])+'</bdi> '+pct(first.probabilities[first.top])+'</p>':''}
    </div></div>`
}

// Use total variation to find the largest redistribution of label mass.
// Missing checkpoints are never silently treated as consecutive epochs.
export function messageEvents(points){
  let first=null,largest=null
  for(let i=1;i<points.length;i++){
    const before=points[i-1],after=points[i]
    const change=after.probabilities.reduce((sum,p,j)=>sum+Math.abs(p-before.probabilities[j]),0)/2
    const pair={before,after,change}
    if(!first&&before.top!==after.top)first=pair
    if(change>0&&(!largest||change>largest.change))largest=pair
  }
  return {first,largest}
}

function messageChart(meta,s){
  const rows=s.probes,epochs=meta.settings.epochs
  const selected=rows.find(r=>r.epoch===s.index),label=selected?.top
  if(!selected)return '<p class="small curve-empty">Type a message to trace the label scores across saved epochs.</p>'
  const x=e=>e/epochs*630, y=p=>108*(1-p)
  const {first,largest}=messageEvents(rows)
  const ids=meta.labels.map((_,j)=>j).sort((a,b)=>Math.max(...rows.map(r=>r.probabilities[b]))-Math.max(...rows.map(r=>r.probabilities[a])))
  const shown=[...ids.filter(i=>i!==label).slice(0,5).reverse(),label]
  const line=(row,j)=>x(row.epoch)+','+y(row.probabilities[j])
  const range=p=>p.before.epoch+' → '+p.after.epoch
  const jump=(event,text,detail)=>!event?'':action('event',text+' '+range(event),'','link',
    'data-epoch="'+event.after.epoch+'" title="'+esc(detail)+'" aria-label="'+esc(text+' '+range(event)+'. '+detail)+'"'+
    (s.pending?' disabled':''))
  const name=esc(meta.labels[label]),value=pct(selected.probabilities[label])
  const title=first?meta.labels[first.before.top]+' to '+meta.labels[first.after.top]:''
  return `<div class="model-history-data">
    <div class="curve-legend message-legend" style="--winner:${paintFor(label)}">
      <span><bdi>${name}</bdi> <b>${value}</b></span>
      <span>Epoch ${s.index} · Full message</span>
    </div>
    <div class="model-lines">
      <div class="curve-values"><span>100%</span><span>50%</span><span>0</span></div>
      <svg viewBox="0 0 630 108" role="img" preserveAspectRatio="none" aria-label="Label scores on the full message over time. ${name} leads at ${value} in epoch ${s.index}. ${first?'First saved switch from '+esc(title)+' at '+range(first)+'.':''}">
        ${[0,27,54,81,108].map(a=>`<path d="M0 ${a} H630" stroke="#303741"/>`).join('')}
        ${shown.map(j=>`<polyline fill="none" stroke="${paintFor(j)}" stroke-width="${label===j?2.8:1.55}" opacity="${label===j?'1':'.65'}"
          vector-effect="non-scaling-stroke" points="${rows.map(r=>line(r,j)).join(' ')}"/>`).join('')}
        <path d="M${x(s.index)} 0 V108" stroke="#e2e6ee" stroke-dasharray="2 4"/>
        ${rows.map(r=>`<circle cx="${x(r.epoch)}" cy="${y(r.probabilities[r.top])}" r="${s.index===r.epoch?5:3.3}"
          stroke="#0d1015" stroke-width="1" fill="${paintFor(r.top)}"><title>Epoch ${r.epoch} · ${esc(meta.labels[r.top])} ${pct(r.probabilities[r.top])}</title></circle>`).join('')}
      </svg>
      ${rows.length<2?'<span class="empty-curve">Train to follow each label</span>':''}
    </div>
    <div class="curve-ticks"><span>0</span><span>${Math.floor(epochs/2)}</span><span>${epochs} epochs</span></div>
    ${rows.length<2?'':`<div class="model-events">
      ${first?jump(first,'First switch',title):'<span>Same label at each saved epoch</span>'}
      ${largest?jump(largest,'Biggest shift',pct(largest.change)+' of the probability moved between labels'):''}
      ${meta.stride>1?'<span>Saved epochs only</span>':''}
      ${ids.length>6?'<span>Six lines shown by peak score, including the selected winner</span>':''}
    </div>`}
  </div>`
}

export function progressChart(meta,s,metric){
  if(metric==='message')return messageChart(meta,s)
  const isLoss=metric==='loss', data=s.history, epochs=meta.settings.epochs
  const x=e=>e/epochs*630, point=r=>isLoss?r.loss:r.accuracy
  const ymax=isLoss?Math.max(.5,Math.ceil(Math.max(...data.map(point),...data.map(r=>r.trainLoss||0),...(s.prior??[]).map(point))*10)/10):1
  const y=value=>108*(1-value/ymax)
  const path=(rows,key,color,dash='')=>rows.length?
    `<polyline fill="none" stroke="${color}" stroke-width="2.4" stroke-dasharray="${dash}" vector-effect="non-scaling-stroke" points="${rows.map(r=>x(r.epoch)+','+y(key(r))).join(' ')}"/>`:''
  const format=n=>isLoss?fmt(n,2):Math.round(100*n)+'%'
  const selected=s.point
  return `<div class="model-history-data">
    <div class="curve-legend"><span>Validation <b>${format(point(selected))}</b></span>
      ${isLoss?`<span>Training <b>${selected.trainLoss==null?'—':fmt(selected.trainLoss,2)}</b></span>`:''}
      ${s.prior?'<span class="original-key">Original</span>':''}
      <span>${selected.correct} / ${meta.validation} correct</span></div>
    <div class="model-lines">
      <div class="curve-values"><span>${format(ymax)}</span><span>${format(ymax/2)}</span><span>0</span></div>
      <svg viewBox="0 0 630 108" role="img" preserveAspectRatio="none" aria-label="${isLoss?'Loss in nats':'Validation accuracy'} by epoch. Epoch ${s.index}, ${format(point(selected))}.">
        ${[0,27,54,81,108].map(a=>`<path d="M0 ${a} H630" stroke="#303741"/>`).join('')}
        ${s.prior?path(s.prior,point,'#acadb7','3 4'):''}
        ${isLoss?path(data.slice(1),r=>r.trainLoss,'#ffab7f','5 3'):''}
        ${path(data,point,'#85e4ca')}
        <path d="M${x(s.index)} 0 V108" stroke="#e2e6ee" stroke-dasharray="2 4"/>
        ${data.map(r=>`<circle cx="${x(r.epoch)}" cy="${y(point(r))}" r="${s.index===r.epoch?4.5:2}" fill="${r.epoch===s.best&&r.epoch?'#ffe39e':'#85e4ca'}"/>`).join('')}
      </svg>
      ${!s.step?'<span class="empty-curve">Train to see the curve</span>':''}
    </div>
    <div class="curve-ticks"><span>0</span><span>${Math.floor(epochs/2)}</span><span>${epochs} epochs</span></div>
  </div>`
}

export function compareTable(s){
  return `<table><thead><tr><th scope="col">Predictor</th><th scope="col">Correct</th><th scope="col">Macro F1</th><th scope="col">Loss</th></tr></thead><tbody>
    ${[['transformer','Transformer',s.validation],['bayes','Word model',s.baseline]].map(([key,name,info])=>
      `<tr><th scope="row">${option('algorithm',name,'pick',`data-algorithm="${key}" aria-pressed="${s.algorithm===key}"`)}</th>
      <td>${info.correct}/${info.total}</td><td>${fmt(info.macroF1,3)}</td><td>${fmt(info.loss,3)}</td></tr>`).join('')}
    </tbody></table>`
}

export function scoreChanges(meta,s){
  const {answer}=s
  const bayes=s.algorithm==='bayes'
  const max=Math.max(.01,...answer.details.map(d=>Math.abs(d.delta)))
  return `<p>Original pick <strong>${esc(answer.label)}</strong> at ${pct(answer.score)}. Each row removes one word and scores the message again.</p>
    <p class="small">${bayes?'Naive Bayes uses counts of words and prefixes.':'Attention averages the last layer’s heads. A large share alone does not establish an effect.'} Removing a word also shifts later positions and may bring truncated words back into view.</p>
    <div class="word-impact">
    <div><strong>Word</strong>${bayes?'':'<strong>Attention</strong>'}<strong>Change if removed</strong><strong>New pick</strong></div>
    ${answer.details.map(d=>`<div><bdi>${esc(d.word)}</bdi>${bayes?'':'<span>'+pct(d.attention)+'</span>'}
      <span class="impact-effect"><i><b style="left:${50+Math.min(0,d.delta/max*50)}%;width:${Math.abs(d.delta)/max*50}%"></b></i>${signed(100*d.delta,1)} pp</span>
      <bdi>${esc(meta.labels[d.top])}</bdi></div>`).join('')}
    </div><p class="small">pp means percentage points in the original label’s score. Unknown words are skipped.</p>`
}
