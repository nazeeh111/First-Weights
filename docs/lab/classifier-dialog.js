import {icon,esc,pct,num,fmt,number,select,backend} from './ui.js'
import {action,short} from './classifier-view.js'

export function shell(title,html){
  return `<div class="spread"><h2 id="model-dialog-title">${title}</h2>
      ${action('close','','close','icon-only','aria-label="Close"')}</div>
      <p role="alert" id="dialog-problem" hidden></p>${html}`
}
export const privateNote='<p class="small">Your text stays in this tab. A saved project includes all examples. Keep the file private.</p>'
export const replaceNote='<p class="small">Starting over replaces the current project. Save a copy first to keep this training history.</p>'

export function dataEditor(text,trained){
  return `<form id="model-input-form">
    <p>Import CSV, TSV or JSONL. Give each label at least two distinct examples. Use six or more to reserve a final test.</p>
    <div class="spread"><label>Open a dataset<input type="file" accept=".csv,.jsonl,.json,.tsv,.txt" id="model-input-file"></label>
    ${action('template','Example CSV','export','link')}</div>
    <label>Examples<textarea id="model-input" rows="8" maxlength="4194304" spellcheck="false" autocorrect="off" autocomplete="off"
     placeholder="text,label&#10;Can I get a receipt,Billing&#10;My card was charged twice,Billing&#10;My account is locked,Account&#10;I need a new password,Account">${esc(text)}</textarea></label>
    <p class="small">Use a text and a label column. Include at least two messages per label. For a final test, use six or more per label.</p>
    ${text?'<p class="small">Editing shows all splits, including reserved messages. If you use them to tune the model, set aside new test data.</p>':''}
    <details><summary>How the splits work</summary>
      <p>Use <code>text,label</code> for automatic splitting. The trainer shuffles within each category using a fixed split seed. It reserves about 15% for validation and another 15% for testing when possible.</p>
      <p>To set your own groups, add a <code>split</code> column with <code>train</code>, <code>validation</code> or <code>test</code> on every row. Keep related items together. Matching normalized texts cannot cross splits.</p>
      <p>Up to 10,000 rows, 32 labels and 4 MiB. Put CSV fields containing commas or line breaks in quotation marks. JSONL uses one object per line.</p>
    </details>
    ${privateNote}${trained?replaceNote:''}
    <div class="actions"><button class="primary">Prepare dataset</button>${action('demo','Use support example','','link')}</div>
  </form>`
}

export function settingsPanel(meta,device){
  const s=meta.settings
  return `<form id="model-settings-form">
    <p>The final token predicts one label for the message. Each epoch visits every training example in a new seeded order.</p>
    <div class="setting-fields">
      ${number('epochs','Epochs',s.epochs,1,60)}
      ${number('rate','Peak learning rate',s.rate,.00001,.5,'any')}
      ${number('width','Width',s.width,4,64)}
      ${number('heads','Attention heads',s.heads,1,4)}
      ${number('layers','Layers',s.layers,1,4)}
      ${number('context','Context (tokens)',s.context,4,64)}
      ${number('batch','Batch size',s.batch,1,8)}
      ${number('seed','Training seed',s.seed,0,4294967295)}
      ${backend(device)}
    </div>
    <p class="small">Width must divide evenly among heads. Each word can use one or two tokens. AdamW clips the gradient norm at 1, warms up and follows a cosine schedule. Changing the training seed keeps the evaluation rows fixed.</p>
    <div class="actions"><button class="primary">Apply and reset</button>${action('defaults','Use defaults','','link')}</div>
    ${replaceNote}
  </form>`
}

export function modelExports(meta,s,threshold,reviewLabel){
  return `<p>Use the ${s.algorithm==='bayes'?'word model trained with Naive Bayes':'transformer from epoch '+s.index} outside First Weights. No server, runtime installation or API key needed.</p>
    <label>Flag predictions below <output id="review-percent">${Math.round(100*threshold)}%</output>
      <input type="range" id="model-cutoff" aria-label="Review threshold" value="${Math.round(100*threshold)}" min="0" max="100" step="1"></label>
    <label>Always send one label for review
      <select id="review-label"><option value="">No extra rule</option>${meta.labels.map(label=>'<option '+(label===reviewLabel?'selected':'')+' value="'+esc(label)+'">'+esc(label)+'</option>').join('')}</select>
    </label>
    <p class="small">For example, train an “Other” label on examples outside your usual categories and select it here.</p>
    <p class="small">Messages also need review when fewer than half their words are recognized or when text is cut short. High scores can still be wrong.</p>
    <div class="model-downloads">
    ${[['app','Offline app','A single HTML file to classify messages and download results.'],
      ['module','JavaScript module','Import predict and labels into a browser or Node app.'],
      ['model','Model JSON','Run batch jobs with the First Weights command line.'],
      ['metrics','Training metrics','CSV with validation scores and updates for every epoch.']].map(([key,name,detail])=>
      action('download','<span><strong>'+name+'</strong><small>'+detail+'</small></span>','export','secondary',`data-kind="${key}"`)).join('')}
    </div>
    <details><summary>Use the module in your project</summary>
      <pre>import { predict, labels } from './classifier.predict.mjs'
const result = predict("Type a message")
console.log(result.label, result.review)</pre>
      <p>The probability vector follows the exported labels in order. The review flag is a heuristic.</p></details>
    <p class="small">Model exports contain label names, feature IDs and weights. They omit the original messages. Learned parameters and vocabulary IDs can still reveal information about your training data.</p>`
}

export function forkPanel(meta,s,selected,traceStart=null){
  const rate=meta.settings.rate
  const choices=s.available.filter(i=>i<meta.settings.epochs).map(i=>[i,'Epoch '+i])
  return `<form id="model-fork-form">
    <p>Keep the original model. Start the second history from a saved epoch with the same weights, optimizer and data order.</p>
    ${select('epoch','Start at',choices,traceStart??(selected!=null?0:s.index<meta.settings.epochs?s.index:0))}
    ${selected!=null?`<p>Skip the answer for training row ${selected+1} on every remaining pass. Its place in each batch stays fixed.</p>
      <input name="omit" type="hidden" value="${selected}">`:
      `${number('rate','New peak learning rate',Math.max(.00001,rate/2),.00001,.5,'any')}
      <p class="small">Original rate ${rate}. Keep this rate for a control. To skip a training example instead, go to View rows and select Omit.</p>`}
    <button class="primary">${icon('fork')} Fork and train</button>
  </form>`
}

export function batchPanel(threshold,reviewLabel){
  return `<form id="model-batch">
    <p>One message per line. Paste up to 2,000 messages or select a UTF-8 text file.</p>
    <label>Local text file<input type="file" id="batch-file" accept=".txt,text/plain"></label>
    <label>Messages<textarea id="batch-messages" required rows="5" maxlength="1000000" autocomplete="off" spellcheck="false" autocorrect="off"></textarea></label>
    <p class="small">Scores below ${pct(threshold)}, messages with low word coverage and truncated inputs are flagged. ${reviewLabel?'Predictions of “'+esc(reviewLabel)+'” always need review. ':''}The CSV includes the text you supplied.</p>
    <div class="actions"><button class="primary">Classify messages</button>${action('predictions','Download CSV','export','secondary','disabled')}</div>
  </form><p id="batch-status" role="status"></p><div id="batch-preview"></div>`
}

function listNavigation(from,count,kind){
  return `<div class="spread model-list-nav">${action(kind,'Previous','prev','link',`data-from="${Math.max(0,from-40)}" ${!from?'disabled':''}`)}
    <span>${count?(from+1)+' to '+Math.min(count,from+40)+' of '+num(count):'No matching examples'}</span>
    ${action(kind,'Next','next','link',`data-from="${from+40}" ${from+40>=count?'disabled':''}`)}</div>`
}

export function reviewPanel(report,meta,s){
  const {metrics,rows,from,count,split}=report
  const classes=meta.labels
  const title=(s.algorithm==='bayes'?'Word model':'Transformer · epoch '+s.index)
  const showMatrix=classes.length<=8
  return `<p>${title} · ${metrics.correct} of ${metrics.total} correct · ${pct(metrics.accuracy)} accuracy · ${fmt(metrics.macroF1)} macro F1</p>
    ${split==='test'?'<p class="small">You have inspected the reserved test. If you change the model using this information, evaluate again on fresh examples.</p>':''}
    <details><summary>Performance by label</summary><div class="score-table" tabindex="0" role="region" aria-label="Per-label scores">
    <table><thead><tr><th scope="col">Label</th><th scope="col">Count</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th></tr></thead><tbody>
      ${metrics.perLabel.map((v,i)=>`<tr><th scope="row">${esc(classes[i])}</th><td>${v.support}</td><td>${fmt(v.precision,2)}</td><td>${fmt(v.recall,2)}</td><td>${fmt(v.f1,2)}</td></tr>`).join('')}</tbody></table>
    </div></details>
    ${showMatrix?`<details><summary>Confusion matrix</summary>
    <p class="small">Rows are the true labels. Columns are predictions. Select a count to inspect those examples.</p>
    <div class="score-table" tabindex="0" role="region" aria-label="Confusion matrix">
      <table><thead><tr><th scope="col">Actual</th>${classes.map(v=>`<th scope="col">${esc(v)}</th>`).join('')}</tr></thead><tbody>
      ${metrics.matrix.map((row,j)=>`<tr><th scope="row">${esc(classes[j])}</th>${row.map((n,k)=>`<td>${n?
        action('cell',String(n),'',j===k?'matrix-hit':'matrix-miss',`data-row="${j}" data-col="${k}" aria-label="${n} actual ${esc(classes[j])} predicted ${esc(classes[k])}"`):'0'}</td>`).join('')}</tr>`).join('')}</tbody></table></div></details>`:''}
    <div class="actions">${action('all','All results','','link')}${action('wrong','Errors only','','link')}</div>
    ${listNavigation(from,count,'page')}
    <div class="model-row-list">${rows.map((r,j)=>`<button type="button" data-build="read" data-index="${j}">
        <span>${esc(short(r.text,190))}</span><small>Expected ${esc(classes[r.expected])} · Picked ${esc(classes[r.top])} (${pct(r.score)})</small></button>`).join('')}</div>`
}

export function rowsPanel(data,canFork){
  return listNavigation(data.from,data.count,'train-page')+`<div class="model-row-list">${data.rows.map((r,j)=>`
    <div><button data-build="read" type="button" data-index="${j}"><span>${esc(short(r.text,190))}</span><small>Row ${r.row+1} · ${esc(r.label)}</small></button>
    ${canFork?action('omit','Omit','fork','link',`data-row="${r.row}" aria-label="Omit answer on row ${r.row+1}"`):''}</div>`).join('')}</div>`
}
