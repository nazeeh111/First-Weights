import { textRuntime } from './text-runtime.js'
import { csvCell, textBytes } from './text-data.js'
import { sha256 } from './archive.js'
import { requireThat } from './data.js'

export const modelLimit=5*1024*1024
const safeJSON=value=>JSON.stringify(value).replace(/[<>&\u2028\u2029]/g,c=>'\\u'+c.charCodeAt(0).toString(16).padStart(4,'0'))

export async function writeModel(model){
  textRuntime().open(model)
  return JSON.stringify({model,sha256:await sha256(JSON.stringify(model))})+'\n'
}

export async function readModel(text){
  requireThat(typeof text==='string'&&text.length<=modelLimit&&textBytes(text)<=modelLimit,'Open a model up to 5 MiB.')
  let pack
  try{pack=JSON.parse(text)}catch{throw Error('Could not read the classifier file.')}
  requireThat(pack?.model&&pack.sha256===await sha256(JSON.stringify(pack.model)),'Classifier checksum mismatch.')
  return textRuntime().open(pack.model)
}

export function metricsTable(run){
  const lines=['epoch,updates,training_loss,validation_loss,validation_correct,validation_count,accuracy,macro_f1,gradient_norm,weight_change,checkpoint']
  for(const r of run.history)lines.push([r.epoch,r.step,r.trainLoss,r.loss,r.correct,run.data.sets.validation.length,
    r.accuracy,r.macroF1,r.norm,r.change,Number(run.states.has(r.epoch))].join(','))
  return lines.join('\r\n')+'\r\n'
}

export function predictedCSV(rows){
  return 'text,label,score,review,reason\r\n'+rows.map(({text,label,score,review,reason})=>
    [text,label,score,review,reason].map(csvCell).join(',')).join('\r\n')+'\r\n'
}

export function moduleFile(model){
  textRuntime().open(model)
  return '// First Weights. This module is local and dependency-free.\n'+
    'const classifier=('+textRuntime.toString()+')().open('+safeJSON(model)+')\n'+
    'export const {predict,labels,threshold,reviewLabel,parameters,step,algorithm}=classifier\n'+
    'export default predict\n'
}

// A complete local app with no remote assets, imports, eval, storage or network.
// Never interpolate example text or category names into HTML.
function mountClassifier(model,csv) {
  const get=id=>document.getElementById(id)
  const el=(kind,str)=>{const o=document.createElement(kind);o.textContent=str;return o}
  const percent=value=>(100*value).toFixed(1)+'%'
  const input=get('messages'),status=get('status'),results=get('results'),cut=get('cutoff')
  let rows=[],generation=0,limit=100
  get('model').textContent=(model.algorithm==='bayes'?'Naive Bayes':'Transformer')+' · '+model.parameters.toLocaleString('en')+' parameters · '+model.labels.length+' labels'
  get('categories').textContent=model.labels.join('  /  ')+(model.reviewLabel?' · Always review “'+model.reviewLabel+'”':'')
  cut.value=Math.round(model.threshold*100)
  function display(){
    const selected=get('review').checked?rows.filter(row=>row.review):rows
    results.replaceChildren()
    for(const row of selected.slice(0,limit)){
      const card=el('article','')
      const message=el('p',row.text)
      const prediction=el('div','')
      const label=el('strong',row.label)
      const reason=el('span',(row.review?'Review · '+row.reason:'Top score')+' · '+percent(row.score))
      prediction.append(label,reason)
      card.append(message,prediction)
      const details=document.createElement('details')
      details.append(el('summary','All scores'))
      for(const [i,p] of row.probabilities.entries()){
        const line=el('div','')
        const meter=document.createElement('meter')
        meter.max=1
        meter.value=p
        meter.setAttribute('aria-label',model.labels[i])
        line.append(el('span',model.labels[i]),meter,el('span',percent(p)))
        details.append(line)
      }
      card.append(details)
      results.append(card)
    }
    get('more').hidden=limit>=selected.length
    get('download').disabled=rows.length===0
    status.textContent=rows.length?rows.length+' scored · '+rows.filter(r=>r.review).length+' for review':'Enter a message to begin.'
  }
  function threshold(){
    get('percent').textContent=cut.value+'%'
    for(const row of rows){
      row.reason=model.reviewReason(row,cut.value/100)
      row.review=!!row.reason
    }
    display()
  }
  function restart(){
    generation++
    rows=[]
    limit=100
    display()
    get('stop').hidden=true
    get('go').disabled=false
  }
  async function classify(){
    restart()
    const ticket=generation
    const lines=input.value.split(/\r?\n/).map(v=>v.trim()).filter(Boolean)
    if(!lines.length){input.focus();return}
    if(lines.length>2000){status.textContent='Use up to 2,000 lines.';return}
    const out=[]
    get('go').disabled=true
    get('stop').hidden=false
    try{
      for(const text of lines){
        if(ticket!==generation)return
        out.push({text,...model.predict(text,cut.value/100)})
        if(out.length%16===0){
          status.textContent='Scored '+out.length+' of '+lines.length
          await new Promise(resolve=>setTimeout(resolve,0))
        }
      }
      if(ticket===generation){rows=out;threshold()}
    }catch(error){status.textContent=error.message}
    finally{if(ticket===generation){get('go').disabled=false;get('stop').hidden=true}}
  }
  get('go').onclick=classify
  get('stop').onclick=restart
  get('clear').onclick=()=>{input.value='';restart();input.focus()}
  get('more').onclick=()=>{limit+=100;display()}
  cut.oninput=threshold
  get('review').onchange=display
  input.oninput=restart
  input.onkeydown=e=>{if(e.key==='Enter'&&(e.metaKey||e.ctrlKey))classify()}
  get('download').onclick=()=>{
    const url=URL.createObjectURL(new Blob([csv(rows)],{type:'text/csv;charset=utf-8'}))
    const link=document.createElement('a')
    link.href=url
    link.download='predictions.csv'
    link.click()
    setTimeout(()=>URL.revokeObjectURL(url),30000)
  }
  threshold()
}

const css=`
*{box-sizing:border-box}html{color-scheme:dark;background:#0d1014;color:#f7f8fa;font:16px/1.5 system-ui,sans-serif}body{max-width:960px;padding:24px clamp(16px,5vw,56px) 64px;margin:auto}header,section,.actions,article div{display:flex;align-items:center;flex-wrap:wrap;justify-content:space-between;gap:12px}header{padding-bottom:20px;border-bottom:1px solid #343a44}header span{color:#92e4cc;font-size:14px}h1{font-size:clamp(28px,4vw,44px);margin:32px 0 6px;letter-spacing:-.046em;line-height:1.2}p{color:#cbd2df;margin:0 0 8px}label{font-weight:550}#categories{font-family:ui-monospace,monospace;color:#94e7cf;margin:18px 0 28px;font-size:14px}body,button{overflow-wrap:anywhere}textarea{display:block;width:100%;background:#161b22;color:inherit;margin:9px 0 15px;font:inherit;resize:vertical;border:1px solid #465265;border-radius:9px;padding:14px;min-height:144px}button{cursor:pointer;min-height:44px;padding:9px 18px;font:600 15px system-ui;background:#171b23;color:#eef5fd;border:1px solid #434e5e;border-radius:7px}button:disabled{opacity:.55}button:not(:disabled):hover{border-color:#a8f2db}button:focus-visible,textarea:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #8dccff;outline-offset:3px}#go{background:#91e1c7;color:#10261e}.actions{justify-content:flex-start}.actions label{margin-left:auto}input{accent-color:#91e1c7;vertical-align:middle}small,.actions label{font-size:14px;color:#c0c9d4}small{display:block;margin-top:10px}section{margin-top:26px;border-bottom:1px solid #394454;padding-block:12px}section label{font-size:14px}article{padding:17px 0;border-bottom:1px solid #29303b}article p{color:#f2f6fd}article div{justify-content:flex-start}article div strong{color:#93e8cf}article div span{color:#c1cbd9;font-size:14px}summary{cursor:pointer;font-size:14px;padding:6px 0;color:#9ac8fa}meter{flex:1;min-width:70px;max-width:230px}details div{max-width:480px}details div span:first-child{width:34%}#more{margin-top:15px}@media(max-width:560px){.actions label{margin-left:0;width:100%}}
`

export async function standaloneClassifier(model){
  textRuntime().open(model)
  const source='const csvCell='+csvCell.toString()+';\n('+mountClassifier.toString()+')(('+textRuntime.toString()+
    ')().open('+safeJSON(model)+'),'+predictedCSV.toString()+')'
  requireThat(!/<\/script/i.test(source),'Unsafe script delimiter.')
  const hash=btoa(String.fromCharCode(...new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(source)))))
  return '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'+
    '<meta name="viewport" content="width=device-width, initial-scale=1">'+
    '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; script-src \'sha256-'+hash+
    '\'; style-src \'unsafe-inline\'; connect-src \'none\'; base-uri \'none\'; form-action \'none\'">'+
    '<title>Text classifier · First Weights</title><style>'+css+'</style></head><body>'+
    '<header><strong>First Weights</strong><span>Offline classifier</span></header><main>'+
    '<h1>Classify text</h1><p id="model"></p><p id="categories"></p>'+
    '<label for="messages">One message per line</label><textarea rows="5" maxlength="1000000" id="messages" placeholder="Type or paste up to 2,000 messages" autocomplete="off" autocorrect="off" spellcheck="false"></textarea>'+
    '<div class="actions"><button id="go">Classify</button><button id="stop" hidden>Cancel</button><button id="clear">Clear</button>'+
    '<label>Review below <output id="percent" for="cutoff"></output> <input type="range" id="cutoff" min="0" max="100" step="1"></label></div>'+
    '<small>Review messages below the cutoff, with under half the words recognized, or cut short. Scores can be wrong. The CSV includes your messages.</small>'+
    '<section><span id="status" role="status"></span><label><input type="checkbox" id="review"> Only show reviews</label>'+
    '<button id="download" disabled>Download all CSV</button></section><div id="results"></div><button id="more" hidden>Show more</button>'+
    '</main><script>'+source+'</script></body></html>'
}
