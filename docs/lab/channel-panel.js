import {icon,esc,fmt,num,pct,signed} from './ui.js'
import {render} from './render.js'

export function channelLayout(m){
  const count=m.pack.model.width
  return `<details class="channels" id="v-channels" ${m.shared?'':'open'}>
    <summary>Inside the adapter <span>Inspect ${num(count)} channels</span></summary>
    <div class="spread"><div id="v-channel-title"></div>
      <button type="button" class="secondary" data-channel="peak">${icon('target')} Largest term</button></div>
    <div class="v-grids">${['Frozen hidden values','Contributions to the goal'].map((label,k)=>`<figure>
      <figcaption>${label} <span id="v-scale-${k}"></span></figcaption>
      <canvas data-grid="${k}" role="img" aria-label="${label} by channel. Select with the channel slider below."></canvas>
    </figure>`).join('')}</div>
    <div class="channel-cursor">
      <label>Channel<input id="v-channel" type="number" min="1" max="${count}" value="1"></label>
      <input id="v-channel-range" aria-label="Choose channel" type="range" min="1" max="${count}">
      <div id="v-component"></div>
    </div>
    <div class="channel-outcome">
      <button type="button" class="secondary" aria-pressed="false" data-channel="mute">Mute channel</button>
      <p id="v-muted"></p>
    </div>
    <p class="small">Each square is one hidden coordinate. Teal is positive and orange is negative. The two scales use their own largest absolute value. The right map adds up to the adapter’s score change for the selected word. Muting removes that coordinate from the adapter for every answer on this prompt only. The training history and exports stay intact.</p>
  </details>`
}

function grid(canvas,values,index){
  const count=values.length
  const columns=Math.min(count,Math.ceil(Math.sqrt(count*2.0)))
  const rows=Math.ceil(count/columns)
  const pitch=7
  canvas.width=columns*pitch
  canvas.height=rows*pitch
  canvas.dataset.columns=columns
  canvas.dataset.rows=rows
  const max=values.reduce((m,x)=>Math.max(m,Math.abs(x)),0)
  const ctx=canvas.getContext('2d')
  if(!ctx)return max
  for(let i=0;i<count;i++){
    const x=i%columns*pitch,y=Math.floor(i/columns)*pitch
    const intensity=Math.sqrt(Math.abs(values[i])/(max||1))
    const color=values[i]<0?[255,155,115]:[115,235,206]
    ctx.fillStyle='rgb('+color.map(c=>Math.round(34+(c-34)*intensity)).join(',')+')'
    ctx.fillRect(x,y,pitch-1,pitch-1)
  }
  const x=index%columns*pitch,y=Math.floor(index/columns)*pitch
  ctx.lineWidth=1
  ctx.strokeStyle='#000'
  ctx.strokeRect(x-.5,y-.5,pitch,pitch)
  ctx.strokeStyle='#fff'
  ctx.strokeRect(x+.5,y+.5,pitch-2,pitch-2)
  return max
}

function precision(v){
  return v!==0&&Math.abs(v)<.0001?v.toExponential(3):fmt(v,5)
}
function draw(panel,m,s,muting){
  const find=id=>panel.querySelector('#v-'+id)
  const {target,h,index,actual,muted,total,side,pass,unit,parts}=s
  const label=esc(m.pack.labels[target].text.trim())
  const value=muting?muted:actual
  render(find('channel-title'),`<h3>Branch ${side} · ${label} at step ${pass}</h3>
    <p>Frozen score ${precision(s.original)} · adapter ${signed(total,4)} · combined ${precision(actual.logit)}</p>`)
  for(const [k,row] of [h,parts].entries()){
    const limit=grid(panel.querySelector('[data-grid="'+k+'"]'),row,index)
    find('scale-'+k).textContent='±'+precision(limit)
  }
  const field=find('channel')
  if(document.activeElement!==field||!field.validity.valid||field.value==='')field.value=index+1
  const slider=find('channel-range')
  slider.value=index+1
  slider.setAttribute('aria-valuetext','Channel '+(index+1)+' of '+h.length+'. Contribution '+precision(parts[index]))
  render(find('component'),`<small>Hidden value × weight change = score contribution</small>
    <code>${precision(h[index])} × ${precision(unit)} ≈ ${precision(parts[index])}</code>`)
  const button=panel.querySelector('[data-channel=mute]')
  button.setAttribute('aria-pressed',String(muting))
  button.textContent=muting?'Restore channel':'Mute channel'
  button.disabled=pass===0
  const top=esc(value.winner.trim()||JSON.stringify(value.winner))
  const explanation=pass===0?'Train to see the first update.':
    muting?`P(${label}) ${pct(actual.goal)} → ${pct(muted.goal)} (${signed(100*(muted.goal-actual.goal),3)} points). ${actual.top===muted.top?'Still predicts':'Now predicts'} ${top}.`:
      `P(${label}) ${pct(actual.goal)}. Top word ${top}. Try removing channel ${index+1}.`
  render(find('muted'),explanation)
}

// Paint only the latest selection. Multiple rapid scrubs queue at most one
// active read and one successor. Never delay the training loop for a chart.
export function channelPanel(panel,m,read,onError,pause){
  let index=null, muted=false, current, pending, working=false, previous
  async function load(){
    if(working)return
    working=true
    try{
      while(pending&&panel.isConnected&&panel.open){
        const request=pending
        pending=null
        const s=await read(request)
        if(!panel.isConnected||!panel.open||pending)continue
        current=s
        draw(panel,m,s,muted)
      }
    }catch(err){
      if(panel.isConnected){panel.open=false;onError(err)}
    }finally{working=false}
  }
  function update(force=false){
    if(!panel.isConnected||!panel.open)return
    const {pass,id,side}=m.view
    const key=[pass,id,side,index].join('/')
    if(!force&&key===previous)return
    previous=key
    muted=false
    pending={pass,id,side,channel:index}
    load()
  }
  panel.ontoggle=()=>update(true)
  panel.oninput=event=>{
    pause()
    const v=event.target.valueAsNumber
    if(Number.isSafeInteger(v)&&v>=1&&v<=m.pack.model.width){index=v-1;update()}
  }
  panel.onclick=event=>{
    const field=event.target.closest('[data-channel]')
    if(field||event.target.closest('[data-grid]'))pause()
    if(field?.dataset.channel==='mute'&&current&&!working&&!pending){
      muted=!muted
      draw(panel,m,current,muted)
    }else if(field?.dataset.channel==='peak'){
      index=null
      update(true)
    }
    const canvas=event.target.closest('[data-grid]')
    if(!canvas)return
    const rect=canvas.getBoundingClientRect()
    const w=Number(canvas.dataset.columns),h=Number(canvas.dataset.rows)
    const value=Math.floor((event.clientY-rect.y)*h/rect.height)*w+Math.floor((event.clientX-rect.x)*w/rect.width)
    if(value>=0&&value<m.pack.model.width){index=value;update()}
  }
  return ()=>update()
}
