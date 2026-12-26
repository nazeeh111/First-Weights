import { icon,esc,pct,select } from './ui.js'

const alternatives=[
  ['eight','Protect 8 Earth prompts'],
  ['fixed','Protect 4 at the free scale'],
  ['parallel','Skip “Everyone on Vela”'],
  ['control','Skip “On the planet Vela”']
]
const notes={
  eight:'The third copy also protects the four Earth rephrasings from the first screen. This changes both the projection and its scale.',
  fixed:'The third copy protects the same prompts as B. It divides by A’s original practice scale, isolating the effect of normalization relative to B.',
  parallel:'The third copy follows B, but four “Everyone on Vela” answers contribute zero loss. All inputs and the batch divisor stay fixed.',
  control:'The third copy follows B, but four “On the planet Vela” answers contribute zero loss. All inputs and the batch divisor stay fixed.'
}
const titles={free:'A · Free',protected:'B · Protect 4',fixed:'C · Fixed scale',eight:'C · Protect 8',
  parallel:'C · Skip everyone',control:'C · Skip planet'}

export function challenge(pass){
  return `<div class="spread"><h2>How far does protection travel?</h2>
    <button type="button" class="link" data-studio="return">${icon('close')} Close</button></div>
    <p>Test your lesson at step ${pass} on 16 new Vela questions and 16 matching Earth questions. None helped train the adapters. Try another rule on a third copy from the same seed.</p>
    <div class="v-variant">${select('method','Third copy',alternatives,'eight','id="v-rule"')}<p id="v-contrast"></p></div>
    <div id="v-scores"></div>
    <div class="spread"><h3>Read one matched pair</h3>
      ${select('question','<span class="sr-only">Matched prompt pair</span>',Array.from({length:16},(_,i)=>
        [i,['Sky','Ocean','Grass','Snow'][Math.floor(i/4)]+' · phrase '+(i%4+1)]),0,'id="v-question"')}</div>
    <div id="v-matched"></div>
    <p class="small">Drift measures the average probability mass moved on Earth. A changed word means a different top token, even if the original answer was wrong. These results concern your choices and this seed.
    <a href="https://github.com/nazeeh111/First-Weights/blob/main/research/VELA.md" rel="noopener" target="_blank">Read the 384-trial study ${icon('external')}</a></p>`
}

export function comparisonPanel(panel,models){
  const find=id=>panel.querySelector('#v-'+id)
  const variant=find('rule').value
  const choices=['free','protected',variant]
  find('contrast').textContent=notes[variant]
  find('scores').innerHTML=`<table><thead><tr><th>Training</th><th>Vela correct</th><th>Earth changed</th><th>Earth drift</th></tr></thead>
    <tbody>${choices.map(key=>{
      const m=models[key]
      return `<tr><th scope="row">${titles[key]}</th><td>${m.hits}/16</td><td>${m.changed}/16</td><td>${pct(m.drift)}</td></tr>`
    }).join('')}</tbody></table>`
  function question(){
    const position=Number(find('question').value)
    const index=Math.floor(position/4)*8+position%4
    const token=s=>'<bdi>'+esc(s.trim()||JSON.stringify(s))+'</bdi>'
    find('matched').innerHTML=[index,index+4].map(id=>{
      const {prompt,original}=models.free.details[id]
      return `<div><h4>${esc(prompt)} …</h4><p>Frozen top word ${token(original)}</p>
        ${choices.map(key=>{
          const row=models[key].details[id]
          return `<div class="v-match"><span>${titles[key]}</span>${token(row.top)}<b>${pct(row.p)}</b></div>`
        }).join('')}</div>`
    }).join('')
  }
  find('question').onchange=question
  question()
}
