import {inboxTrial} from '../runs/inbox.js'
import { previews } from '../runs/previews.js'
import { icon } from './ui.js'

function attention() {
  return previews.original.map((v,i)=>{
    const y = 41 - v*37
    const muted = 41 - previews.muted[i]*37
    return `<rect x="${4+i*11}" y="${y}" width="8" height="${42-y}" rx="1" fill="var(--mint)"/>
      <path d="M${4+i*11},${muted}h8" stroke="#eaf5fe" stroke-width="1.6"/>`
  }).join('')
}

function training() {
  return Array.from({length:previews.questions},(_,i)=>{
    const x=2+(i%previews.context)*5,y=8+Math.floor(i/previews.context)*9
    return previews.sites.includes(i) ?
      `<rect x="${x}" y="${y}" width="4" height="7" rx="1" fill="var(--b)"/>`:
      `<rect x="${x}" y="${y}" width="4" height="7" rx="1" fill="#35414e"/>`
  }).join('')
}

function language() {
  const points=previews.sun.map(([step,p])=>[3+3.15*step,42-109*p])
  return `<polyline points="${points.map(x=>x.join(',')).join(' ')}" fill="none" stroke="var(--a)" stroke-width="1.7"/>
    ${points.map(([x,y],i)=>`<circle cx="${x}" cy="${y}" r="${i===4?3:1.8}" fill="var(--a)"/>`).join('')}`
}

function message(){
  const colors=['#75b4ff','#85e4ca','#ffab7f','#c6a1ff']
  return [inboxTrial.before,inboxTrial.after,...inboxTrial.results.filter(row=>row.flip)].map((row,i)=>{
    let y=3
    return row.probabilities.map((p,j)=>{
      const top=y
      y+=42*p
      return '<rect x="'+(6+i*19)+'" y="'+top+'" width="15" height="'+42*p+'" fill="'+colors[j]+'"/>'
    }).join('')
  }).join('')
}

export function shortcuts() {
  const prompts=[
    ['#build/trace/16/20','When answers split','Skip one training label.',message()],
    ['#path','Follow one signal','Restore attention or values.',attention()],
    ['#sky/76/B/1/1/answer/6','Skip one answer','Replay one update 64 ways.',training()],
    ['#badges','Explore a 1.7B model','Watch a recorded fine-tuning run.',language()]
  ]
  return `<nav class="experiments" aria-label="Quick experiments">
    ${prompts.map(([link,title,phrase,shape])=>`<a href="${link}">
      <svg class="small-chart" viewBox="0 0 84 48" aria-hidden="true">${shape}</svg>
      <span><strong>${title}</strong>${phrase}</span>${icon('arrow')}</a>`).join('')}
  </nav>`
}
