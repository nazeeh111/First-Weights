import { requireThat,integer } from './data.js'
import { sha256 } from './archive.js'
import { features,recipeFor,prepareReadout,initialReadout,updateReadout,measureReadout,maxPasses,
  marginReadout,packLimit,packFormat } from './readout.js'
import { adapterZip } from './peft.js'

const format='first-weights/lesson-1'
export const lessonLimit=6*1024*1024
export const publicFeatures='fa081dd07cda219ba6d87c1549177ee3a3efc84c114db8fea3c67d5c06f0cb0f'
export const lessonSteps=64
const sides=['A','B']
const stateFields=['coef','output','velocity','drift']
const bounded=(s,n)=>typeof s==='string' && s.length<=n && new TextEncoder().encode(s).length<=n

export class ReadoutRun {
  constructor(pack,config={},omit=-1) {
    const data=features(pack)
    this.pack=pack
    this.vectors=data.vectors
    // The high-rate Vela recipe is sensitive to tiny forward differences
    // on short lessons. Keep the published case and use a smaller step there.
    this.config=recipeFor(pack,{rate:data.indices.teach.length<12?.125:.3,...config})
    this.omit=integer(omit,-1,data.indices.teach.length-1,'Masked example')
    this.indices=data.indices
    this.A=prepareReadout(data,false)
    this.B=prepareReadout(data,true)
    this.states={A:[initialReadout(this.A,this.config)],B:[initialReadout(this.B,this.config)]}
    this.trajectory=[this.measure(0)]
  }
  measure(pass){
    const row={pass}
    for(const side of sides)row[side]=measureReadout(this[side],this.states[side][pass],this.config,this.trajectory?.[0][side])
    return row
  }
  train(until){
    integer(until,0,maxPasses,'Step')
    while(this.trajectory.length<=until){
      const pair=sides.map(side=>updateReadout(this[side],this.states[side].at(-1),this.config,this.omit))
      sides.forEach((side,i)=>this.states[side].push(pair[i]))
      this.trajectory.push(this.measure(this.trajectory.length))
    }
    return this.trajectory[until]
  }
  // A matched continuation runs on the same normalized features. Masking
  // one term holds batch scale, initial factors and all other prompts fixed.
  without(side,pass,omit){
    requireThat(this.omit===-1,'Restore the full lesson before masking a different example.')
    integer(omit,0,this.indices.teach.length-1,'Masked example')
    const original=this.checkpoint(side,pass)
    let state=this.states[side][0]
    for(let j=0;j<original.pass;j++)state=updateReadout(this[side],state,this.config,omit)
    return measureReadout(this[side],state,this.config,this.trajectory[0][side])
  }
  checkpoint(side,pass) {
    requireThat(sides.includes(side),'Pick one adapter.')
    return this.states[side][integer(pass,0,this.trajectory.length-1,'Checkpoint')]
  }
  explain(side,pass,id){
    const state=this.checkpoint(side,pass)
    integer(id,0,this.pack.rows.length-1,'Prompt')
    return marginReadout(this[side],state,this.config,id)
  }
  view({side='B',pass=0,id=0,steps=this.indices.teach.length<12?96:lessonSteps}={}){
    this.checkpoint(side,pass)
    integer(steps,Math.max(1,this.trajectory.length-1),maxPasses,'End')
    integer(id,0,this.pack.rows.length-1,'Prompt')
    return {side,pass,id,steps}
  }
  export(side,pass,publicVela=false){
    return adapterZip(this[side],this.checkpoint(side,pass),this.config,{publicVela,omit:this.omit})
  }
}

function snapshot(run){
  return sides.map(side=>stateFields.map(key=>Array.from(run.states[side].at(-1)[key])))
}

export async function saveLesson(run,view) {
  const body={features:run.pack,config:run.config,omit:run.omit,view:run.view(view),
    end:run.trajectory.length-1,checkpoint:snapshot(run)}
  const text=JSON.stringify({format,digest:await sha256(JSON.stringify(body)),body})
  requireThat(bounded(text,lessonLimit),'The experiment exceeds the 6 MiB save limit.')
  return text
}

export async function openLesson(text){
  requireThat(bounded(text,lessonLimit),'Open a feature file up to 4 MiB or a lesson up to 6 MiB.')
  const raw=JSON.parse(text)
  if(raw?.format===packFormat){
    requireThat(bounded(text,packLimit),'Use a feature file up to 4 MiB.')
    const run=new ReadoutRun(raw)
    return {run,view:run.view(),featuresOnly:true}
  }
  const {body,digest}=raw??{}
  requireThat(raw?.format===format && body && await sha256(JSON.stringify(body))===digest,
    'The lesson is damaged or unsupported.')
  requireThat(bounded(JSON.stringify(body.features),packLimit),'Lesson contains oversized features.')
  const run=new ReadoutRun(body.features,body.config,body.omit)
  run.train(body.end)
  const view=run.view(body.view)
  // Regenerate the full path and check both parameter and optimizer tensors.
  // Small math-library differences across browsers may affect the last bits.
  for(const [i,side] of sides.entries())for(const [j,key] of stateFields.entries()){
    const actual=run.states[side].at(-1)[key], saved=body.checkpoint?.[i]?.[j]
    requireThat(Array.isArray(saved) && saved.length===actual.length &&
      actual.every((v,k)=>Number.isFinite(saved[k]) && Math.abs(v-saved[k])<1e-8*(1+Math.abs(v))),
      'Could not reproduce all adapter and momentum values on this device.')
  }
  return {run,view}
}

export async function verifyPublic(text,badge){
  if(badge!=null){
    requireThat((badge===135||badge===1700)&&bounded(text,packLimit)&&
      await sha256(text.trimEnd()+'\n')==='ebe72a8ac1e63e1aa36500d501bb5c97f31aa2edc8e8bbd9d7529f9091906dde','Could not verify the badge measurements.')
    return JSON.parse(text)[badge]
  }
  requireThat(bounded(text,packLimit) && await sha256(text.trimEnd()+'\n')===publicFeatures,
    'Could not verify the built-in lesson. Refresh and try again.')
  return JSON.parse(text)
}

// JSON serialization changes the last few characters of some Python
// float literals. Pin the parsed, reserialized public data independently.
export async function matchesVela(pack){
  return await sha256(JSON.stringify(pack))==='6f1a2500d8bbbe6a9d939e520aec8996cb24dae9fd3519fac36cd466057b95d8'
}

// v1 URLs carry only bounded numbers and branch letters for the pinned
// public fixture. No feature file, arbitrary string or network destination.
export function studioRoute(hash){
  if(hash==='#studio')return {}
  if(typeof hash!=='string'||hash.length>160)return null
  const world=/^#studio\/lunar\/(135|1700)(?:\/|$)/.exec(hash)
  const badge=world?Number(world[1]):null
  if(world&&hash===world[0]&&!hash.endsWith('/'))return {badge}
  const path=world?'#studio/1/'+hash.slice(world[0].length):hash
  const match=/^#studio\/1\/([0-8]{2,4})\/(\d{1,10})\/(\d{1,2})\/(\d+(?:\.\d+)?)\/(\d+(?:\.\d+)?)\/(\d{1,3})\/(\d{1,3})\/([AB])\/(\d{1,2})\/(-1|\d{1,2})$/.exec(path)
  if(!match)return null
  const [targets,seed,rank,rate,momentum,steps,pass,side,id,omit]=match.slice(1)
  try {
    const config=recipeFor({subjects:Array(badge?2:4),labels:Array(badge?4:9)},{targets:[...targets].map(Number),seed:+seed,
      rank:+rank,rate:+rate,momentum:+momentum})
    integer(+steps,1,maxPasses,'End')
    integer(+pass,0,+steps,'Step')
    integer(+id,0,badge?7:27,'Prompt')
    integer(+omit,-1,badge?1:11,'Masked prompt')
    return {...(badge?{badge}:{}),config,view:{steps:+steps,pass:+pass,side,id:+id},omit:+omit}
  } catch{return null}
}
export function studioHash(config,view,omit,badge){
  const {targets,seed,rank,rate,momentum}=config
  const hash=['#studio',badge?'lunar/'+badge:1,targets.join(''),seed,rank,rate,momentum,view.steps,view.pass,view.side,view.id,omit].join('/')
  requireThat(studioRoute(hash),'Use ordinary decimal settings to share a public lesson.')
  return hash
}
