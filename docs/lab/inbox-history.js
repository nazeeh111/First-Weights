// A public URL identifies only the fixed support fixture, one row in its
// tenth update and one cursor position. Private projects never use this path.
import {inboxTrial,afterDigest} from '../runs/inbox.js'
import {asset} from './source.js'
import {sha256} from '../engine/archive.js'
import {requireThat} from '../engine/data.js'
import {differences} from '../engine/after-label.js'

export function inboxAddress(hash){
  if(hash==='#build/trace')return {}
  const match=/^#build\/trace\/([1-9]\d{0,2})\/([1-9]\d{0,2})$/.exec(hash)
  if(!match)return null
  const row=Number(match[1]),at=Number(match[2])
  return at>=9&&at<=192&&inboxTrial.results.some(r=>r.row===row)?{row,at}:null
}

export function buildPage(hash){
  return hash==='#build'||hash==='#build/scale'||!!inboxAddress(hash)
}

export function inboxHistory(source,row){
  const trial=source.omissions.find(o=>o.row===row)
  requireThat(source.seed===42&&trial&&source.original.length===184&&trial.altered.length===183,
    'This version of the recording is incomplete.')
  const unpack=([top,...probabilities])=>({top,probabilities})
  const points=source.original.map((item,i)=>({step:9+i,original:unpack(item),altered:unpack(i?trial.altered[i-1]:item)}))
  return {format:'first-weights/after-label-1',row,step:10,end:192,
    checked:Array.from({length:16},(_,i)=>12*(i+1)),nextExposure:trial.nextExposure,
    later:differences(points,10),points}
}

export async function recordedHistory(row,signal){
  const response=await asset('./runs/after.json',{signal})
  requireThat(response.ok,'The recording could not be opened.')
  const text=(await response.text()).trimEnd()
  requireThat(await sha256(text)===afterDigest,'Recording version mismatch. Reload the lab.')
  return inboxHistory(JSON.parse(text),row)
}
