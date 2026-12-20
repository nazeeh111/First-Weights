// Reproduce one published seed on the normal paired training engine. The B
// path is the measured study arm. A provides a resumable comparison for Files.
import { Laboratory } from '../engine/branches.js'
import { save } from '../engine/archive.js'
import { compileTests, scoreTests } from '../engine/capability.js'
import { integer, requireThat } from '../engine/data.js'
import { fingerprint, lastState } from '../engine/experiment.js'
import { attentionTrace } from '../engine/microscope.js'
import { routingTest } from '../engine/routing.js'
import { copying, copyBanks, expectedFor } from './lessons.js'

function pickHeads(engine,state) {
  const layer = [0,0], final = [0,0]
  for (const {prompt,key,source} of copyBanks().calibration) {
    for (const h of [0,1]) {
      layer[h]+=attentionTrace(engine,state,prompt,0,h).rows[source].weights[key]
      final[h]+=attentionTrace(engine,state,prompt,1,h).rows.at(-1).weights[source]
    }
  }
  return [layer,final].map(scores=>scores[1]>scores[0]?1:0)
}

export function compareRerun(measures,reference) {
  const fields=['clean','muted','attention','values','both','otherAttention','otherValues','otherBoth']
  const differences=[]
  let largest=0
  for (const [i,r] of measures.entries()) {
    const stored=reference[i]
    for(const field of ['step','hash','upstream','downstream'])
      if (r[field]!==stored[field]) differences.push(r.step+' · '+field)
    for (const field of fields) {
      const d=Math.abs(r[field]-stored[field])
      requireThat(Number.isFinite(d),'Incomplete reference measurements.')
      largest=Math.max(d,largest)
      if (d>1e-10 || r[field+'Correct']!==stored[field+'Correct']) differences.push(r.step+' · '+field)
    }
  }
  return {matched:differences.length===0,differences,largest}
}

export async function repeatPath({seed,bank,reference},progress) {
  integer(seed,72001,72012,'Seed')
  requireThat(Array.isArray(reference) && reference.length===2 &&
    reference.every((r,i)=>r.seed===seed && r.step===[160,640][i]),'Choose one published model.')
  requireThat(Array.isArray(bank) && bank.length===32 && new Set(bank.map(b=>b.prompt)).size===32 &&
    bank.every(({prompt,answer,source})=>{
      const expected=expectedFor('copy',prompt)
      return expected && expected.source===source && expected.answer===answer && source<prompt.length-1
    }),'Incomplete question bank.')
  const begin=performance.now()
  const exp=new Laboratory({...copying(seed),tests:bank,title:'Routing study · seed '+seed})
  const {engine}=exp
  const tests=compileTests(engine,bank)
  while(!exp.done){
    await exp.advance()
    const state=lastState(exp.pair?.B??exp.stem)
    if(state.step%32===0)progress({step:state.step,correct:scoreTests(engine,state,tests).correct})
  }
  const trained=performance.now()
  const [first,second]=pickHeads(engine,lastState(exp.pair.B))
  const measurements=[]
  for(const step of [160,640]){
    const state=await exp.seek('B',step-exp.config.warmup)
    const out={step,hash:fingerprint(state),upstream:first+1,downstream:second+1}
    for(const {prompt,source,target} of tests){
      const {clean,muted,choices}=routingTest(engine,state,prompt,source,first,target)
      const a=choices[second],b=choices[1-second]
      for(const [k,v] of Object.entries({clean,muted,attention:a.row,values:a.value,both:a.both,
        otherAttention:b.row,otherValues:b.value,otherBoth:b.both})){
        out[k]=(out[k]??0)+v.p/tests.length
        out[k+'Correct']=(out[k+'Correct']??0)+Number(v.top===target)
      }
    }
    measurements.push(out)
  }
  const proof=compareRerun(measurements,reference)
  const measured=performance.now()
  const archive=await save(exp)
  return {seed,measurements,proof,archive,timingsMs:{
    trainAndScore:trained-begin,verification:measured-trained,pack:performance.now()-measured}}
}
