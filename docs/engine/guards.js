// Interventions for the Vela transfer study. The original 28 prompts and
// extra 32 questions have disjoint text. No extra vector enters the fit.
import { requireThat } from './data.js'
import { features,prepareReadout,initialReadout,updateReadout,measureReadout } from './readout.js'

export const methods=['free','protected','fixed','eight','parallel','control']

export function expandVela(pack,extra){
  requireThat(pack.rows.length===28 && extra.format==='first-weights/vela-transfer-1' &&
    JSON.stringify(extra.model)===JSON.stringify(pack.model) && JSON.stringify(extra.labels)===JSON.stringify(pack.labels)
    && extra.rows.length===32 && extra.rows.every((r,i)=>r.subject===Math.floor(i/8) && r.role===(i%8<4?'test':'check')),
    'Use the question set for this exact frozen model.')
  return {...pack,rows:[...pack.rows,...extra.rows]}
}

export function guardPlans(pack,extra){
  const data=features(expandVela(pack,extra))
  const {indices}=data
  const free=prepareReadout(data,false)
  const protectedModel=prepareReadout(data,true)
  const fixed=prepareReadout(data,true,free.scale)
  const added=indices.guard.concat(indices.check.filter(i=>i<pack.rows.length))
  requireThat(indices.guard.length===4&&added.length===8 && indices.teach.length===12,'Unexpected Vela split.')
  const eight=prepareReadout({...data,indices:{...indices,guard:added}},true)
  const terms=[...indices.teach.keys()]
  const parallel=terms.filter(j=>pack.rows[indices.teach[j]].prompt.startsWith('Everyone on Vela '))
  const control=terms.filter(j=>pack.rows[indices.teach[j]].prompt.startsWith('On the planet Vela,'))
  requireThat(parallel.length===4&&control.length===4,'Unexpected Vela templates.')
  return {
    free:{model:free},protected:{model:protectedModel},fixed:{model:fixed},eight:{model:eight},
    parallel:{model:protectedModel,mask:parallel},control:{model:protectedModel,mask:control}
  }
}

export function guardTrial({model,mask},settings,steps){
  let state=initialReadout(model,settings)
  const base=measureReadout(model,state,settings)
  for(let i=0;i<steps;i++)state=updateReadout(model,state,settings,mask)
  const answers=measureReadout(model,state,settings,base).answers
  return answers.map(({goal,loss,p,top,tv})=>[top,p,goal,loss,tv])
}
