// Attribute a selected label's logit change to the coordinates of the
// frozen last-token vector. Muting a coordinate applies only to the folded
// adapter. The decoder, original scores, weights and optimizer remain intact.
import {integer,requireThat} from './data.js'
import {scoreReadout} from './readout.js'

export function channelTrace(run,{side,pass,id,channel=null}){
  const state=run.checkpoint(side,pass)
  integer(id,0,run.pack.rows.length-1,'Question')
  const branch=run[side], h=run.vectors[id], row=run.pack.rows[id]
  const {rank,targets}=run.config
  const {train,scale,kernel}=branch
  const target=targets[row.subject], count=train.length
  const coeff=new Float64Array(count)
  for(let r=0;r<rank;r++)for(let j=0;j<count;j++){
    coeff[j]+=state.output[target*rank+r]*state.coef[r*count+j]/scale
  }
  const weight=new Float64Array(h.length),parts=new Float64Array(h.length)
  for(let j=0;j<count;j++)for(let d=0;d<h.length;d++)weight[d]+=coeff[j]*train[j][d]
  let strongest=0,total=0
  for(let d=0;d<h.length;d++){
    parts[d]=h[d]*weight[d]
    if(Math.abs(parts[d])>Math.abs(parts[strongest]))strongest=d
    total+=parts[d]
  }
  const actual=scoreReadout(branch,state,id)
  requireThat(Math.abs(actual.logits[target]-row.scores[target]-total)<1e-7*(1+Math.abs(total)),
    'The channel sum could not be verified for this lesson.')
  const index=channel==null?strongest:integer(channel,0,h.length-1,'Channel')
  // Because the folded first factor is C times the normalized practice
  // vectors, deleting a coordinate subtracts one term of each dot product.
  const altered=kernel.slice()
  altered[id]=kernel[id].map((value,j)=>value-h[index]*train[j][index]/scale)
  const muted=scoreReadout({...branch,kernel:altered},state,id)
  const brief=q=>({goal:q.probs[target],logit:q.logits[target],top:q.top,p:q.p,
    winner:q.best<0?row.top[0].text:run.pack.labels[q.best].text})
  return {id,pass,side,target,original:row.scores[target],total,index,strongest,
    unit:weight[index],parts,h:h.slice(),actual:brief(actual),muted:brief(muted)}
}
