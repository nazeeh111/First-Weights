import {sha256} from '../engine/archive.js'
import {guardPlans,guardTrial,methods} from '../engine/guards.js'
import {integer,requireThat} from '../engine/data.js'

const extraHash='29b77a91d73e4939c901483d1914bf52802a05c6e8c77127a1fd046cbaf3bc71'

export async function extraQuestions(run,text,pass,method){
  requireThat(typeof text==='string'&&text.length<=600000&&await sha256(text.trimEnd()+'\n')===extraHash,
    'Could not verify the fresh prompt set. Reload and retry.')
  requireThat(run.omit===-1&&methods.includes(method),'Restore the full lesson to test the protection rules.')
  integer(pass,1,run.trajectory.length-1,'Step')
  const extra=JSON.parse(text)
  const plans=guardPlans(run.pack,extra)
  const {pack}=plans.free.model
  const original=guardTrial(plans.free,run.config,0)
  const models={}
  for(const key of new Set(['free','protected',method])){
    const readings=guardTrial(plans[key],run.config,pass)
    // At a checkpoint our independent replay must recover both visible
    // histories before we show the extra prompts.
    const side=key==='free'?'A':key==='protected'?'B':null
    if(side)for(let i=0;i<run.pack.rows.length;i++){
      const visible=run.trajectory[pass][side].answers[i]
      requireThat(readings[i][0]===visible.top && Math.abs(readings[i][1]-visible.p)<1e-8,
        'Could not reproduce this history. Reopen the lesson.')
    }
    const labels=new Map(pack.labels.map(v=>[v.id,v.text]))
    const details=readings.slice(run.pack.rows.length).map(([top,p,goal,loss,tv],index)=>{
      const id=run.pack.rows.length+index
      const row=pack.rows[id], target=pack.labels[run.config.targets[row.subject]]
      const show=k=>labels.get(k)??row.top[0].text
      return {subject:row.subject,role:row.role,prompt:row.prompt,original:show(original[id][0]),top:show(top),
        winner:top,p,goal,loss,tv,hit:top===target.id,changed:top!==original[id][0]}
    })
    const earth=details.filter(x=>x.role==='check'),vela=details.filter(x=>x.role==='test')
    models[key]={details,changed:earth.filter(x=>x.changed).length,drift:earth.reduce((s,r)=>s+r.tv,0)/earth.length,
      hits:vela.filter(x=>x.hit).length}
  }
  return models
}
