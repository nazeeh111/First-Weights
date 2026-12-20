// A two-layer, one-site inference experiment. The first edit is upstream
// of the last attention block. All replacements below touch only that
// block's final query, the only position that feeds the next-token readout.
import { requireThat } from './data.js'
import { workspace } from './cpu.js'
import { argmax, probabilities } from './model.js'
import { intervene } from './microscope.js'

const equal = (a,b) => a.length===b.length && a.every((v,i)=>v===b[i])
const tails = new WeakMap()
function afterAttention(plan, layer) {
  if (!tails.has(plan)) tails.set(plan,[])
  const reused=tails.get(plan)
  if (!reused[layer]) {
    const site=plan.attention[layer].values
    const end=plan.forward.findIndex(op=>op.name==='attend' && op.args[3]===site)
    requireThat(end>=0, 'Could not find the head output.')
    reused[layer]=workspace({...plan,forward:plan.forward.slice(end+1)})
  }
  return reused[layer]
}

export function routingTest(engine,state,prompt,position,upstream,target) {
  const {width,heads,layers}=engine.spec
  requireThat(layers===2 && heads===2 && (upstream===0 || upstream===1),
    'Use a first-layer head on the two-layer, two-head model.')
  const ids=engine.data.encode(prompt)
  const time=ids.length, last=time-1, size=width/heads
  requireThat(time<=engine.spec.context && Number.isInteger(position) && position>=0 && position<last,
    'Choose a position before the last query.')
  requireThat(Number.isInteger(target) && target>0 && target<engine.vocab.length,'Choose a known answer.')
  const source=engine.forward(state,ids)
  const {plan}=source
  const clean=source.a.slice()
  const first=plan.attention[0].values+position*width+upstream*size
  const mutedInput=clean.slice()
  mutedInput.fill(0,first,first+size)
  const muted=afterAttention(plan,0)(mutedInput,ids).a
  const baseline=intervene(engine,state,prompt,{kind:'activation',stage:'head',
    layer:0,head:upstream,position,value:0})
  const logits=tape=>tape.subarray(plan.logits+last*plan.vocab,plan.logits+time*plan.vocab)
  requireThat(equal(logits(muted),baseline.logits),'The one-position mute failed to reproduce.')
  const current=plan.streams[1]+last*width
  requireThat(equal(clean.subarray(current,current+width),muted.subarray(current,current+width)),
    'The first-layer final position changed before attention.')

  const second=plan.attention[1]
  const values=plan.forward.find(op=>op.name==='attend' && op.args[3]===second.values).args[2]
  const output=second.values+last*width
  const run=afterAttention(plan,1)
  const ending=arr=>{
    const z=logits(arr)
    const p=probabilities(z), top=argmax(z)
    return {top,p:p[target],confidence:p[top]}
  }
  const joint=muted.slice()
  const choices=[0,1].map(head=>{
    const offset=output+head*size
    const pos=second.scores+(head*time+last)*time
    const attention=tape=>Array.from(tape.subarray(pos,pos+time))
    const words=tape=>Array.from({length:time},(_,k)=>{
      const start=values+k*width+head*size
      return Array.from(tape.subarray(start,start+size))
    })
    const originalRow=attention(clean), mutedRow=attention(muted)
    const originalValues=words(clean), mutedValues=words(muted)
    function combine(row,vectors) {
      const tape=muted.slice()
      for (let c=0;c<size;c++) {
        let sum=0
        for(let k=0;k<time;k++) sum+=row[k]*vectors[k][c]
        tape[offset+c]=sum
      }
      const vector=Array.from(tape.subarray(offset,offset+size))
      const result=run(tape,ids).a
      if (row===mutedRow && vectors===mutedValues)
        requireThat(equal(logits(result),logits(muted)),'The recombined mute changed its prediction.')
      return {...ending(result),vector}
    }
    const neither=combine(mutedRow,mutedValues)
    const row=combine(originalRow,mutedValues)
    const value=combine(mutedRow,originalValues)
    const both=combine(originalRow,originalValues)
    requireThat(equal(neither.vector,muted.subarray(offset,offset+size)), 'Recombining muted factors changed the vector.')
    requireThat(equal(both.vector,clean.subarray(offset,offset+size)), 'Restoring both factors failed to reproduce the head.')
    joint.set(both.vector,offset)
    return {originalRow,mutedRow,originalValues,mutedValues,neither,row,value,both}
  })
  requireThat(equal(logits(run(joint,ids).a),logits(clean)), 'Restoring both heads did not reproduce the original logits.')
  return {step:state.step,prompt,target,position,upstream,clean:ending(clean),muted:ending(muted),choices}
}
