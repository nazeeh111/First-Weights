// A supervised head on the same causal graph as the character lab. A message
// ends with a dedicated query token. Only its position carries a class loss.
import { graph } from './graph.js'
import { workspace } from './cpu.js'
import { initialize, optimize, probabilities, argmax, copyState } from './model.js'
import { ignoredLabel, integer, rate, requireThat, stream, shape } from './data.js'
import { webgpu } from './gpu.js'
import { scoreLabels, prepareDataset } from './text-data.js'
import { textRuntime } from './text-runtime.js'

export const defaultClassifier=Object.freeze({
  context:24,width:24,heads:3,layers:1,batch:8,epochs:16,seed:42,rate:.006
})
const runtime=textRuntime()

export function classifierSettings(options={}){
  const config={...defaultClassifier,...options}
  const {epochs,context,width,heads,layers,batch,seed}=config
  const spec=shape({context,width,heads,layers,batch,seed})
  integer(context,4,64,'Message context')
  integer(epochs,1,60,'Epochs')
  return {...spec,epochs,rate:rate(config.rate)}
}

// The pinned LM graph ties input and output *sizes*, not parameters. Narrow
// only its last projection and its two transpose operations. Do not change
// the embeddings, block offsets, normalization, or original graph compiler.
export function classifierGraph(spec,inputs,labels,batch=spec.batch,time=spec.context){
  requireThat(labels>=2&&inputs>=labels,'Use more distinct words than categories.')
  const plan=graph(spec,inputs,batch,time)
  const width=spec.width,n=plan.n
  const weights=plan.weights
  const output=weights.tensors.at(-1)
  const projection=plan.forward.at(-1)
  const [right,left]=plan.backward
  requireThat(output.name==='readout'&&projection.name==='matmul'&&
    right.name==='rightBack'&&left.name==='leftBack'&&[projection,right,left].every(op=>
      op.args[0]===plan.last&&op.args[1]===output.start&&op.args[2]===plan.logits&&
      op.args[3]===width&&op.args[4]===inputs&&op.args[5]===n),
    'The classifier needs a compatible output projection.')
  output.cols=labels
  output.size=width*labels
  weights.count=output.start+output.size
  for(const op of [projection,right,left])op.args[4]=labels
  projection.work=n*labels
  right.work=width*labels
  plan.loss.args[3]=labels
  plan.vocab=labels
  plan.size=plan.logits+n*labels
  return plan
}

function lexiconFor(dataset){
  const occurrences=new Map()
  for(const i of dataset.sets.train){
    for(const word of runtime.words(dataset.rows[i].text)){
      for(const key of runtime.terms(word))occurrences.set(key,(occurrences.get(key)??0)+1)
    }
  }
  const indices=[...occurrences.keys()].sort((a,b)=>occurrences.get(b)-occurrences.get(a)||a-b).slice(0,8192)
  requireThat(indices.length>=1,'Use words or symbols in your training messages.')
  return indices
}

export function classifierOrder(count,seed,epoch){
  const order=Array.from({length:count},(_,i)=>i)
  const rng=stream(seed^Math.imul(epoch+1,0x9e3779b9))
  for(let i=count-1;i>0;i--){
    const j=Math.floor(rng.next()*(i+1))
    const tmp=order[j]
    order[j]=order[i]
    order[i]=tmp
  }
  return order
}

export function classifierPlan(data,options={}){
  const settings=classifierSettings(options)
  const {context:t,width:d,layers,epochs,batch}=settings
  const lexicon=lexiconFor(data)
  const inputs=lexicon.length+2,k=data.labels.length
  requireThat(inputs>=k,'Add more distinct words to cover all categories.')
  const params=(inputs+t)*d+layers*8*d*d+d*k
  const batches=Math.ceil(data.sets.train.length/batch)
  const steps=batches*epochs
  const work=(steps*batch*3+(epochs+1)*data.sets.validation.length)*t*layers*(8*d*d+t*d)
  requireThat(steps<=24000&&work<=90e9,
    'This run is too large for the interactive trainer. Reduce the epochs, width, layers or context.')
  // Raw optimizer states occupy three Float32 arrays. Keep all epochs for
  // small runs, thinning long histories at a fixed stride. Best and latest
  // stay available and all validation measurements remain visible.
  const cap=Math.floor(22*1024**2/(16*params))
  requireThat(cap>=4,'Reduce the model width or training vocabulary.')
  const stride=Math.max(1,Math.ceil(epochs/(cap-3)))
  const spec={...settings,tuning:{decay:.01,clip:1,ramp:Math.min(8,Math.floor(steps/10)),cosine:steps>=2,end:steps}}
  return {settings,lexicon,inputs,params,batches,steps,work,stride,spec}
}

export function packFloats(values){
  const bytes=new Uint8Array(values.length*4)
  const dv=new DataView(bytes.buffer)
  for(let i=0;i<values.length;i++)dv.setFloat32(i*4,values[i],true)
  let binary=''
  for(let i=0;i<bytes.length;i+=8192)binary+=String.fromCharCode(...bytes.subarray(i,i+8192))
  return btoa(binary)
}

export function supervisedBatch(examples,spec){
  const x=new Uint16Array(spec.batch*spec.context)
  const y=new Uint16Array(x.length).fill(ignoredLabel)
  examples.forEach(({ids,target},i)=>{
    const start=i*spec.context
    x.set(ids,start)
    y[start+ids.length-1]=target
  })
  return {x,y}
}

function summary(labels,examples,predictions){
  const targets=examples.map(r=>r.target)
  const winners=predictions.map(p=>p.top)
  const metrics=scoreLabels(targets,winners,labels.length)
  const loss=predictions.reduce((total,p)=>total+p.loss,0)/examples.length
  return {...metrics,loss}
}

// Laplace-smoothed multinomial Naive Bayes with the same training examples,
// dictionary, input limit and evaluation rows as the supervised transformer.
export function countBaseline(train,labels,inputs){
  const counts=labels.map(()=>new Uint32Array(inputs))
  const total=labels.map(()=>0), prior=labels.map(()=>0)
  for(const {ids,target} of train){
    prior[target]++
    for(const token of ids)if(token>1){counts[target][token]++;total[target]++}
  }
  const k=labels.length
  const w=new Float32Array(k*(inputs+1))
  for(let j=0;j<k;j++){
    w[j]=Math.log((prior[j]+1)/(train.length+k))
    for(let t=2;t<inputs;t++)w[k+t*k+j]=Math.log((counts[j][t]+1)/(total[j]+inputs-2))
  }
  return {w,predict(ids){
    const logits=Array.from(w.subarray(0,k))
    for(const id of ids)if(id>1)for(let j=0;j<k;j++)logits[j]+=w[k+id*k+j]
    return probabilities(logits)
  }}
}

function classifyLogits(logits,target){
  const probs=probabilities(logits),top=argmax(logits),max=logits[top]
  const loss=target==null?null:Math.log(probs.reduce((sum,_,i)=>sum+Math.exp(logits[i]-max),0))+(max-logits[target])
  return {top,score:probs[top],probs,loss}
}

export class TextTrainer {
  constructor(input,options={}){
    const data=this.data=prepareDataset(input)
    const plan=this.recipe=classifierPlan(data,options)
    const {spec,settings,inputs,params}=plan
    this.settings=settings
    this.labels=data.labels
    this.encode=runtime.dictionary(plan.lexicon)
    this.rows=data.rows.map(({label,text})=>{
      const encoded=runtime.sequence(this.encode(text),spec.context)
      return {...encoded,target:data.labels.indexOf(label)}
    })
    this.train=data.sets.train.map(i=>this.rows[i])
    requireThat(this.train.every(x=>x.used>0),'Every training row needs a recognizable word. Remove empty or punctuation-only messages.')
    this.baseline=countBaseline(this.train,this.labels,inputs)
    this.plan=classifierGraph(spec,inputs,this.labels.length)
    requireThat(this.plan.weights.count===params,'Invalid classifier layout.')
    this.cpu=workspace(this.plan)
    this.state=initialize(this.plan)
    this.epoch=0
    this.batch=0
    this.totalLoss=0
    this.optimized=0
    this.order=classifierOrder(this.train.length,spec.seed,0)
    this.states=new Map()
    this.history=[]
    this.best=0
    this.device=null
    this.warning=''
    this.updates={norm:0,clip:1,change:0}
    this.treatment=null
    this.baselines={}
    this.probes=new Map()
    this.trace=[]
    this.checkpoint()
  }

  examples(batch=this.batch){
    const start=batch*this.settings.batch
    return this.order.slice(start,start+this.settings.batch).map(i=>this.train[i])
  }
  get done(){return this.epoch===this.settings.epochs}
  get backend(){return this.device?'webgpu':'cpu'}
  close(){
    this.device?.close()
    this.device=null
  }
  async enableGPU(create=webgpu){
    this.close()
    this.warning=''
    const {plan,cpu}=this
    try{
      // A legal compiler smoke batch, followed by the actual masked input.
      // No GPU step is committed until both CPU comparisons pass.
      const device=await create({plan,cpu,spec:plan.spec,start:()=>this.state,
        data:{training:new Uint16Array(plan.time+1).fill(1)}})
      this.device=device
      const {x,y}=supervisedBatch(this.examples(0),plan.spec)
      const reference=cpu(this.state.w,x,y,true)
      const probe=await device.gradient(this.state.w,x,y)
      requireThat(probe.gradient.length===reference.gradient.length&&
        Math.abs(probe.loss-reference.loss)<.0001&&probe.gradient.every((v,i)=>Math.abs(v-reference.gradient[i])<.0002),
        'WebGPU classifier parity check failed.')
    }catch{
      this.close()
      this.warning='WebGPU unavailable or outside the error limit. Using the CPU from this checkpoint.'
    }
    return this.backend
  }

  async advance(){
    requireThat(!this.done,'Training has finished.')
    const {spec,batches}=this.recipe
    const rows=this.examples()
    const {x,y}=supervisedBatch(rows,spec)
    const state=this.state
    const treatment=this.treatment
    // In a replay the row stays in its slot. Mask just its target and keep
    // the original batch denominator, order, vocabulary and optimizer.
    if(treatment?.kind==='omit'){
      const index=rows.indexOf(this.rows[treatment.row])
      if(index>=0)y[index*spec.context+rows[index].ids.length-1]=ignoredLabel
    }
    function meanGradient(result){
      // The shared loss kernel divides by every position. Here there is
      // exactly one supervised position per real message, including tails.
      const factor=x.length/rows.length
      const gradient=result.gradient.slice()
      for(let j=0;j<gradient.length;j++)gradient[j]*=factor
      return {loss:result.loss*factor,gradient}
    }
    const apply=result=>optimize(state,meanGradient(result),{rng:state.rng,offsets:[]},
      treatment?.kind==='rate'?treatment.rate:spec.rate,this.plan.weights.tensors,spec.tuning)
    let next
    if(this.device){
      try{next=apply(await this.device.gradient(state.w,x,y))}
      catch{
        this.close()
        this.warning='The GPU stopped. Repeated the uncommitted batch on the CPU.'
      }
    }
    next??=apply(this.cpu(state.w,x,y,true))
    this.state=next.state
    this.batch++
    this.totalLoss+=next.update.loss*rows.length
    this.optimized+=rows.length
    this.updates=next.update
    if(this.trace.at(-1)?.backend!==this.backend)this.trace.push({start:this.state.step,backend:this.backend})
    if(this.batch===batches){
      this.epoch++
      this.batch=0
      this.checkpoint()
      this.totalLoss=0
      this.optimized=0
      this.order=classifierOrder(this.train.length,spec.seed,this.epoch)
      return true
    }
    return false
  }

  checkpoint(){
    const epoch=this.epoch
    const report=this.evaluate('validation',this.state)
    const row={epoch,step:this.state.step,loss:report.loss,accuracy:report.accuracy,
      macroF1:report.macroF1,trainLoss:this.optimized?this.totalLoss/this.optimized:null,
      correct:report.correct,norm:this.updates.norm,change:this.updates.change}
    this.history.push(row)
    this.states.set(epoch,this.state)
    if(epoch===1||row.loss<this.history[this.best].loss)this.best=epoch
    for(const key of this.states.keys()){
      if(key%this.recipe.stride!==0&&key!==this.best&&key!==epoch&&key!==this.treatment?.epoch)this.states.delete(key)
    }
  }

  fork(epoch,treatment){
    requireThat(this.done&&!this.treatment,'Finish the original run before forking.')
    const state=this.select(epoch)
    requireThat(epoch<this.settings.epochs,'Choose an earlier epoch.')
    const child=new TextTrainer(this.data.rows,this.settings)
    if(treatment?.kind==='omit'){
      const row=integer(treatment.row,0,this.rows.length-1,'Omitted row')
      requireThat(this.data.rows[row].split==='train','Only training rows can be omitted.')
      child.treatment={kind:'omit',row,epoch}
    }else{
      requireThat(treatment?.kind==='rate','Choose a rate change or omit a training example.')
      child.treatment={kind:'rate',rate:rate(treatment.rate),epoch}
    }
    child.state=copyState(state)
    child.epoch=epoch
    child.order=classifierOrder(this.train.length,this.settings.seed,epoch)
    child.history=this.history.slice(0,epoch+1).map(r=>({...r}))
    child.states=new Map([...this.states].filter(([e])=>e<=epoch).map(([e,s])=>[e,copyState(s)]))
    child.best=[...child.states.keys()].filter(n=>n>0).sort((a,b)=>child.history[a].loss-child.history[b].loss)[0]??0
    child.trace=this.trace.filter(segment=>segment.start<=state.step).map(segment=>({...segment}))
    return child
  }

  // Defined for training, validation and (only on request) the final test.
  evaluate(split='validation',state=this.state){
    const list=this.data.sets[split]
    requireThat(Array.isArray(list)&&list.length,'This dataset has no examples in that split.')
    const examples=list.map(i=>this.rows[i])
    const k=this.labels.length,spec=this.recipe.spec
    const predictions=[]
    for(let i=0;i<examples.length;i+=spec.batch){
      const group=examples.slice(i,i+spec.batch)
      const {x}=supervisedBatch(group,spec)
      const {logits}=this.cpu(state.w,x)
      group.forEach(({ids,target},j)=>{
        const start=(spec.context*j+ids.length-1)*k
        predictions.push(classifyLogits(logits.subarray(start,start+k),target))
      })
    }
    if(!this.baselines[split]){
      const points=examples.map(({ids,target})=>{
        const probs=this.baseline.predict(ids)
        return {top:argmax(probs),score:Math.max(...probs),loss:-Math.log(Math.max(1e-300,probs[target]))}
      })
      this.baselines[split]={...summary(this.labels,examples,points),
        results:points.map(({top,score,loss},i)=>({row:list[i],top,score,loss,expected:examples[i].target}))}
    }
    return {...summary(this.labels,examples,predictions),baseline:this.baselines[split],
      results:predictions.map(({top,score,loss},i)=>({row:list[i],top,score,loss,expected:examples[i].target}))}
  }

  select(epoch){
    const state=this.states.get(epoch)
    requireThat(state,'Choose a saved epoch.')
    return state
  }
  infer(input,state=this.state,omit=-1){
    const q=runtime.sequence(input,this.settings.context,omit)
    const n=q.ids.length
    if(!this.probes.has(n)){
      const plan=classifierGraph(this.recipe.spec,this.recipe.inputs,this.labels.length,1,n)
      if(this.probes.size>=4)this.probes.delete(this.probes.keys().next().value)
      this.probes.set(n,{plan,execute:workspace(plan)})
    }
    const {execute,plan}=this.probes.get(n)
    const {logits,a}=execute(state.w,q.ids)
    const answer=classifyLogits(logits.slice(-this.labels.length))
    return {answer,a,plan,q}
  }

  predict(text,epoch=this.epoch,explain=false){
    const state=epoch==null?this.state:this.select(epoch)
    const input=this.encode(text)
    const {answer,a,plan,q}=this.infer(input,state)
    const {top,score,probs}=answer
    const details=[]
    if(explain){
      const n=plan.time
      const {heads}=this.settings
      const last=plan.attention.at(-1).scores
      const masses=Array.from({length:n-1},(_,i)=>{
        let mass=0
        for(let h=0;h<heads;h++)mass+=a[last+(h*n+n-1)*n+i]/heads
        return mass
      })
      let j=0
      for(let i=0;i<input.parts.length&&j<n-1;i++){
        const nTerms=input.tokens[i].length
        if(!nTerms)continue
        const attention=masses.slice(j,j+nTerms).reduce((s,m)=>s+m,0)
        const changed=this.infer(input,state,i).answer
        details.push({word:input.parts[i],at:i,attention,delta:changed.probs[top]-score,top:changed.top})
        j+=nTerms
      }
    }
    return {top,label:this.labels[top],score,probabilities:probs,matched:q.matched,words:q.words,
      used:q.used,truncated:q.truncated,details,step:state.step}
  }
  predictBaseline(text,explain=false){
    const input=this.encode(text)
    const q=runtime.sequence(input,this.settings.context)
    const probs=this.baseline.predict(q.ids),top=argmax(probs),details=[]
    if(explain){
      for(let i=0;i<input.parts.length&&details.length<q.used;i++)if(input.tokens[i].length){
        const p=this.baseline.predict(runtime.sequence(input,this.settings.context,i).ids)
        details.push({word:input.parts[i],at:i,attention:null,delta:p[top]-probs[top],top:argmax(p)})
      }
    }
    return {top,label:this.labels[top],score:probs[top],probabilities:probs,matched:q.matched,
      used:q.used,words:q.words,truncated:q.truncated,details,step:0}
  }
  exportModel(epoch,threshold=.65,algorithm='transformer'){
    const {width,context,layers,heads}=this.settings
    const state=this.select(epoch)
    requireThat(algorithm==='transformer'||algorithm==='bayes','Select a model type.')
    requireThat(state.step>0||algorithm==='bayes','Train at least one epoch before exporting a model.')
    requireThat(Number.isFinite(threshold)&&threshold>=0&&threshold<=1,'Choose a review cutoff from 0 to 100%.')
    const bayes=algorithm==='bayes'
    return {format:runtime.format,algorithm,architecture:{width,context,layers,heads},labels:[...this.labels],
      lexicon:this.recipe.lexicon.slice(),weights:packFloats(bayes?this.baseline.w:state.w),step:bayes?0:state.step,threshold}
  }
}
