// The browser reads numbers, never native checkpoints, paths or Python code.
import { requireThat, integer } from '../engine/data.js'

export const defaults = {
  format:'first-weights/lora-1', rank:4, alpha:8, targets:'qv', layers:2, seed:42, context:64, batch:1,
  steps:64, every:4, rateA:.0001, rateB:.001, decay:.01,clip:1,ramp:4,schedule:'cosine'
}
export const traceLimit=8*1024*1024
const record = x=>x && typeof x==='object' && !Array.isArray(x)
function decimal(n,min,max,key) {
  requireThat(Number.isFinite(n) && n>=min && n<=max, key+' must be between '+min+' and '+max+'.')
  return n
}
export function checkRecipe(values) {
  requireThat(record(values) && values.format===defaults.format &&
    Object.keys(values).length===Object.keys(defaults).length &&
    Object.keys(defaults).every(k=>Object.hasOwn(values,k)),'Choose a First Weights LoRA recipe.')
  integer(values.rank,1,64,'Rank')
  integer(values.alpha,1,256,'Alpha')
  integer(values.layers,1,128,'Adapted layers')
  integer(values.context,4,512,'Context')
  integer(values.seed,0,4294967295,'Seed')
  integer(values.batch,1,8,'Batch')
  integer(values.steps,1,4096,'Steps')
  integer(values.every,1,512,'Evaluation interval')
  integer(values.ramp,0,Math.min(512,values.steps),'Rate warmup')
  for (const s of ['A','B']) decimal(values['rate'+s],1e-7,.05,'Branch '+s+' rate')
  decimal(values.decay,0,1,'Weight decay')
  decimal(values.clip,.01,100,'Gradient norm limit')
  requireThat(['constant','cosine'].includes(values.schedule) && ['qv','qkvo'].includes(values.targets),
    'Choose a supported schedule and projection set.')
  requireThat(values.schedule!=='cosine' || values.steps>Math.max(1,values.ramp),'Leave at least one step for cosine decay after warmup.')
  requireThat(Math.ceil(values.steps/values.every)<=256,'Increase the evaluation interval to fit 256 evaluations.')
  return {...values}
}

export function readRecipe(form) {
  const data=new FormData(form)
  const fields={format:defaults.format}
  for(const [key,v] of Object.entries(defaults)) {
    if(key==='format')continue
    const val=data.get(key)
    requireThat(typeof val==='string' && val.length>0,'Fill in '+key+'.')
    fields[key]=typeof v==='number'?Number(val):val
  }
  return checkRecipe(fields)
}

// A conservative, explicitly scoped estimate for dense bias-free Llama-style
// attention and gated MLPs. A config file is used only for this calculation.
export const exampleShape={model_type:'llama',hidden_size:2048,intermediate_size:4864,num_hidden_layers:25,
  num_attention_heads:16,num_key_value_heads:4,tie_word_embeddings:false,vocab_size:12,max_position_embeddings:128}

// Architecture reported by the pinned public model's config.json. Verified
// against the frozen and trainable counts from the actual PEFT exercise.
export const smolShape={model_type:'llama',hidden_size:2048,intermediate_size:8192,num_hidden_layers:24,
  num_attention_heads:32,num_key_value_heads:32,tie_word_embeddings:true,vocab_size:49152,max_position_embeddings:8192}

export function readShapeFile(config) {
  requireThat(record(config) && ['llama','mistral','qwen2'].includes(config.model_type) &&
    !config.quantization_config && !config.num_local_experts, 'Use the config.json of a dense, unquantized Llama, Mistral or Qwen2 checkpoint.')
  const dim = integer(config.hidden_size,2,65536,'Hidden width')
  const heads = integer(config.num_attention_heads,1,1024,'Query heads')
  const kv = integer(config.num_key_value_heads??heads,1,heads,'Key/value heads')
  const head = integer(config.head_dim??dim/heads,1,8192,'Head width')
  requireThat(heads%kv===0,'Query heads must divide into key/value groups.')
  return { dim,heads,kv,head, depth:integer(config.num_hidden_layers,1,256,'Layers'),
    ff:integer(config.intermediate_size,1,524288,'MLP width'),vocab:integer(config.vocab_size,2,1048576,'Vocabulary'),
    tie:config.tie_word_embeddings===true,context:integer(config.max_position_embeddings,4,2**29,'Max positions'),
    name:config.model_type }
}

export function planAdapter(model, cfg) {
  checkRecipe(cfg)
  const {dim,heads,kv,head,depth,ff,vocab,tie,context}=readShapeFile(model)
  requireThat(cfg.layers<=depth,'Reduce adapted layers to '+depth+' or fewer.')
  requireThat(cfg.context<=context,'Reduce context to '+context+' or fewer.')
  const q=heads*head, k=kv*head
  const trainable=cfg.rank*cfg.layers*(2*dim+q+k)*(cfg.targets==='qv'?1:2)
  const parameters=dim*(depth*(2*q+2*k+3*ff+2)+1+vocab*(tie?1:2))
  return {parameters,trainable, fp32:4*parameters+32*trainable, bf16:2*parameters+32*trainable,
    tokens:cfg.context*cfg.batch*cfg.steps}
}

function reading(value,ctx) {
  requireThat(record(value),'Expected an adapter measurement.')
  const vector=(v,n,min,max)=>{
    requireThat(Array.isArray(v) && v.length===n,'Invalid vector size.')
    return v.map(x=>decimal(x,min,max,'Vector component'))
  }
  const out={ loss:decimal(value.loss,0,1e8,'Loss'),top:integer(value.top,0,1e8,'Token id'),
    target:integer(value.target,0,1e8,'Target id'), confidence:decimal(value.confidence,0,1,'Top probability'),
    targetP:decimal(value.targetP,0,1,'Target probability'),attention:vector(value.attention,Math.min(ctx,16),0,1),
    hidden:vector(value.hidden,16,-1e8,1e8) }
  const mass=out.attention.reduce((sum,x)=>sum+x,0)
  requireThat(mass <= 1.01 && (ctx>16 || mass>.99),'Invalid final attention mass.')
  requireThat(out.targetP<=out.confidence+1e-6 && (out.top===out.target ? Math.abs(out.targetP-out.confidence)<1e-6 :
    out.targetP+out.confidence<1.00001),'Conflicting prediction probabilities.')
  return out
}

// This is a transition between recorded observations, not an estimate of
// which unsampled update was responsible.
export function firstLapse(trace) {
  for (let j=1;j<trace.rows.length;j++) {
    for(const side of ['A','B']) for(let i=0;i<trace.questions.length;i++){
      const a=trace.rows[j-1][side],b=trace.rows[j][side]
      const p=a.probes[i],q=b.probes[i]
      if(p.top===p.target && q.top!==q.target && b.loss<a.loss)
        return {before:j-1,after:j,question:i,side}
    }
  }
  return null
}

export function parseTrace(input) {
  const raw=typeof input==='string'?JSON.parse(input):input
  requireThat(record(raw) && raw.format==='first-weights/lora-trace-1','Open a trace.json from the First Weights LoRA trainer.')
  const cfg=checkRecipe(raw.config)
  requireThat(typeof raw.model==='string' && /^[a-zA-Z0-9_-]{1,48}$/.test(raw.model) &&
    ['cpu','mps','cuda'].includes(raw.device),'Unrecognized model or training device.')
  const questions=raw.questions ?? []
  requireThat(Array.isArray(questions) && questions.length<=8,'Expected up to eight probe questions.')
  const descriptors=questions.map(q=>{
    requireThat(record(q) && (raw.labels===true ?
      typeof q.prompt==='string' && q.prompt.length>0 && q.prompt.length<=1024 : q.prompt==null),
      'Probe prompt and label mode disagree.')
    const length=integer(q.length,1,cfg.context,'Probe length')
    return raw.labels===true ? {length,prompt:q.prompt} : {length}
  })
  const read=value=>{
    const result=reading(value,cfg.context)
    if(descriptors.length) {
      requireThat(Array.isArray(value.probes) && value.probes.length===descriptors.length,'Expected one measurement per probe.')
      result.probes=value.probes.map((r,j)=>{
        const item=reading(r,descriptors[j].length)
        requireThat(Math.abs(item.targetP-Math.exp(-item.loss))<1e-5,'Inconsistent probe loss.')
        return item
      })
    } else requireThat(value.probes==null,'Missing probe description.')
    return result
  }
  const out={format:raw.format,config:cfg,model:raw.model,device:raw.device,questions:descriptors,
    baseParameters:integer(raw.baseParameters,1,Number.MAX_SAFE_INTEGER,'Base parameters'),
    trainablePerBranch:integer(raw.trainablePerBranch,1,Number.MAX_SAFE_INTEGER,'Adapter parameters'),
    training:integer(raw.training,cfg.context+1,2**31,'Train tokens'),
    validation:integer(raw.validation,cfg.context+1,2**31,'Validation tokens'),
    validationWindows:integer(raw.validationWindows,1,4,'Validation windows'),
    elapsed:decimal(raw.elapsed,0,1e10,'Elapsed time'), labels:raw.labels===true,tokens:{},
    base:read(raw.base)}
  requireThat(out.validationWindows===Math.min(4,Math.floor((out.validation-1)/cfg.context)),
    'Inconsistent validation window count.')
  if(out.labels) {
    requireThat(record(raw.tokens) && Object.keys(raw.tokens).length<10000,'Invalid token labels.')
    for(const [k,text] of Object.entries(raw.tokens)) {
      requireThat(/^\d{1,9}$/.test(k) && typeof text==='string' && text.length<=96, 'Invalid answer label.')
      out.tokens[k]=text
    }
  }
  requireThat(Array.isArray(raw.rows) && raw.rows.length && raw.rows.length<=cfg.steps+1,'Invalid number of observations.')
  let previous=-1
  out.rows=raw.rows.map((r,i)=>{
    const step=integer(r.step,previous+1,cfg.steps,'Step')
    requireThat(i || step===0,'Missing frozen baseline.')
    previous=step
    const sample={step}
    for(const s of ['A','B']){
      const v=sample[s]=read(r[s])
      if (v.probes) requireThat(v.probes.every((p,j)=>p.target===out.base.probes[j].target),'A probe target changed.')
      requireThat(v.target===out.base.target,'The probe target changed.')
      if(!step) requireThat(JSON.stringify(v)===JSON.stringify(out.base),'The adapters need identical starting predictions.')
      else {
        v.lr=decimal(r[s].lr,1e-12,.05,'Rate')
        v.gradient=decimal(r[s].gradient,0,1e12,'Gradient')
        v.train=decimal(r[s].train,0,1e8,'Training loss')
        const first=Math.max(1,cfg.ramp)
        const expected=cfg['rate'+s]*(step<=cfg.ramp ? step/cfg.ramp :
          cfg.schedule==='constant' ? 1 : .55+.45*Math.cos(Math.PI*(step-first)/(cfg.steps-first)))
        requireThat(Math.abs(v.lr-expected)<1e-10,'Reported rate differs from the schedule.')
      }
    }
    return sample
  })
  if(raw.control!=null) {
    out.controlStep=integer(raw.controlStep,1,previous,'Control step')
    requireThat(JSON.stringify(read(raw.control))===JSON.stringify(out.base) &&
      out.rows.some(r=>r.step===out.controlStep),'Disabled-adapter control differs from the frozen model.')
  }
  return out
}
