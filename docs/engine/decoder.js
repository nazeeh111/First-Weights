// Streaming, inference-only Llama decoder used to prepare private features.
// Retain a node once per unique token prefix. Attention visits only its own
// ancestors, so no prompt can read a sibling's keys or values.
import { requireThat } from './data.js'
import { byteTokenizer,tokenizeLesson } from './byte-tokenizer.js'
import { openDecoder,decoderBudget } from './safe-decoder.js'
import { features,packFormat } from './readout.js'

export function treeFor(rows){
  const nodes=[],edges=new Map()
  const last=rows.map(({prefix})=>{
    let parent=-1
    for(const token of prefix){
      const key=(parent+1)*65536+token
      if(!edges.has(key)){
        edges.set(key,nodes.length)
        nodes.push({token,path:[...(nodes[parent]?.path??[]),nodes.length]})
      }
      parent=edges.get(key)
    }
    return parent
  })
  return {nodes,last}
}

export async function planDecoder(files,lesson){
  const source=await openDecoder(files)
  const {shape,parameters}=source
  const tokenizer=byteTokenizer(source.tok,shape.vocab)
  const plan=tokenizeLesson(lesson,tokenizer)
  const {nodes,last}=treeFor(plan.rows)
  const head=shape.vocab*shape.width
  const work=nodes.length*(parameters-head*(shape.tied?1:2))+last.length*head
  requireThat(nodes.every(v=>v.path.length<=shape.context),'A prompt exceeds this model’s context.')
  requireThat(nodes.length<=decoderBudget.positions&&work<=decoderBudget.work,
    'This lesson exceeds the local computation budget. Use fewer, shorter prompts or the Python feature builder.')
  return {source,tokenizer,plan,nodes,last,work}
}

// Out = input × weightᵀ. Process four prefixes per inner loop so each
// coefficient is reused from a single contiguous block of the selected file.
export function multiply(input,d,weights,out,w,start){
  const n=input.length/d, rows=weights.length/d
  for(let i=0;i<rows;i++){
    const row=i*d,col=start+i
    let k=0
    for(;k+3<n;k+=4){
      let a=0,b=0,c=0,e=0
      const off=k*d
      for(let j=0;j<d;j++){
        const t=weights[row+j],p=off+j
        a+=input[p]*t
        b+=input[p+d]*t
        c+=input[p+2*d]*t
        e+=input[p+3*d]*t
      }
      const p=k*w+col
      out[p]=a
      out[p+w]=b
      out[p+2*w]=c
      out[p+3*w]=e
    }
    for(;k<n;k++){
      let sum=0
      const off=k*d
      for(let j=0;j<d;j++)sum+=input[off+j]*weights[row+j]
      out[k*w+col]=sum
    }
  }
}

async function project(source,name,input,d,w){
  const out=new Float32Array(input.length/d*w)
  await source.visit(name,(block,start)=>multiply(input,d,block,out,w,start))
  return out
}

export async function normalize(source,name,input){
  const {width,epsilon}=source.shape
  const normalized=new Float32Array(input.length)
  await source.visit(name,scale=>{
    for(let i=0;i<input.length;i+=width){
      let squares=0
      for(let j=0;j<width;j++)squares+=input[i+j]**2
      const factor=1/Math.sqrt(squares/width+epsilon)
      for(let j=0;j<width;j++)normalized[i+j]=input[i+j]*factor*scale[j]
    }
  })
  return normalized
}

function addResidual(state,delta){
  for(let j=0;j<state.length;j++)state[j]+=delta[j]
}

function rotate(nodes,shape,q,k){
  const {size,theta,heads,groups}=shape
  for(let j=0;j<nodes.length;j++){
    const pos=nodes[j].path.length-1
    if(!pos)continue
    for(let i=0;i<size/2;i++){
      const angle=pos/theta**(2*i/size)
      const c=Math.cos(angle),s=Math.sin(angle)
      for(const [mat,h] of [[q,heads],[k,groups]]){
        for(let r=0;r<h;r++){
          const a=(j*h+r)*size+i,b=a+size/2,x=mat[a],y=mat[b]
          mat[a]=x*c-y*s
          mat[b]=y*c+x*s
        }
      }
    }
  }
}

export function attend(nodes,shape,q,k,v){
  const {size,heads,groups}=shape
  const out=new Float32Array(q.length)
  const scale=1/Math.sqrt(size)
  rotate(nodes,shape,q,k)
  for(let i=0;i<nodes.length;i++){
    const {path}=nodes[i]
    const score=new Float64Array(path.length)
    for(let head=0;head<heads;head++){
      const group=Math.floor(head*groups/heads)
      const start=(i*heads+head)*size
      let max=-Infinity
      for(let j=0;j<path.length;j++){
        const offset=(path[j]*groups+group)*size
        let dot=0
        for(let d=0;d<size;d++)dot+=q[start+d]*k[offset+d]
        score[j]=dot*scale
        max=Math.max(max,score[j])
      }
      let total=0
      for(let j=0;j<path.length;j++){
        score[j]=Math.exp(score[j]-max)
        total+=score[j]
      }
      for(let d=0;d<size;d++){
        let sum=0
        for(let j=0;j<path.length;j++)sum+=score[j]*v[(path[j]*groups+group)*size+d]
        out[start+d]=sum/total
      }
    }
  }
  return out
}

// A sequence classifier can carry learned PEFT query/value factors.
// Leave the original path untouched if the caller supplies no adapter.
function addAdapter(input,output,projection,width,channels,rank){
  const [a,b]=projection
  const hidden=new Float32Array(input.length/width*rank)
  multiply(input,width,a,hidden,rank,0)
  const delta=new Float32Array(output.length)
  multiply(hidden,rank,b,delta,channels,0)
  // The sequence export fixes alpha to twice the rank and dropout to 0.
  for(let i=0;i<delta.length;i++)output[i]+=2*delta[i]
}

export async function decoderLayer(source,nodes,state,index,adapter=null){
  const {width,size,groups,ff}=source.shape
  const path='model.layers.'+index+'.'
  const act=await normalize(source,path+'input_layernorm.weight',state)
  const self=key=>path+'self_attn.'+key+'_proj.weight'
  const q=await project(source,self('q'),act,width,width)
  const k=await project(source,self('k'),act,width,size*groups)
  const v=await project(source,self('v'),act,width,size*groups)
  if(adapter?.q)addAdapter(act,q,adapter.q,width,width,adapter.rank)
  if(adapter?.v)addAdapter(act,v,adapter.v,width,size*groups,adapter.rank)
  const mix=attend(nodes,source.shape,q,k,v)
  addResidual(state,await project(source,self('o'),mix,width,width))
  const pre=await normalize(source,path+'post_attention_layernorm.weight',state)
  const gate=await project(source,path+'mlp.gate_proj.weight',pre,width,ff)
  const up=await project(source,path+'mlp.up_proj.weight',pre,width,ff)
  for(let i=0;i<gate.length;i++)gate[i]=up[i]*gate[i]/(1+Math.exp(-gate[i]))
  addResidual(state,await project(source,path+'mlp.down_proj.weight',gate,ff,width))
  requireThat(state.every(Number.isFinite),'The model produced non-finite activations. Try another checkpoint.')
}

function compress(row,vector,logits,tokenizer,labels){
  const ids=new Set(labels.map(v=>v.id))
  const best=[]
  for(let id=0;id<logits.length;id++)if(!ids.has(id)){
    const score=logits[id]
    if(best.length===4 && score<=best[3].score)continue
    best.push({id,score})
    best.sort((a,b)=>b.score-a.score||a.id-b.id)
    if(best.length>4)best.pop()
  }
  const top=best.map(v=>({...v,text:[...tokenizer.decode(v.id)].slice(0,64).join('')}))
  let rest=0
  for(let j=0;j<logits.length;j++)if(!ids.has(j))rest+=Math.exp(logits[j]-top[0].score)
  const other=top[0].score+Math.log(rest)
  return {subject:row.subject,role:row.role,prompt:row.prompt,length:row.prefix.length,
    vector:btoa(String.fromCharCode(...new Uint8Array(vector.buffer,vector.byteOffset,vector.byteLength))),
    scores:labels.map(v=>logits[v.id]),other,top}
}

export async function runDecoder(task,onProgress=()=>{},observe){
  const {source,plan,tokenizer,nodes,last}=task
  const {shape,parameters}=source
  const {depth,width,tied,vocab}=shape
  const state=new Float32Array(nodes.length*width)
  const embedding='model.embed_tokens.weight'
  const table=new Map()
  const progress=(value,title)=>onProgress({value,title,total:depth+3})
  progress(0,'Reading the input tokens')
  for(const [i,{token}] of nodes.entries()){
    if(!table.has(token))table.set(token,await source.lookup(embedding,token))
    state.set(table.get(token),i*width)
  }
  if(!tied)await source.visit(embedding,()=>{})
  for(let i=0;i<depth;i++){
    progress(i+1,'Decoder layer '+(i+1)+' of '+depth)
    await decoderLayer(source,nodes,state,i)
    if(observe)observe(state.slice(last[0]*width,(last[0]+1)*width))
  }
  progress(depth+1,'Scoring all '+vocab.toLocaleString('en-US')+' words')
  const final=new Float32Array(width*last.length)
  last.forEach((id,i)=>final.set(state.subarray(id*width,(id+1)*width),i*width))
  const vectors=await normalize(source,'model.norm.weight',final)
  const logits=await project(source,tied?embedding:'lm_head.weight',vectors,width,vocab)
  const rows=plan.rows.map((row,j)=>compress(row,vectors.subarray(j*width,(j+1)*width),
    logits.subarray(j*vocab,(j+1)*vocab),tokenizer,plan.labels))
  progress(depth+2,'Checking measurements and file identity')
  const model={name:'Local Llama decoder',width,parameters,vocab,revision:null,identity:await source.identity()}
  const pack={format:packFormat,name:plan.name,model,labels:plan.labels,subjects:plan.subjects,rows}
  features(pack)
  progress(depth+3,'Ready to train')
  return pack
}
