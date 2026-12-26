// Local inference with the exact label head and final attention adapters
// exported by native.classify. No weight download, no executable model code.
import {requireThat,integer} from './data.js'
import {openDecoder,decoderBudget} from './safe-decoder.js'
import {byteTokenizer} from './byte-tokenizer.js'
import {treeFor,decoderLayer,multiply,normalize} from './decoder.js'
import {sha256} from './archive.js'
import {probabilities,argmax} from './model.js'

const format='first-weights/sequence-browser-1'
const query='\nTopic:'
export const sequenceLimit=16*1024**2

function matrix(encoded,size){
  requireThat(typeof encoded==='string'&&encoded.length===4*Math.ceil(4*size/3),'Unexpected adapter matrix size.')
  const bytes=atob(encoded)
  requireThat(bytes.length===size*4,'Truncated adapter weights.')
  const floats=new Float32Array(Uint8Array.from(bytes,x=>x.charCodeAt(0)).buffer)
  requireThat(floats.every(Number.isFinite),'Adapter coefficients must be finite.')
  return floats
}

async function readAdapter(file,shape){
  requireThat(file?.size>0&&file.size<=sequenceLimit,'Select a .fwsequence.json file up to 16 MiB.')
  let data
  try{data=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer()))}
  catch{throw Error('Could not parse the sequence adapter. Export it again from the Python trainer.')}
  const p=data?.payload
  requireThat(p?.format===format&&data.sha256===await sha256(JSON.stringify(p)),
    'Invalid sequence adapter or checksum. Export it again.')
  const {base,width,depth,kv,adapters,labels}=p
  requireThat(typeof base==='string'&&/^[0-9a-f]{64}$/.test(base)&&depth===shape.depth&&
    width===shape.width&&kv===shape.groups*shape.size,'The selected base and adapter architectures differ.')
  const rank=integer(p.rank,1,64,'Adapter rank')
  const epoch=integer(p.epoch,1,60,'Epoch')
  const context=integer(p.context,8,Math.min(512,shape.context),'Adapter context')
  requireThat(Array.isArray(labels)&&labels.length>=2&&labels.length<=32&&new Set(labels).size===labels.length&&
    labels.every(s=>typeof s==='string'&&s.trim()&&s.length<=48&&!/[\p{C}]/u.test(s)),'Invalid adapter labels.')
  requireThat(Array.isArray(adapters)&&adapters.length>=1&&adapters.length<=depth,'Check adapted layer count.')
  function pair(x,size){
    requireThat(Array.isArray(x)&&x.length===2,'Missing adapter factors.')
    return [matrix(x[0],rank*width),matrix(x[1],size*rank)]
  }
  return {base,labels,rank,context,epoch,head:matrix(p.head,labels.length*width),
    adapters:adapters.map(layer=>({rank,q:pair(layer.q,width),v:pair(layer.v,kv)}))}
}

export async function planSequence(files,messages){
  requireThat(Array.isArray(messages)&&messages.length>0&&messages.length<=32,'Use 1 to 32 messages, one per line.')
  const source=await openDecoder(files)
  const {shape,parameters}=source
  const adapter=await readAdapter(files.adapter,shape)
  const tokenizer=byteTokenizer(source.tok,shape.vocab)
  const suffix=tokenizer.encode(query), limit=adapter.context-suffix.length
  requireThat(limit>0&&suffix.length,'Use a compatible tokenizer and a longer context.')
  const cut=[]
  const prefixes=messages.map(text=>{
    requireThat(typeof text==='string'&&text.trim().length&&text.length<=1200&&!/[\x00\ud800-\udfff]/u.test(text),
      'Use nonempty messages up to 1,200 characters.')
    const ids=tokenizer.encode(text.trim())
    cut.push(ids.length>limit)
    return {prefix:[...ids.slice(0,limit),...suffix]}
  })
  const {nodes,last}=treeFor(prefixes)
  const baseWork=parameters-shape.vocab*shape.width*(shape.tied?1:2)
  const work=nodes.length*(baseWork*(1+adapter.adapters.length/shape.depth)+adapter.adapters.length*4*shape.width*adapter.rank)
  requireThat(nodes.length<=decoderBudget.positions&&work<=decoderBudget.work,
    'This batch exceeds the on-device compute budget. Use fewer, shorter messages or the Python predictor.')
  return {...adapter,nodes,last,source,work,cut,prefixes}
}

function predict(vectors,count,head,k){
  const logits=new Float32Array(k*count)
  multiply(vectors,vectors.length/count,head,logits,k,0)
  requireThat(logits.every(Number.isFinite),'Invalid model output. Check the files.')
  return Array.from({length:count},(_,j)=>{
    const row=Array.from(logits.subarray(k*j,k*(j+1)))
    return {logits:row,probabilities:Array.from(probabilities(row)),top:argmax(row)}
  })
}

// Read the frozen prefix of the network once. At the first edited layer
// branch the residual stream. Both paths end with the same trained head.
export async function runSequence(task,onProgress=()=>{}){
  const {nodes,last,source,adapters,head,labels,base,cut}=task
  const {width,depth,tied}=source.shape
  const progress=(value,title)=>onProgress({value,title,total:depth+2})
  const embedding='model.embed_tokens.weight'
  progress(0,'Reading token embeddings')
  const state=new Float32Array(width*nodes.length)
  const cache=new Map()
  for(const [i,node] of nodes.entries()){
    if(!cache.has(node.token))cache.set(node.token,await source.lookup(embedding,node.token))
    state.set(cache.get(node.token),i*width)
  }
  await source.visit(embedding,()=>{})
  if(!tied)await source.visit('lm_head.weight',()=>{})
  const start=depth-adapters.length
  let control
  for(let i=0;i<depth;i++){
    progress(i+1,'Layer '+(i+1)+' of '+depth+(i>=start?' · comparing with adapters off':''))
    if(i===start)control=state.slice()
    await decoderLayer(source,nodes,state,i,i<start?null:adapters[i-start])
    if(control)await decoderLayer(source,nodes,control,i)
  }
  async function read(stream){
    const final=new Float32Array(last.length*width)
    last.forEach((id,i)=>final.set(stream.subarray(id*width,(id+1)*width),i*width))
    const vectors=await normalize(source,'model.norm.weight',final)
    return predict(vectors,last.length,head,labels.length)
  }
  progress(depth+1,'Checking the base files')
  const on=await read(state),off=await read(control)
  requireThat(await source.identity()===base,
    'The base files differ from the training checkpoint. Select the original model, tokenizer and config.')
  progress(depth+2,'Comparison ready')
  return {on,off,cut,labels,epoch:task.epoch}
}
