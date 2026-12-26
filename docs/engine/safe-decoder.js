// Strict, single-file floating point Llama loader. No model code is ever
// imported. Tensor data is sliced in bounded tiles, never buffered wholesale.
import { integer,requireThat } from './data.js'

export const decoderBudget=Object.freeze({bytes:4*1024**3,positions:768,work:155e9,header:2**20,tile:4*1024**2})
const MiB=1024**2
const utf8=new TextEncoder()

async function jsonFile(file,max,tag){
  requireThat(file?.size>0&&file.size<=max,'Choose a valid '+tag+' file within the size limit.')
  try{return JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer()))}
  catch{throw Error('Could not parse '+tag+'. Use the original UTF-8 JSON file.')}
}

export function decoderShape(c){
  requireThat(c?.model_type==='llama'&&c.architectures?.length===1&&c.architectures[0]==='LlamaForCausalLM'&&
    c.hidden_act==='silu'&&!c.attention_bias&&!c.mlp_bias&&!c.rope_scaling&&!c.rope_interleaved&&
    !c.quantization_config&&!c.sliding_window&&!c.auto_map&&!c.attn_logit_softcapping&&!c.final_logit_softcapping&&
    (!c.pretraining_tp||c.pretraining_tp===1),'Use a dense, unquantized SmolLM2 base checkpoint.')
  const width=integer(c.hidden_size,8,2048,'Decoder width')
  const ff=integer(c.intermediate_size,8,8192,'Decoder inner width')
  const depth=integer(c.num_hidden_layers,1,32,'Decoder layers')
  const vocab=integer(c.vocab_size,256,65536,'Decoder vocabulary')
  const heads=integer(c.num_attention_heads,1,64,'Attention heads')
  const groups=integer(c.num_key_value_heads??heads,1,heads,'Key/value heads')
  const context=integer(c.max_position_embeddings,2,1e7,'Context')
  const size=width/heads
  requireThat(size%2===0 && heads%groups===0 && (c.head_dim??size)===size,'Incompatible rotary or grouped attention dimensions.')
  const theta=c.rope_theta??10000,epsilon=c.rms_norm_eps
  requireThat(Number.isFinite(theta)&&theta>=1&&theta<=1e7&&Number.isFinite(epsilon)&&epsilon>0&&epsilon<=.01,
    'Check the rotary base and normalization epsilon.')
  requireThat(typeof c.tie_word_embeddings==='boolean','Specify whether the word embeddings are tied.')
  return {width,ff,depth,vocab,heads,groups,size,context,theta,epsilon,tied:c.tie_word_embeddings}
}

function tensors(shape){
  const {width,ff,depth,vocab,groups,size,tied}=shape
  const expected=new Map([['model.embed_tokens.weight',[vocab,width]],['model.norm.weight',[width]]])
  if(!tied)expected.set('lm_head.weight',[vocab,width])
  for(let i=0;i<depth;i++){
    const prefix='model.layers.'+i+'.'
    for(const name of ['input_layernorm','post_attention_layernorm'])expected.set(prefix+name+'.weight',[width])
    for(const name of ['q','k','v','o']){
      expected.set(prefix+'self_attn.'+name+'_proj.weight',[name==='q'||name==='o'?width:groups*size,width])
    }
    for(const name of ['gate','up','down']){
      expected.set(prefix+'mlp.'+name+'_proj.weight',name==='down'?[width,ff]:[ff,width])
    }
  }
  return expected
}

async function digest(bytes){
  const hash=await crypto.subtle.digest('SHA-256',bytes)
  return Array.from(new Uint8Array(hash),n=>n.toString(16).padStart(2,'0')).join('')
}

const halfTable=()=>{
  const table=new Float32Array(65536)
  for(let i=0;i<table.length;i++){
    const exponent=(i>>10)&31,mantissa=i&1023
    table[i]=(i&32768?-1:1)*(exponent===31?NaN:exponent===0?mantissa*2**-24:(1+mantissa/1024)*2**(exponent-15))
  }
  return table
}
let halves
function unpack(bytes,dtype){
  const values=dtype==='F32'?new Float32Array(bytes):new Float32Array(bytes.byteLength/2)
  if(dtype==='BF16'){
    const data=new Uint16Array(bytes),words=new Uint32Array(values.buffer)
    for(let i=0;i<data.length;i++)words[i]=data[i]<<16
  }
  if(dtype==='F16'){
    halves??=halfTable()
    const data=new Uint16Array(bytes)
    for(let i=0;i<data.length;i++)values[i]=halves[data[i]]
  }
  for(let i=0;i<values.length;i++)if(!Number.isFinite(values[i]))throw Error('The model contains invalid floating-point values.')
  return values
}

export async function openDecoder({config,tokenizer,weights}){
  requireThat(globalThis.crypto?.subtle&&new Uint8Array(Uint16Array.of(1).buffer)[0]===1,
    'Open in a modern browser via HTTPS, localhost or the offline file.')
  const cfg=await jsonFile(config,MiB,'config.json')
  const shape=decoderShape(cfg)
  const tok=await jsonFile(tokenizer,16*MiB,'tokenizer.json')
  requireThat(weights?.size>=16&&weights.size<=decoderBudget.bytes,'Select one model.safetensors up to 4 GiB.')
  const prefix=new DataView(await weights.slice(0,8).arrayBuffer())
  const length=prefix.getBigUint64(0,true)
  requireThat(length>1n&&length<=BigInt(decoderBudget.header)&&length%8n===0n,'Invalid tensor header.')
  const offset=8+Number(length)
  const header=await jsonFile(weights.slice(8,offset),decoderBudget.header,'safetensors header')
  const files=tensors(shape), blocks=new Map()
  requireThat(Object.keys(header).filter(k=>k!=='__metadata__').length===files.size,
    'Unexpected tensor count. Use a single unquantized model.safetensors file.')
  let parameters=0
  for(const [name,dims] of files){
    const desc=header[name]
    requireThat(desc&&Array.isArray(desc.shape)&&desc.shape.length===dims.length&&desc.shape.every((d,i)=>d===dims[i]),
      'Missing or incompatible '+name)
    const {dtype,data_offsets:bounds}=desc
    requireThat(['BF16','F32','F16'].includes(dtype)&&Array.isArray(bounds)&&bounds.length===2&&bounds.every(Number.isSafeInteger),
      'Only BF16, FP32 and FP16 tensors are supported.')
    const [from,to]=bounds, count=dims.reduce((a,b)=>a*b), bytes=dtype==='F32'?4:2
    requireThat(from>=0&&to-from===count*bytes&&offset+to<=weights.size,'Invalid tensor boundaries.')
    blocks.set(name,{name,start:offset+from,end:offset+to,dtype,bytes,dims})
    parameters+=count
  }
  let position=offset
  for(const entry of [...blocks.values()].sort((a,b)=>a.start-b.start)){
    requireThat(position===entry.start,'Overlapping or missing tensor bytes.')
    position=entry.end
  }
  requireThat(position===weights.size,'Trailing data in tensor file.')
  const hashes=new Map()
  async function read(block,row=0,n=1){
    const cols=block.dims.at(-1)
    const first=block.start+row*cols*block.bytes
    const end=first+n*cols*block.bytes
    requireThat(first>=block.start&&first<end&&end<=block.end,'Read outside model block.')
    const raw=await weights.slice(first,end).arrayBuffer()
    requireThat(raw.byteLength===end-first,'Incomplete read. Select the original file again.')
    return raw
  }
  async function lookup(name,id){
    const block=blocks.get(name)
    return unpack(await read(block,id),block.dtype)
  }
  async function visit(name,fn){
    const block=blocks.get(name)
    const cols=block.dims.at(-1), rows=block.dims[1]?block.dims[0]:1
    const n=Math.floor(decoderBudget.tile/(cols*block.bytes))
    const signatures=[]
    for(let j=0;j<rows;j+=n){
      const raw=await read(block,j,Math.min(n,rows-j))
      signatures.push(await digest(raw))
      fn(unpack(raw,block.dtype),j)
    }
    hashes.set(name,signatures)
  }
  async function identity(){
    requireThat(hashes.size===files.size,'All tensors must be checked before saving.')
    // Chunk digest, distinct from the Python compiler's file digest. Binds
    // every raw tile, its type, name and shape plus config and tokenizer.
    const refs=[]
    for(const file of [config,tokenizer,weights.slice(0,offset)])refs.push(await digest(await file.arrayBuffer()))
    for(const name of [...files.keys()].sort())refs.push([name,hashes.get(name)])
    return digest(utf8.encode(JSON.stringify(['first-weights/tiles-1',...refs])))
  }
  return {shape,parameters,tok,lookup,visit,identity}
}
