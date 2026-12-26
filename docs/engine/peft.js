// A deterministic ZIP with stored entries. No untrusted filename or path is
// ever included. Use PEFT's on-disk parameter names, without an adapter ID.
import { factors } from './readout.js'
import { requireThat } from './data.js'

const utf8=s=>new TextEncoder().encode(s)
const json=v=>utf8(JSON.stringify(v,null,2)+'\n')
const moments=Uint32Array.from({length:256},(_,c)=>{
  for(let i=0;i<8;i++)c=(c>>>1)^((c&1)?0xedb88320:0)
  return c>>>0
})

function crc(bytes){
  let c=-1
  for(const n of bytes)c=(c>>>8)^moments[(c^n)&255]
  return (c^-1)>>>0
}

function zip(files){
  const items=Object.entries(files).map(([key,bytes])=>({name:utf8(key),bytes}))
  const length=items.reduce((n,{name,bytes})=>n+76+2*name.length+bytes.length,22)
  const file=new Uint8Array(length)
  const view=new DataView(file.buffer)
  let p=0
  const short=n=>{view.setUint16(p,n,true);p+=2}
  const long=n=>{view.setUint32(p,n,true);p+=4}
  const add=b=>{file.set(b,p);p+=b.length}
  function header({bytes,name,sum},extra){
    short(20);short(0);short(0);short(0);short(33) // v2, stored, 1980-01-01
    long(sum);long(bytes.length);long(bytes.length);short(name.length);short(0)
    if(extra!==undefined){
      short(0);short(0);short(0);long(0);long(extra)
    }
    add(name)
  }
  for(const item of items){
    item.start=p
    item.sum=crc(item.bytes)
    long(0x04034b50)
    header(item)
    add(item.bytes)
  }
  const start=p
  for(const item of items){
    long(0x02014b50);short(20)
    header(item,item.start)
  }
  const size=p-start
  long(0x06054b50);short(0);short(0);short(items.length);short(items.length)
  long(size);long(start);short(0)
  requireThat(p===length,'Adapter archive failed its size check.')
  return file
}

function tensors({a,b,rank,width,vocab}){
  const boundary=a.length*4, end=boundary+b.length*4
  const names={
    __metadata__:{format:'pt'},
    'base_model.model.lm_head.lora_A.weight':{dtype:'F32',shape:[rank,width],data_offsets:[0,boundary]},
    'base_model.model.lm_head.lora_B.weight':{dtype:'F32',shape:[vocab,rank],data_offsets:[boundary,end]}
  }
  const header=utf8(JSON.stringify(names))
  const n=Math.ceil(header.length/8)*8
  const file=new Uint8Array(n+8+end)
  const view=new DataView(file.buffer)
  view.setUint32(0,n,true)
  file.set(header,8)
  file.fill(32,8+header.length,8+n)
  let i=8+n
  for(const block of [a,b])for(const value of block){
    requireThat(Number.isFinite(Math.fround(value)),'This adapter exceeds the float32 range.')
    view.setFloat32(i,value,true)
    i+=4
  }
  return file
}

export function adapterZip(branch,state,settings,{publicVela=false,omit=-1}={}){
  requireThat(state.pass>0,'Train at least one step before exporting.')
  const {model}=branch.pack
  const config={
    base_model_name_or_path:publicVela?'HuggingFaceTB/SmolLM2-1.7B':null,
    revision:publicVela?model.revision:null,task_type:'CAUSAL_LM',peft_type:'LORA',inference_mode:true,
    r:settings.rank,lora_alpha:settings.rank,lora_dropout:0,bias:'none',target_modules:['lm_head']
  }
  const record={format:'first-weights/output-adapter-1',identity:model.identity,settings,pass:state.pass,
    protect:branch.protect,omit,scale:branch.scale,mutableRows:branch.pack.labels.map(v=>v.id)}
  return zip({
    'adapter_config.json':json(config),
    'adapter_model.safetensors':tensors(factors(branch,state,settings)),
    'first_weights.json':json(record),
    'README.txt':utf8('First Weights | Output adapter\n\n'+
      'Use peft.PeftModel.from_pretrained with the same local causal LM.\n'+
      'Load it as a separate adapter. Merging into a tied embedding can change the input.\n'+
      'No base weights, prompts or optimizer state are bundled. Weights can still encode private data.\n'+
      'Keep the original feature file and saved experiment for retraining.\n')
  })
}
