// Entirely synthetic miniature checkpoint. Exercises the browser file
// path without bundling any model weights or local training text.
export function smallFiles({tied=true,dtype='F32',mutate=()=>{},hidden=8}={}){
  const config={architectures:['LlamaForCausalLM'],model_type:'llama',hidden_act:'silu',
    hidden_size:hidden,num_hidden_layers:2,num_attention_heads:2,num_key_value_heads:1,intermediate_size:16,
    max_position_embeddings:128,rms_norm_eps:1e-5,rope_theta:10000,tie_word_embeddings:tied,vocab_size:260}
  const alphabet=Array.from({length:256},(_,i)=>String.fromCharCode(i))
  let cursor=256
  for(let i=0;i<256;i++)if(i<=32||i>=127&&i<=160||i===173)alphabet[i]=String.fromCharCode(cursor++)
  const vocab=Object.fromEntries(alphabet.map((key,i)=>[key,i]))
  Object.assign(vocab,{ab:256,'Ġa':257,'Ġb':258,'<eos>':259})
  const tokenizer={model:{type:'BPE',vocab,merges:[['a','b'],'Ġ a','Ġ b']},
    added_tokens:[{content:'<eos>',special:true,id:259}],pre_tokenizer:{type:'Sequence',pretokenizers:[
      {type:'Digits',individual_digits:true},{type:'ByteLevel',use_regex:true,add_prefix_space:false}]},
    decoder:{type:'ByteLevel'}}
  let offset=0
  const header={},blocks=[]
  function add(name,...shape){
    const n=shape.reduce((a,b)=>a*b)
    const data=new Float32Array(n)
    for(let i=0;i<n;i++)data[i]=name.includes('norm')?1:Math.round(Math.cos(3*blocks.length+i*3.31)*15)/128
    const bits=new Uint32Array(data.buffer)
    // Values are exact multiples of 2⁻⁷, including after conversion.
    const raw=dtype==='F32'?data:Uint16Array.from(bits,u=>dtype==='BF16'?u>>>16:
      !(u&0x7fffffff)?0:((u>>>16)&32768)|(((u>>>23)-112)<<10&31744)|((u>>>13)&1023))
    header[name]={shape,dtype,data_offsets:[offset,offset+raw.byteLength]}
    blocks.push(raw)
    offset+=raw.byteLength
  }
  add('model.embed_tokens.weight',260,8)
  if(!tied)add('lm_head.weight',260,8)
  add('model.norm.weight',8)
  for(let i=0;i<2;i++){
    const name='model.layers.'+i+'.'
    for(const key of ['input_layernorm','post_attention_layernorm'])add(name+key+'.weight',8)
    for(const key of ['q','k','v','o'])add(name+'self_attn.'+key+'_proj.weight',key==='k'||key==='v'?4:8,8)
    for(const key of ['up','gate'])add(name+'mlp.'+key+'_proj.weight',16,8)
    add(name+'mlp.down_proj.weight',8,16)
  }
  mutate({header,blocks,tokenizer,config})
  const raw=JSON.stringify(header)
  const aligned=raw.padEnd(Math.ceil(raw.length/8)*8)
  const size=new ArrayBuffer(8)
  new DataView(size).setBigUint64(0,BigInt(aligned.length),true)
  return {config:new Blob([JSON.stringify(config)]),tokenizer:new Blob([JSON.stringify(tokenizer)]),
    weights:new Blob([size,aligned,...blocks])}
}

export function smallLesson(){
  return {name:'Tiny',labels:[' a',' b'],lessons:[
    {name:'A',target:0,teach:['A cat'],test:['A cat or'],guard:['A clear sky'],check:['A bright sky']},
    {name:'B',target:1,teach:['A dog'],test:['A dog or'],guard:['A red bird'],check:['A blue bird']}
  ]}
}
