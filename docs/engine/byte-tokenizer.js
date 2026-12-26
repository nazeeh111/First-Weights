// SmolLM2's byte-level BPE uses the printable byte alphabet, isolated
// digits and GPT-style boundaries. Merge pairs come only from the selected
// tokenizer.json. Refuse unsupported preprocessing instead of guessing.
import { integer,requireThat } from './data.js'

function bytesToCharacters(){
  let next=256
  return Array.from({length:256},(_,b)=>String.fromCodePoint(
    b>=33 && b<=126 || b>=161 && b<=172 || b>=174 ? b : next++))
}

const splitPattern=/'(?:s|t|re|ve|m|ll|d)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu
const utf8=new TextEncoder()

export function byteTokenizer(raw,vocab){
  const model=raw?.model, rules=raw?.pre_tokenizer
  const sequence=rules?.type==='Sequence'?rules.pretokenizers:[rules]
  const byte=sequence?.at(-1)
  const digits=sequence?.length===2 && sequence[0].type==='Digits' && sequence[0].individual_digits===true
  requireThat(model?.type==='BPE' && !model.dropout && !model.unk_token && !model.ignore_merges &&
    !model.byte_fallback && !model.continuing_subword_prefix && !model.end_of_word_suffix &&
    raw.normalizer==null && raw.post_processor==null && raw.decoder?.type==='ByteLevel' &&
    (sequence?.length===1||digits) && byte?.type==='ByteLevel' && byte.use_regex===true && byte.add_prefix_space===false,
    'Use the original SmolLM2 base tokenizer with byte-level BPE and no postprocessor.')
  const byId=new Array(vocab), byWord=new Map()
  for(const [text,id] of Object.entries(model.vocab)){
    requireThat(text&&text.length<=1024&&integer(id,0,vocab-1,'Vocabulary ID')===id&&byId[id]==null,'Invalid vocabulary.')
    byId[id]=text
    byWord.set(text,id)
  }
  const alphabet=bytesToCharacters()
  const bytes=new Map(alphabet.map((c,i)=>[c,i]))
  // SmolLM2 omits some unused control and invalid UTF-8 bytes. Require
  // ordinary printable bytes here and every actually used byte below.
  requireThat(byWord.size===vocab&&alphabet.slice(32,127).every(c=>byWord.has(c)),'Incomplete printable vocabulary.')
  const added=raw.added_tokens??[]
  requireThat(Array.isArray(added)&&added.length<=1024,'Unsupported added tokens.')
  for(const item of added)requireThat(item.special===true&&byId[item.id]===item.content&&item.content.length>0,
    'Only built-in special tokens are supported.')
  const special=new Set(added.map(item=>item.content))
  requireThat(Array.isArray(model.merges)&&model.merges.length<=2*vocab,'Invalid BPE merges.')
  const priority=new Map()
  for(const [rank,entry] of model.merges.entries()){
    const pair=typeof entry==='string'?entry.split(' '):entry
    requireThat(Array.isArray(pair)&&pair.length===2&&byWord.has(pair[0])&&byWord.has(pair[1])&&
      byWord.has(pair[0]+pair[1]),'A BPE merge is missing from the vocabulary.')
    const key=byWord.get(pair[0])*vocab+byWord.get(pair[1])
    requireThat(!priority.has(key),'Repeated BPE merge.')
    priority.set(key,{rank,id:byWord.get(pair[0]+pair[1])})
  }

  const cache=new Map()
  function encodePiece(text){
    if(cache.has(text))return cache.get(text)
    let ids=Array.from(utf8.encode(text),n=>byWord.get(alphabet[n]))
    requireThat(ids.every(Number.isInteger),'A character has no byte token in the selected vocabulary.')
    while(ids.length>1){
      let selected
      for(let j=0;j+1<ids.length;j++){
        const pair=priority.get(ids[j]*vocab+ids[j+1])
        if(pair&&(!selected||selected.rank>pair.rank))selected=pair
      }
      if(!selected)break
      const next=[]
      for(let j=0;j<ids.length;j++){
        if(j+1<ids.length&&priority.get(ids[j]*vocab+ids[j+1])===selected){next.push(selected.id);j++}
        else next.push(ids[j])
      }
      ids=next
    }
    cache.set(text,ids)
    return ids
  }
  function encode(text){
    requireThat(text.length<=1200,'Prompt is too long.')
    for(const item of special)requireThat(!text.includes(item),'Keep special tokens out of the lesson.')
    const groups=digits?text.split(/(\p{N})/u):[text]
    const ids=[]
    for(const group of groups)for(const [part] of group.matchAll(splitPattern)){
      ids.push(...encodePiece(part))
    }
    return ids
  }
  const decode=id=>{
    const value=byId[id]
    if(special.has(value))return value
    return new TextDecoder().decode(Uint8Array.from([...value],c=>bytes.get(c)))
  }
  return {encode,decode}
}

const valid=(s,n)=>typeof s==='string'&&s.trim().length>0&&[...s].length<=n&&!/[\x00-\x1f\ud800-\udfff]/u.test(s)
const group=(v,lo,hi)=>Array.isArray(v)&&v.length>=lo&&v.length<=hi
const roles=['teach','test','guard','check']

export function tokenizeLesson(plan,tokenizer){
  requireThat(valid(plan?.name,48)&&group(plan?.labels,2,32)&&group(plan?.lessons,1,12),
    'Use a lesson name, 2–32 single-token labels and 1–12 subjects.')
  const seen=new Set(),names=new Set(),tokens=new Set()
  const labels=plan.labels.map((text,i)=>{
    requireThat(valid(text,48),'Enter a word for each label.')
    const ids=tokenizer.encode(text)
    requireThat(ids.length===1&&!tokens.has(ids[0]),'Answer '+(i+1)+' must use one distinct token. Try a shorter word.')
    tokens.add(ids[0])
    return {text,id:ids[0]}
  })
  const rows=[], subjects=[]
  for(const [i,item] of plan.lessons.entries()){
    requireThat(valid(item?.name,32)&&!names.has(item.name),'Give each subject a short unique name.')
    names.add(item.name)
    subjects.push({name:item.name,target:integer(item.target,0,labels.length-1,'Target word')})
    for(const role of roles){
      requireThat(group(item[role],1,8),'Add 1–8 questions to each set.')
      for(const prompt of item[role]){
        requireThat(rows.length<64,'Use up to 64 total prompts.')
        requireThat(valid(prompt,512)&&!seen.has(prompt.trim()),'Keep all prompts short and distinct.')
        seen.add(prompt.trim())
        const prefix=tokenizer.encode(prompt)
        const key=prefix.join(',')
        requireThat(prefix.length>=1&&prefix.length<=128&&!tokens.has(key),'Use unique prompts of 1 to 128 tokens.')
        tokens.add(key)
        for(const {id,text} of labels){
          const full=tokenizer.encode(prompt+text)
          requireThat(full.length===prefix.length+1&&full.at(-1)===id&&prefix.every((v,i)=>full[i]===v),
            'Prompt '+(rows.length+1)+' changes the answer token. Check spacing at the boundary.')
        }
        rows.push({subject:i,role,prompt,prefix})
      }
    }
  }
  return {name:plan.name,labels,subjects,rows}
}
