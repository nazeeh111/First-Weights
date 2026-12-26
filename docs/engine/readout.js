// Train a low-rank edit of a frozen decoder's final linear map. Only the
// specified rows can move. A single fixed log partition over all other rows
// is sufficient for exact next-token cross entropy on the measured prompts.
import {integer,requireThat,stream} from './data.js'

export const packFormat='first-weights/features-1'
export const maxPasses=128
export const packLimit=4*1024*1024
const roles=['teach','test','guard','check']
const number=(v,cap=1e5)=>Number.isFinite(v)&&Math.abs(v)<=cap
const word=(s,n)=>typeof s==='string'&&!!s.trim()&&[...s].length<=n&&!/[\x00-\x1f\ud800-\udfff]/u.test(s)
const list=(v,min,max)=>Array.isArray(v)&&v.length>=min&&v.length<=max
const dot=(a,b)=>{
  let sum=0
  for(let i=0;i<a.length;i++)sum+=a[i]*b[i]
  return sum
}
const norm=v=>Math.sqrt(dot(v,v))
const zeros=n=>new Float64Array(n)
const scaled=(v,k)=>v.map(x=>x*k)

function decode(encoded,width){
  requireThat(typeof encoded==='string' && encoded.length===4*Math.ceil(width*4/3),'Check the measured vector length.')
  const raw=atob(encoded)
  requireThat(raw.length===4*width && btoa(raw)===encoded,'Malformed measurement.')
  const bytes=new DataView(Uint8Array.from(raw,c=>c.charCodeAt(0)).buffer)
  const row=Float64Array.from({length:width},(_,i)=>bytes.getFloat32(4*i,true))
  requireThat(row.every(v=>number(v))&&norm(row)>1e-6,'Expected finite, nonempty measured vectors.')
  return row
}

export function features(pack){
  requireThat(pack?.format===packFormat && word(pack.name,48),'Open a First Weights feature file.')
  const {model,labels,subjects,rows}=pack
  requireThat(word(model?.name,96) && (model.revision===null||word(model.revision,96)) &&
    typeof model.identity==='string' && /^[\da-f]{64}$/.test(model.identity),'Check the frozen model identity.')
  const width=integer(model.width,8,8192,'Width')
  const size=integer(model.vocab,8,262144,'Vocabulary')
  integer(model.parameters,width*size,Number.MAX_SAFE_INTEGER,'Frozen parameters')
  requireThat(list(labels,2,Math.min(32,size-4)) && list(subjects,1,12) && list(rows,4,64),'Check the number of labels, subjects and prompts.')
  const validId=id=>Number.isSafeInteger(id)&&id>=0&&id<size
  const ids=new Set(), words=new Set()
  for(const label of labels){
    requireThat(validId(label?.id)&&!ids.has(label.id)&&word(label.text,48)&&!words.has(label.text),'Use distinct single-token answers.')
    ids.add(label.id)
    words.add(label.text)
  }
  const counts=[], names=new Set()
  for(const s of subjects){
    requireThat(word(s?.name,32)&&!names.has(s.name),'Check the subject names.')
    names.add(s.name)
    integer(s.target,0,labels.length-1,'Answer')
    counts.push({teach:0,test:0,guard:0,check:0})
  }
  const seen=new Set()
  const vectors=rows.map(row=>{
    requireThat(word(row?.prompt,512)&&!seen.has(row.prompt.trim()),'Every feature needs a distinct prompt.')
    seen.add(row.prompt.trim())
    integer(row.length,1,128,'Prompt tokens')
    integer(row.subject,0,subjects.length-1,'Subject')
    requireThat(roles.includes(row.role)&&++counts[row.subject][row.role]<=8,'Check how the prompts are split.')
    requireThat(list(row.scores,labels.length,labels.length)&&row.scores.every(x=>number(x))&&number(row.other)&&
      list(row.top,4,4),'Check the original token scores.')
    const tokens=new Set(ids)
    for(const [i,t] of row.top.entries()){
      requireThat(validId(t?.id)&&!tokens.has(t.id)&&typeof t.text==='string'&&t.text.length<=128&&number(t.score)
        &&(!i||t.score<=row.top[i-1].score),'Check the fixed top tokens.')
      tokens.add(t.id)
    }
    const largest=row.top[0].score
    const floor=largest+Math.log(row.top.reduce((sum,v)=>sum+Math.exp(v.score-largest),0))
    requireThat(row.other>=floor-1e-7 && row.other<=largest+Math.log(size-ids.size)+1e-7,'Invalid frozen vocabulary mass.')
    return decode(row.vector,width)
  })
  requireThat(counts.every(count=>roles.every(role=>count[role]>0)),'Each subject needs practice, test, protected and unseen control prompts.')
  const indices=Object.fromEntries(roles.map(role=>[role,rows.flatMap((r,i)=>r.role===role?[i]:[])]))
  return {pack,vectors,indices}
}

// Modified Gram-Schmidt with a second pass for nearly parallel questions.
// Protection explicitly uses the selected guard vectors, never their answers.
export function residual(row,basis){
  const v=row.slice()
  for(let repeat=0;repeat<2;repeat++)for(const unit of basis){
    const amount=dot(v,unit)
    for(let j=0;j<v.length;j++)v[j]-=amount*unit[j]
  }
  return v
}

export function prepareReadout(data,protect,fixedScale){
  const {pack,vectors,indices}=data
  const basis=[]
  if(protect)for(const id of indices.guard){
    const v=residual(vectors[id],basis), n=norm(v)
    if(n>1e-10*norm(vectors[id]))basis.push(scaled(v,1/n))
  }
  // A single scalar per branch can be folded into the exported adapter.
  // Fit it to the practice rows only. Do not normalize individual prompts.
  const projected=vectors.map(v=>residual(v,basis))
  const scale=fixedScale??Math.sqrt(indices.teach.reduce((s,i)=>s+dot(projected[i],projected[i]),0)/indices.teach.length)
  requireThat(Number.isFinite(scale)&&scale>1e-7,'The protected vectors leave no trainable direction. Try a different prompt set.')
  const x=projected.map(v=>scaled(v,1/scale))
  const train=indices.teach.map(i=>x[i])
  const kernel=x.map(v=>Float64Array.from(train,t=>dot(v,t)))
  requireThat(kernel.every(v=>v.every(x=>number(x,1e4))),'The prompt vectors are ill-conditioned. Check the feature file.')
  return {pack,indices,train,protect,basis:basis.length,scale,kernel}
}

export function recipeFor(pack,options={}){
  const {targets=pack.subjects.map(s=>s.target),rank=8,seed=42,rate=.3,momentum=.8}=options
  integer(seed,0,0xffffffff,'Seed')
  integer(rank,1,32,'Rank')
  requireThat(number(rate)&&rate>=.0001&&rate<=2 && number(momentum)&&momentum>=0&&momentum<=.99,
    'Choose a learning rate from 0.0001 to 2 and momentum from 0 to 0.99.')
  requireThat(list(targets,pack.subjects.length,pack.subjects.length),'Pick an answer for each subject.')
  return {seed,rank,rate,momentum,targets:targets.map(v=>integer(v,0,pack.labels.length-1,'Label'))}
}

export function initialReadout(prepared,settings){
  const random=stream(settings.seed)
  const coef=zeros(settings.rank*prepared.train.length)
  // Zero first factor and a seeded second factor. The initial delta is zero.
  const output=Float64Array.from({length:prepared.pack.labels.length*settings.rank},
    ()=>Math.sqrt(3/settings.rank)*(2*random.next()-1))
  return {pass:0,coef,output,velocity:zeros(coef.length),drift:zeros(output.length)}
}

function inner(row,weights,offset){
  let s=0
  for(let k=0;k<row.length;k++)s+=row[k]*weights[offset+k]
  return s
}

export function scoreReadout(prepared,state,id){
  const {pack,kernel}=prepared, row=pack.rows[id], k=kernel[id]
  const rank=state.coef.length/k.length
  const latent=Float64Array.from({length:rank},(_,r)=>inner(k,state.coef,r*k.length))
  const logits=row.scores.map((s,i)=>s+inner(latent,state.output,i*rank))
  const pivot=Math.max(row.other,...logits)
  const partition=pivot+Math.log(Math.exp(row.other-pivot)+logits.reduce((sum,s)=>sum+Math.exp(s-pivot),0))
  const probs=logits.map(s=>Math.exp(s-partition))
  let best=-1, top=row.top[0].id, high=row.top[0].score
  for(let i=0;i<logits.length;i++){
    if(logits[i]>high || (logits[i]===high && pack.labels[i].id<top)){
      best=i;top=pack.labels[i].id;high=logits[i]
    }
  }
  return {latent,logits,partition,probs,rest:Math.exp(row.other-partition),best,top,p:Math.exp(high-partition)}
}

// A = C X, where the practice features X never change. A full-batch SGD
// gradient w.r.t. A is itself a linear combination of the same rows. Store
// its coefficients, not dL/dC (which would apply the Gram matrix twice).
export function updateReadout(prepared,state,settings,omit=-1) {
  const {train,indices,kernel,pack}=prepared, {rank,targets,rate,momentum}=settings
  requireThat(state.pass<maxPasses,'At the end of this run. Rewind or change the lesson.')
  const masked=Array.isArray(omit)?new Set(omit):null
  if(masked)for(const j of masked)integer(j,0,train.length-1,'Omitted term')
  else integer(omit,-1,train.length-1,'Example')
  const count=train.length
  const first=zeros(state.coef.length), last=zeros(state.output.length)
  let loss=0
  for(let k=0;k<count;k++){
    if(k===omit||masked?.has(k))continue
    const i=indices.teach[k]
    const {logits,latent,partition,probs}=scoreReadout(prepared,state,i)
    const target=targets[pack.rows[i].subject]
    loss+=(partition-logits[target])/count
    for(let l=0;l<probs.length;l++){
      const d=(probs[l]-Number(l===target))/count
      for(let r=0;r<rank;r++){
        last[l*rank+r]+=d*latent[r]
        first[r*count+k]+=d*state.output[l*rank+r]
      }
    }
  }
  let square=dot(last,last)
  for(let r=0;r<rank;r++){
    for(let k=0;k<count;k++){
      square+=first[r*count+k]*inner(kernel[indices.teach[k]],first,r*count)
    }
  }
  const gradient=Math.sqrt(Math.max(0,square))
  const clip=1/Math.max(1,gradient)
  const velocity=first.map((g,i)=>g*clip+momentum*state.velocity[i])
  const drift=last.map((g,i)=>g*clip+momentum*state.drift[i])
  const coef=state.coef.map((v,i)=>v-rate*velocity[i])
  const output=state.output.map((v,i)=>v-rate*drift[i])
  requireThat(Number.isFinite(loss)&&Number.isFinite(gradient)&&coef.every(x=>number(x))&&output.every(x=>number(x)),
    'That step was unstable. Lower the rate or momentum.')
  return {pass:state.pass+1,coef,output,velocity,drift,loss,gradient,clip}
}

// The other-token scores do not move. Include all their probability mass
// in total variation distance, even if the most likely word stays the same.
export function measureReadout(prepared,state,settings,original) {
  const {pack,indices}=prepared
  const answers=pack.rows.map((row,i)=>{
    const {probs,rest,top,p,best,partition,logits}=scoreReadout(prepared,state,i)
    const target=settings.targets[row.subject]
    const base=original?.answers[i]
    const tv=!base?0:(probs.reduce((s,x,j)=>s+Math.abs(x-base.probs[j]),0)+Math.abs(rest-base.rest))/2
    return {top,p,best,probs,rest,hit:target===best,goal:probs[target],loss:partition-logits[target],
      changed:!!base&&base.top!==top,tv}
  })
  const metrics={}
  for(const role of roles){
    const set=indices[role].map(i=>answers[i])
    const avg=field=>set.reduce((s,v)=>s+v[field],0)/set.length
    metrics[role]={n:set.length,hits:set.filter(x=>x.hit).length,flips:set.filter(x=>x.changed).length,
      loss:avg('loss'),p:avg('goal'),tv:avg('tv')}
  }
  return {pass:state.pass,answers,metrics,gradient:state.gradient,clip:state.clip}
}

// Explain the exact change in the margin of the requested answer over its
// current strongest rival. These summands are not leave-one-out effects.
export function marginReadout(prepared,state,settings,i){
  const {pack,indices,kernel}=prepared
  const row=pack.rows[i], target=settings.targets[row.subject]
  const {logits,probs,partition}=scoreReadout(prepared,state,i)
  let runner=-1, high=row.top[0].score, rival=row.top[0]
  for(let j=0;j<logits.length;j++){
    if(j!==target&&(logits[j]>high || (logits[j]===high && pack.labels[j].id<rival.id))){
      runner=j;high=logits[j];rival=pack.labels[j]
    }
  }
  const base=row.scores[target]-(runner===-1?high:row.scores[runner])
  const contributions=indices.teach.map((id,j)=>{
    let v=0
    for(let r=0;r<settings.rank;r++){
      const weight=state.output[target*settings.rank+r]-(runner<0?0:state.output[runner*settings.rank+r])
      v+=weight*state.coef[r*indices.teach.length+j]
    }
    return {id,j,similarity:kernel[i][j],value:v*kernel[i][j]}
  })
  return {base,margin:logits[target]-high,rival,contributions,partition,probs,logits}
}

// Fold the scalar and projection into an ordinary pair of LoRA matrices.
// Train rows are already orthogonal to the protected subspace.
export function factors(prepared,state,settings){
  const {scale,train,pack}=prepared
  const {width,vocab}=pack.model, {rank}=settings
  const a=zeros(width*rank), b=zeros(vocab*rank)
  for(let r=0;r<rank;r++){
    for(let i=0;i<train.length;i++){
      const multiplier=state.coef[r*train.length+i]/scale
      for(let d=0;d<width;d++)a[r*width+d]+=multiplier*train[i][d]
    }
  }
  for(const [i,label] of pack.labels.entries())b.set(state.output.subarray(i*rank,(i+1)*rank),label.id*rank)
  return {a,b,width,rank,vocab}
}
