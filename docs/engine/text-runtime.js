// A self-contained deployment runtime. The module and HTML exporters include
// this exact function. Only this audited source becomes code. A model supplies
// numbers and label strings, never functions or executable markup.
export function textRuntime(){
  const format='first-weights/text-classifier-1'
  const check=(ok,msg)=>{if(!ok)throw Error(msg)}
  const words=text=>{
    check(typeof text==='string'&&text.length<=4096&&!/[\u0000\ud800-\udfff]/u.test(text),
      'Use up to 4,096 characters per message.')
    const normalized=text.normalize('NFKC').toLowerCase()
    // Keep ideographs individually searchable even without spaces.
    return normalized.match(/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]|(?:(?![\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}])[\p{L}\p{M}\p{N}])+|[\p{S}]/gu)??[]
  }
  // Store feature IDs in the model instead of a copy of the corpus.
  // These are lookup keys, not a privacy or anonymization guarantee.
  function hash(s){
    let h=2166136261
    for(let j=0;j<s.length;j++)h=Math.imul(h^s.charCodeAt(j),16777619)
    return h>>>0
  }
  function terms(word){
    if(/^\p{N}+$/u.test(word))return [hash('n')]
    const raw=hash('w'+word)
    return word.length>=5?[raw,hash('p'+word.slice(0,4))]:[raw]
  }
  function dictionary(lexicon){
    const ids=new Map(lexicon.map((key,i)=>[key,i+2]))
    return function encode(text){
      const parts=words(text)
      const tokens=parts.map(w=>terms(w).map(k=>ids.get(k)).filter(Boolean))
      return {parts,tokens}
    }
  }
  function sequence({tokens},context,omit=-1){
    const ids=[]
    let matched=0,used=0,truncated=false
    for(let i=0;i<tokens.length;i++){
      if(i===omit||!tokens[i].length)continue
      matched++
      if(ids.length>=context-1)truncated=true
      else{
        used++
        for(const item of tokens[i]){
          if(ids.length===context-1){truncated=true;break}
          ids.push(item)
        }
      }
    }
    ids.push(1)
    return {ids,matched,used,words:tokens.length-(omit<0?0:1),truncated}
  }
  function unpack(text,size){
    check(typeof text==='string'&&text.length===4*Math.ceil(size*4/3),'Unexpected size for the classifier weights.')
    const bytes=atob(text)
    check(bytes.length===size*4,'Incomplete classifier weights.')
    const view=new DataView(Uint8Array.from(bytes,ch=>ch.charCodeAt(0)).buffer)
    const out=new Float32Array(size)
    for(let i=0;i<size;i++){
      out[i]=view.getFloat32(i*4,true)
      check(Number.isFinite(out[i]),'The classifier contains a non-finite weight.')
    }
    return out
  }
  function open(file){
    check(file?.format===format,'Choose a First Weights text classifier.')
    const {labels,lexicon,architecture}=file
    check(Array.isArray(labels)&&labels.length>=2&&labels.length<=32&&new Set(labels).size===labels.length&&
      labels.every(label=>typeof label==='string'&&label.trim()&&label.length<=48&&!/[\p{C}]/u.test(label)),'Check the class names.')
    check(Array.isArray(lexicon)&&lexicon.length>=1&&lexicon.length<=8192&&
      lexicon.every(v=>v===(v>>>0))&&new Set(lexicon).size===lexicon.length,'Check the classifier vocabulary.')
    const {context:t,width:d,heads,layers}=architecture??{}
    check([t,d,heads,layers].every(Number.isSafeInteger)&&t>=4&&t<=64&&d>=4&&d<=64&&
      heads>=1&&heads<=4&&!(d%heads)&&layers>=1&&layers<=4,'Unsupported classifier architecture.')
    check(Number.isInteger(file.step)&&file.step>=0&&file.step<=1e6,'Check the training step.')
    const reviewLabel=file.reviewLabel??''
    check(reviewLabel===''||labels.includes(reviewLabel),'Choose an existing review label.')
    const threshold=file.threshold
    check(typeof threshold==='number'&&threshold>=0&&threshold<=1,'Check the review threshold.')
    const vocab=lexicon.length+2, k=labels.length, h=d/heads
    check(['transformer','bayes'].includes(file.algorithm),'Check the classifier type.')
    const bayes=file.algorithm==='bayes'
    const count=bayes?(vocab+1)*k:(vocab+t)*d+8*d*d*layers+d*k
    const w=unpack(file.weights,count)
    const encode=dictionary(lexicon)
    function normalize(logits){
      let top=0
      for(let j=1;j<k;j++)if(logits[j]>logits[top])top=j
      const scores=Array.from(logits,v=>Math.exp(v-logits[top]))
      const sum=scores.reduce((a,b)=>a+b,0)
      check(Number.isFinite(sum),'Invalid prediction. Check the model file.')
      return {top,probabilities:scores.map(num=>num/sum)}
    }
    function forward(ids){
      if(bayes){
        const scores=Array.from(w.subarray(0,k))
        for(const id of ids)if(id>1)for(let j=0;j<k;j++)scores[j]+=w[k+id*k+j]
        return normalize(scores)
      }
      const n=ids.length, x=new Float32Array(n*d)
      for(let i=0;i<n;i++)for(let j=0;j<d;j++)x[i*d+j]=w[ids[i]*d+j]+w[(vocab+i)*d+j]
      let start=(vocab+t)*d
      function project(a,m,b){
        const y=new Float32Array(n*b)
        for(let i=0;i<n;i++)for(let j=0;j<b;j++){
          let dot=0
          for(let u=0;u<m;u++)dot+=a[i*m+u]*w[start+u*b+j]
          y[i*b+j]=dot
        }
        start+=m*b
        return y
      }
      function rms(){
        const out=new Float32Array(x.length)
        for(let i=0;i<n;i++){
          let sum=0
          for(let j=0;j<d;j++)sum+=x[i*d+j]**2
          const scale=1/Math.sqrt(sum/d+1e-5)
          for(let j=0;j<d;j++)out[i*d+j]=x[i*d+j]*scale
        }
        return out
      }
      function add(y){for(let j=0;j<x.length;j++)x[j]+=y[j]}
      const scale=1/Math.sqrt(h)
      for(let layer=0;layer<layers;layer++){
        const z=rms(), q=project(z,d,d),key=project(z,d,d),v=project(z,d,d)
        const a=new Float32Array(n*d),p=new Float32Array(n)
        for(let head=0;head<heads;head++)for(let i=0;i<n;i++){
          const base=head*h, dest=base+i*d
          let max=-Infinity,total=0
          for(let j=0;j<=i;j++){
            let dot=0
            for(let u=0;u<h;u++)dot+=q[dest+u]*key[base+j*d+u]
            p[j]=dot*scale
            max=Math.max(max,p[j])
          }
          for(let j=0;j<=i;j++)total+=p[j]=Math.exp(p[j]-max)
          for(let j=0;j<=i;j++)p[j]/=total
          for(let u=0;u<h;u++){
            let sum=0
            for(let j=0;j<=i;j++)sum+=p[j]*v[base+j*d+u]
            a[dest+u]=sum
          }
        }
        add(project(a,d,d))
        const hidden=project(rms(),d,2*d)
        for(let j=0;j<hidden.length;j++)hidden[j]=Math.tanh(hidden[j])
        add(project(hidden,2*d,d))
      }
      return normalize(project(rms(),d,k).slice(-k))
    }
    function reviewReason(info,cutoff){
      return !info.used?'No known words':info.truncated?'Input truncated':info.matched*2<info.words?'Too few known words':
        reviewLabel&&info.label===reviewLabel?'Review label':info.score<cutoff?'Below threshold':''
    }
    function predict(text,cutoff=threshold){
      check(typeof cutoff==='number'&&cutoff>=0&&cutoff<=1,'Choose a threshold between 0 and 1.')
      const {ids,...info}=sequence(encode(text),t)
      const {top,probabilities}=forward(ids)
      const score=probabilities[top]
      const reason=reviewReason({...info,score,label:labels[top]},cutoff)
      return {label:labels[top],score,probabilities,review:!!reason,reason,...info}
    }
    return {predict,reviewReason,reviewLabel,labels:labels.slice(),threshold,parameters:count,step:file.step,algorithm:file.algorithm}
  }
  return {format,words,terms,dictionary,sequence,open}
}
