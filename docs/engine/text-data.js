import { requireThat, stream } from './data.js'

export const datasetLimit=4*1024*1024
export const maxRows=10000
export const roleNames=['train','validation','test']

// Parse the delimited format exported by spreadsheets, including escaped
// quotes, CRLF and quoted fields spanning multiple physical lines.
function delimited(raw,separator) {
  const rows=[]
  let cells=[], field='', quoted=false, closed=false
  function endField(){
    requireThat(cells.length<128,'Use a table with at most 128 columns.')
    cells.push(field)
    field=''
    closed=false
  }
  function endRow(){
    endField()
    if(cells.some(c=>c.trim()))rows.push(cells)
    requireThat(rows.length<=maxRows+1,'Use up to 10,000 examples.')
    cells=[]
  }
  for(let i=0;i<raw.length;i++){
    const c=raw[i]
    if(quoted){
      if(c!=='"')field+=c
      else if(raw[i+1]==='"'){field+='"';i++}
      else {quoted=false;closed=true}
    }else if(c===separator)endField()
    else if(c==='\r'||c==='\n'){
      endRow()
      if(c==='\r'&&raw[i+1]==='\n')i++
    }else if(c==='"'&&!field&&!closed)quoted=true
    else if(closed)requireThat(c===' ','Unexpected character after a closing quote near row '+(rows.length+1)+'.')
    else field+=c
  }
  requireThat(!quoted,'Close the quotation marks near row '+(rows.length+1)+'.')
  endRow()
  return rows
}

export function textBytes(s){return new TextEncoder().encode(s).length}

export function parseDataset(value){
  requireThat(typeof value==='string'&&value.length<=datasetLimit&&textBytes(value)<=datasetLimit,
    'Choose up to 4 MiB of UTF-8 data.')
  const raw=value.trimStart()
  requireThat(raw.length,'Add some examples first.')
  if(raw.startsWith('{')||raw.startsWith('[')){
    let data=[]
    try{
      if(raw.startsWith('['))data=JSON.parse(raw)
      else for(const line of raw.split(/\r?\n/))if(line.trim())data.push(JSON.parse(line))
    }catch{throw Error('Could not read JSON. Use an array or one object per line. Check example '+(data.length+1)+'.')}
    requireThat(Array.isArray(data)&&data.length<=maxRows,'Choose up to 10,000 JSON records.')
    return data
  }
  const first=raw.split(/\r?\n/,1)[0]
  const sep=first.includes('\t')?'\t':first.includes(';')&&!first.includes(',')?';':','
  const [header,...lines]=delimited(raw,sep)
  const keys=header?.map(k=>k.trim().toLowerCase())??[]
  requireThat(keys.includes('text')&&keys.includes('label')&&new Set(keys).size===keys.length,
    'Start with the column names text,label. An optional split column accepts train, validation or test.')
  return lines.map((cells,i)=>{
    requireThat(cells.length===keys.length,'Check the number of columns on row '+(i+2)+'. Put quotes around text with commas.')
    return {text:cells[keys.indexOf('text')],label:cells[keys.indexOf('label')],split:cells[keys.indexOf('split')]}
  })
}

export const normalizeText=s=>s.normalize('NFKC').toLowerCase().replace(/\s+/gu,' ').trim()

// Keep splitting independent of the model seed. No validation or test term
// contributes a vocabulary entry. Explicit assignments survive round trips.
export function prepareDataset(input) {
  const original=typeof input==='string'?parseDataset(input):input
  requireThat(Array.isArray(original)&&original.length>=4&&original.length<=maxRows,
    'Use 4 to 10,000 labeled examples with at least two categories.')
  const rows=[], labels=[], groups=new Map(), seen=new Map()
  let bytes=0, duplicates=0
  for(const [i,item] of original.entries()){
    const row='Example '+(i+1)
    requireThat(typeof item?.text==='string'&&typeof item.label==='string'&&
      (item.split==null||typeof item.split==='string'),row+' needs text and label strings.')
    const text=item.text.trim(), label=item.label.normalize('NFKC').trim()
    requireThat(text.length&&text.length<=4096&&!/[\u0000\ud800-\udfff]/u.test(text),
      row+' needs between 1 and 4,096 characters of valid text.')
    requireThat(label.length&&label.length<=48&&!/[\p{C}]/u.test(label),
      row+' needs a short category name, up to 48 characters.')
    bytes+=textBytes(text)+textBytes(label)
    requireThat(bytes<=datasetLimit,'Use up to 4 MiB of examples.')
    const split=item.split?.trim().toLowerCase()||''
    requireThat(!split||roleNames.includes(split),row+' needs train, validation or test in the split column.')
    const key=normalizeText(text), prev=seen.get(key)
    if(prev){
      requireThat(prev.label===label,row+' conflicts with example '+prev.number+'. Choose one label for the same text.')
      requireThat(prev.split===split,row+' appears in two splits. Remove the overlap with example '+prev.number+'.')
      duplicates++
      continue
    }
    seen.set(key,{label,split,number:i+1})
    if(!groups.has(label)){
      requireThat(!labels.some(v=>normalizeText(v)===normalizeText(label)),row+' uses different capitalization or spacing for an existing label.')
      requireThat(labels.length<32,'Use between 2 and 32 distinct labels.')
      labels.push(label)
      groups.set(label,[])
    }
    const record={text,label,split}
    rows.push(record)
    groups.get(label).push(record)
  }
  requireThat(groups.size>=2,'Include at least two labels to compare.')
  const auto=!rows.some(r=>r.split)
  requireThat(auto||rows.every(r=>r.split),'Set a split for every row, or leave all splits blank for an automatic split.')
  const random=stream(1701)
  if(auto)for(const group of groups.values()){
    requireThat(group.length>=2,'Give each label at least two different examples. Six or more leaves room for a final test.')
    for(let j=group.length-1;j>0;j--){
      const k=Math.floor(random.next()*(j+1))
      const item=group[j]
      group[j]=group[k]
      group[k]=item
    }
    const n=group.length, valid=Math.max(1,Math.round(n*.15)), test=n<6?0:valid
    group.forEach((v,i)=>{v.split=i<test?'test':i<test+valid?'validation':'train'})
  }
  labels.sort()
  const sets={train:[],validation:[],test:[]}
  rows.forEach((row,i)=>sets[row.split].push(i))
  const counts=labels.map(label=>{
    const count={label,train:0,validation:0,test:0}
    for(const r of groups.get(label))count[r.split]++
    requireThat(count.train>0,'Every category needs a training example. Check the split column.')
    return count
  })
  requireThat(sets.validation.length,'Reserve some validation examples or omit the split column.')
  requireThat(sets.train.length>=2,'Keep at least two training examples.')
  return {rows,labels,counts,sets,duplicates,auto,bytes}
}

// CSV is for spreadsheet review. Prefix cells that a spreadsheet might
// interpret as formulas. JSONL is the lossless exchange format.
export function csvCell(value){
  let s=String(value)
  if(typeof value==='string'&&/^\s*[=+@\-\t\r]/u.test(s))s="'"+s
  return '"'+s.replaceAll('"','""')+'"'
}

export function datasetJSONL(rows) {
  return rows.map(({text,label,split})=>JSON.stringify({text,label,split})).join('\n')+'\n'
}

export function scoreLabels(expected,predicted,k){
  requireThat(expected.length===predicted.length&&k>=2&&k<=32,'Label counts differ.')
  const matrix=Array.from({length:k},()=>Array(k).fill(0))
  let correct=0
  for(let j=0;j<expected.length;j++){
    const a=expected[j],b=predicted[j]
    requireThat(Number.isInteger(a)&&a>=0&&a<k&&Number.isInteger(b)&&b>=0&&b<k,'Invalid label index.')
    matrix[a][b]++
    if(a===b)correct++
  }
  const perLabel=matrix.map((row,j)=>{
    const support=row.reduce((s,v)=>s+v,0)
    const calls=matrix.reduce((s,r)=>s+r[j],0)
    const hits=row[j]
    return {support, calls, hits, recall:support?hits/support:null,precision:calls?hits/calls:null,
      f1:support+calls?2*hits/(support+calls):null}
  })
  const covered=perLabel.filter(x=>x.f1!=null)
  return {matrix,perLabel,correct,total:expected.length,accuracy:expected.length?correct/expected.length:null,
    macroF1:covered.length?covered.reduce((s,x)=>s+x.f1,0)/covered.length:null}
}
