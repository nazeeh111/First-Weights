// Each prompt receives equal weight under both rules. Repeated dates retain
// their full multiplicity. The unit of uncertainty is an entire training run.
import assert from 'node:assert/strict'
import {writeFile} from 'node:fs/promises'
import {protocol,hash,read,seeds,bank,inputs} from './selection-bank.mjs'
import {stream} from '../docs/engine/data.js'
import {copying} from '../docs/lab/lessons.js'
import {checkProjection,verifyNumbers} from './verify-numbers.mjs'

const local=process.argv.includes('--local'),record=process.argv.includes('--record')
const compare=process.argv.includes('--compare')
assert.ok(!compare || (local&&!record))
const raw=await read(local||record?'work/selection/trials.json':'results/selection.json')
const {prompts,trials}=raw
const sum=a=>a.reduce((x,y)=>x+y,0)
const mean=a=>sum(a)/a.length
const exclusion=d=>d==null?'none':d===129?'immediate':'included'
function validate({protocol:tag,sources,prompts,device,key,trials,wallMs},expected,examples) {
  assert.equal(tag,protocol)
  assert.deepEqual(sources,expected)
  assert.deepEqual(prompts,examples)
  assert.equal(key,hash(JSON.stringify({protocol,sources,prompts,device})))
  assert.deepEqual(trials.map(t=>t.seed),seeds)
  assert.ok(wallMs>0 && Number.isFinite(wallMs))
  const {spec,texts}=copying()
  const count=texts.train.length-spec.context
  for(const t of trials) {
    assert.equal(t.key,key)
    assert.ok(t.cpuMs>0 && t.wallMs>0)
    assert.equal(t.steps.length,32)
    const random=stream(t.seed ^ 0x343fd)
    for(let k=0;k<128*spec.batch;k++)random.next()
    for(const [i,s] of t.steps.entries()) {
      assert.equal(s.step,129+i)
      assert.deepEqual(s.offsets,Array.from({length:8},()=>Math.floor(random.next()*count)))
      if(i)assert.equal(s.prior,t.steps[i-1].b)
      for(const v of [s.prior,s.b,s.a,s.changed,t.initial])assert.match(v,/^[0-9a-f]{8}$/)
      if(!i) {
        assert.equal(s.a,s.changed)
        assert.deepEqual(s.topA,s.topChanged)
      }
      for(const col of ['topA','topB','topChanged','gap','p','alternative'])assert.equal(s[col].length,24)
      for(const k of [s.topA,s.topB,s.topChanged])assert.ok(k.every(x=>Number.isInteger(x)&&x>=0&&x<10))
      for(const k of [s.gap,s.p,s.alternative])assert.ok(k.every(x=>typeof x==='number'&&x>=0&&x<=1))
      for(let j=0;j<prompts.length;j++) {
        assert.ok(s.gap[j]<=s.p[j] && s.p[j]>=.1)
        assert.ok(s.topChanged[j]===s.topB[j]?s.alternative[j]>=.1:s.alternative[j]<=.5)
      }
    }
  }
}
const expected=await inputs(),examples=await bank()
validate(raw,expected,examples)

const decisions=[]
const csv=[['seed','prompt','event','eligibility','eligible_prompts','own_flip','swapped_flips','swapped_dates','own_gap_pp','swapped_gap_pp','own_absolute_pp','swapped_absolute_pp']]
const triple=(own,others)=>({own,others,difference:own-others})
function summarize({seed,steps}) {
  const events=prompts.map((_,i)=>steps.find(s=>s.topA[i]!==s.topB[i])?.step??null)
  const eligible=events.flatMap((d,i)=>exclusion(d)==='included'?[i]:[])
  const n=eligible.length
  const date=i=>steps[events[i]-129]
  const cells=[]
  for(const [i,prompt] of prompts.entries()) {
    const head=[seed,prompt,events[i],exclusion(events[i]),n]
    if(!eligible.includes(i) || n<2) {
      csv.push([...head,events[i]===129?1:'','','','','','',''])
      continue
    }
    const flip=s=>Number(s.topB[i]!==s.topChanged[i])
    const gap=s=>100*s.gap[i]
    const shift=s=>100*Math.abs(s.p[i]-s.alternative[i])
    const own=date(i)
    const others=eligible.filter(j=>i!==j).map(date)
    const otherFlips=sum(others.map(flip))
    const pair=fn=>triple(fn(own),mean(others.map(fn)))
    const cell={flip:pair(flip),gap:pair(gap),shift:pair(shift)}
    csv.push([...head,flip(own),otherFlips,n-1,cell.gap.own,cell.gap.others,cell.shift.own,cell.shift.others])
    cells.push(cell)
  }
  const observations=[...new Set(eligible.map(i=>events[i]))].sort((a,b)=>a-b).map(step=>{
    const s=steps[step-129]
    // The public UI has exact winners, change coordinates and state checks.
    // Keep only the displayed precision here. Raw data retain full precision.
    const scaled=values=>values.map(x=>Math.round(x*1e6))
    return {step,b:s.b,changed:s.changed,from:s.topB.join(''),to:s.topChanged.join(''),
      p:scaled(s.p),alternative:scaled(s.alternative),gap:scaled(s.gap)}
  })
  const row={seed,events,eligible,observations}
  if(n>=2) {
    for(const field of ['flip','gap','shift']){
      const values=cells.map(c=>c[field])
      const scale=field==='flip'?100:1
      row[field]=triple(scale*mean(values.map(v=>v.own)),scale*mean(values.map(v=>v.others)))
    }
    const own=cells.reduce((m,c)=>m+c.flip.own,0)
    const cross=sum(cells.map(c=>Math.round(c.flip.others*(n-1))))
    row.flip.difference=100*(own*(n-1)-cross)/(n*(n-1))
    row.ownCount=own
    row.otherCount=cross
    decisions.push(row)
  }
  return row
}
const rows=trials.map(summarize)
const skipped=rows.filter(r=>r.eligible.length<2).map(r=>({seed:r.seed,reason:'Fewer than two eligible prompts'}))
const events=rows.flatMap(r=>r.events)
const paired=field=>decisions.length?Object.fromEntries(['own','others','difference'].map(k=>[k,mean(decisions.map(r=>r[field][k]))])):null
const counts={total:events.length,immediate:events.filter(d=>d===129).length,none:events.filter(x=>x==null).length,
  eligible:sum(rows.map(r=>r.eligible.length)),primary:sum(decisions.map(r=>r.eligible.length)),
  immediateFlips:sum(trials.map(t=>sum(t.steps[0].topB.map((b,j)=>Number(b!==t.steps[0].topChanged[j])))))}
assert.equal(counts.immediate,counts.immediateFlips)
assert.equal(counts.total,counts.immediate+counts.eligible+counts.none)
const values=decisions.map(r=>r.flip.difference)
const primary={...paired('flip'),seeds:values.length,positive:values.filter(x=>x>0).length,negative:values.filter(x=>x<0).length,
  equal:values.filter(x=>x===0).length,interval:null}
if(values.length>=2){
  const random=stream(741902)
  const boot=Array.from({length:10000},()=>mean(values.map(()=>values[Math.floor(random.next()*values.length)]))).sort((a,b)=>a-b)
  primary.interval=[boot[249],boot[9749]]
}
const costs={device:raw.device,wallMs:raw.wallMs,cpuMs:sum(trials.map(t=>t.cpuMs)),measuredMs:sum(trials.map(t=>t.wallMs)),
  trainingUpdates:seeds.length*(128+2*32),repeatUpdates:seeds.length*32,changedUpdates:seeds.length*32,
  probes:seeds.length*32*24*3}
const projection={protocol,prompts,counts,skipped,primary,gap:paired('gap'),shift:paired('shift'),costs,rows}
const table=csv.map(r=>r.join(',')).join('\n')+'\n'
if(record){
  for(const [path,content] of [['results/selection.json',JSON.stringify(raw)+'\n'],
    ['docs/runs/selection.json',JSON.stringify(projection)+'\n'],['results/selection.csv',table]])
    await writeFile(path,content,{flag:'wx'})
} else if(!local)await checkProjection('selection',projection,table)
if(compare){
  const saved=await read('results/selection.json')
  validate(saved,expected,examples)
  const extract=obj=>obj.trials.map(({seed,initial,steps})=>({seed,initial,steps}))
  const check=verifyNumbers(extract(saved),extract(raw),'selection')
  console.log('::notice::Selection comparison '+JSON.stringify({...check,seeds:seeds.length,probes:costs.probes}))
}
const {rows:unused,...report}=projection
console.log(JSON.stringify(report,null,2))
