import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import test from 'node:test'
import {activityDeadline} from '../docs/lab/deadline.js'
import {onSheetClose} from '../docs/lab/ui.js'
import {changedAt,stepLabel,winnerRuns,warmupChart} from '../docs/lab/history.js'
import {dateCase,dateRoute,validateStudy,checkStudyCase,studyOutcome,ownFlips,studyVocab} from '../docs/lab/cases.js'
import {decisionAddress} from '../docs/lab/decision-view.js'
import {checkpointText,numericView} from '../docs/lab/access.js'
import {distributionStrip} from '../docs/lab/network.js'
import {movieFor,lens} from '../docs/lab/stage.js'
import {stories} from '../docs/runs/frames.js'
import {recipe} from '../docs/lab/lessons.js'

test('a long background suspension cannot consume the verification budget',()=>{
  const visibility=new EventTarget()
  const hold=hidden=>{visibility.hidden=hidden;visibility.dispatchEvent(new Event('visibilitychange'))}
  let now=0,fire=0,seq=0
  const timers=new Map()
  const alarm=()=>activityDeadline(()=>fire++,50,visibility,()=>now,(fn,delay)=>{
    timers.set(++seq,[fn,now+delay])
    return seq
  },id=>timers.delete(id))
  const step=ms=>{
    now+=ms
    for(const [func,at] of timers.values())if(at<=now)func()
  }
  alarm()
  step(15);hold(true);step(90000)
  assert.equal(fire,0)
  hold(false);step(34)
  assert.equal(fire,0)
  step(1)
  assert.equal(fire,1)
  hold(true)
  const cancel=alarm()
  step(100000);hold(false);step(35);cancel();step(90)
  assert.equal(fire,1)
  assert.equal(timers.size,0)
})

test('a close event queued before a replay opened cannot cancel that replay',()=>{
  const sheet=new EventTarget()
  const root={isConnected:true}
  sheet.open=true
  let calls=0
  onSheetClose(sheet,root,()=>calls++)
  sheet.dispatchEvent(new Event('close'))
  assert.equal(calls,0)
  sheet.open=false
  sheet.dispatchEvent(new Event('close'))
  sheet.dispatchEvent(new Event('close'))
  assert.equal(calls,1)
})

test('winner bands keep brief reversals and never interpolate or bridge a fork',()=>{
  const series=[1,1,3,1,1,1,2].map(v=>[v,.2])
  assert.deepEqual(winnerRuns(series,6,4),[
    {id:1,from:0,to:1},{id:3,from:2,to:2},{id:1,from:3,to:4},{id:1,from:5,to:5},{id:2,from:6,to:6}
  ])
  assert.equal(changedAt(series,1,1),2)
  assert.equal(changedAt(series,3,-1),2)
  assert.equal(changedAt(series,6,1),null)
  for(const {trail,score,vocab,config} of [stories.copy,stories.flags,stories.conflict]){
    for(const path of ['A','B']){
      const rows=winnerRuns(trail[path],trail[path].length-1,config.warmup)
      assert.deepEqual(rows.flatMap(r=>Array(r.to-r.from+1).fill(r.id)),trail[path].map(r=>r[0]))
    }
    const step=config.warmup+score.first
    assert.match(stepLabel(trail,vocab,step,config.warmup),/Branch A predicts .* Branch B predicts/)
  }
})

test('the first view uses only measured pre-fork samples and full normalized distributions',()=>{
  for(const key of ['copy','flags','conflict']){
    const m=movieFor(key)
    const h=warmupChart(m,0)
    assert.equal((h.match(/class="sample-pair/g)??[]).length,m.config.warmup/m.readings.interval+1)
    const clean={...m,frames:m.frames.filter(f=>f.step<=m.config.warmup)}
    assert.equal(warmupChart(clean,0),h)
    for(const f of m.frames) {
      const probe=f.b??f.a
      const html=distributionStrip(probe,m.vocab,{answer:m.vocab[m.trail.target]})
      const widths=[...html.matchAll(/<i class="[^"]*" style="width:([^%"]+)%/g)].map(r=>Number(r[1])/100)
      assert.equal(widths.length,m.vocab.length)
      assert.ok(widths.every((n,i)=>Math.abs(n-probe.probs[i])<1e-13))
      assert.ok(Math.abs(widths.reduce((a,b)=>a+b)-1)<1e-13)
    }
  }
})

test('numbers and announcements use the checkpoint, distinguish branches and escape user tokens',()=>{
  const m=movieFor('copy')
  const {a,b,step}=m.frames.at(-1)
  const vocab=m.vocab.slice()
  vocab[a.top]='<'
  const info={vocab,step,side:'B',shared:false,spec:m.config.spec,probe:b,other:a,prompt:'<b>&',lens:lens(m.config.spec)}
  const sheet=numericView(info)
  assert.match(sheet,/&lt;b&gt;&amp;/)
  assert.doesNotMatch(sheet,/<bdi><<\/bdi>/)
  assert.match(sheet,/Step 639/)
  assert.match(checkpointText({...info,first:true}),/First disagreement\. Branch A predicts.*Branch B predicts/)
})

test('numerical comparisons include every changed token but do not invent an edited flow',()=>{
  const m=movieFor('copy')
  const {a,b,step}=m.frames.at(-1)
  const p={step,side:'B',spec:m.config.spec,vocab:m.vocab,probe:b,other:a,prompt:m.config.prompt,lens:lens(m.config.spec)}
  const before=JSON.stringify(b)
  // A change to a scalar weight can supply just the logits and probabilities.
  const alternate={top:a.top,probs:a.probs}
  const html=numericView({...p,edited:alternate})
  assert.match(html,/Original attention from the last token/)
  assert.match(html,/Original readout/)
  assert.doesNotMatch(html,/Edited activation values/)
  for (let i=0;i<m.vocab.length;i++) {
    assert.ok(html.includes((100*a.probs[i]).toFixed(3)+'%'))
    assert.ok(html.includes((100*(a.probs[i]-b.probs[i])).toFixed(3)+'</td>'))
  }
  assert.equal(JSON.stringify(b),before)
})

test('correctness and winner changes are distinct for all 11,047 matched cells',async()=>{
  const data=validateStudy(JSON.parse(await readFile('docs/runs/selection.json')))
  assert.deepEqual(studyVocab,movieFor('copy').vocab)
  const lists=ownFlips(data)
  const groups=['corrected','lost','miss','right','wrong']
  const counts=[Array(5).fill(0),Array(5).fill(0)]
  for(const r of data.rows)for(const i of r.eligible)for(const j of r.eligible) {
    const entry=dateCase(data,{seed:r.seed,prompt:i,date:j})
    const outcome=studyOutcome(entry.prompt,entry.from,entry.to)
    assert.equal(entry.outcome,outcome)
    counts[Number(i!==j)][groups.indexOf(outcome)]++
  }
  assert.deepEqual(counts,[[111,90,280,21,87],[173,149,469,2276,7391]])
  for(const [kind,examples] of Object.entries(lists)){
    assert.equal(examples.length,counts[0][groups.indexOf(kind)])
    for(const place of examples)assert.equal(dateCase(data,place).outcome,kind)
  }
  const corrupted=structuredClone(data)
  corrupted.rows[0].ownCount++
  assert.throws(()=>validateStudy(corrupted),/incomplete/)
})

test('only bounded public coordinates open replays and checked seed cases',async()=>{
  const data=JSON.parse(await readFile('docs/runs/selection.json'))
  assert.equal(validateStudy(data),data)
  const corrupted=structuredClone(data)
  corrupted.rows[0].observations.pop()
  assert.throws(()=>validateStudy(corrupted),/incomplete/)
  assert.deepEqual(dateRoute('#selection/74001/1/2'),{seed:74001,prompt:0,date:1})
  for(const hash of ['#selection/74001/0/2','#selection/74033/1/2','#selection/74001/1/25','#selection/74001/1/2/private'])
    assert.equal(dateRoute(hash),null)
  for(const hash of ['#copy/137/B/decision/128','#copy/137/B/decision/138','#copy/200/B/decision/184','#copy/137/A/decision/bad'])
    assert.equal(decisionAddress(hash,recipe),null)
  assert.equal(decisionAddress('#decision',recipe).change,136)
  assert.equal(dateCase(data,{seed:74001,prompt:9,date:0}),null)
  for(const row of data.rows){
    for(const i of row.eligible) {
      const c=dateCase(data,{seed:row.seed,prompt:i,date:i})
      assert.equal(c.step,row.events[i])
      const probs=[]
      const alt=[]
      probs[c.from]=c.originalP
      alt[c.from]=c.changedP
      const scan={...c,side:'B',result:{top:c.from,hash:c.control,probs}}
      const item={step:c.step,end:{top:c.to,hash:c.alternative,probs:alt}}
      assert.equal(checkStudyCase(scan,item,c),true)
      assert.equal(checkStudyCase(scan,item,{...c,seed:1}),false)
      assert.equal(checkStudyCase(scan,item,{...c,changedP:c.changedP+.00001}),false)
      assert.deepEqual(dateCase(data,dateRoute(c.address)),c)
    }
  }
})
