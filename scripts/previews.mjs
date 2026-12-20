// Recreate the three small plots on the opening screen from public runs.
// Keep them tiny so opening the lab does not download three more experiments.
import assert from 'node:assert/strict'
import {readFile,writeFile} from 'node:fs/promises'
import {recover} from '../docs/engine/archive.js'
import {routingTest} from '../docs/engine/routing.js'
import {prepareTeaching} from '../docs/engine/teaching.js'
import {stories} from '../docs/runs/frames.js'

const frozen=key=>readFile('docs/runs/'+key+'.json','utf8')
const open=async key=>(await recover(await frozen(key),null,{pinned:stories[key].digest})).exp
const exp=await open('copy')
const z=routingTest(exp.engine,exp.pair.B.saved.at(-1).state,'BEACHBE',2,1,1).choices[0]
const sky=await open('sky')
const omission=await prepareTeaching(sky,'B',76-sky.config.warmup,sky.config.prompt)
const mask=Array.from({length:omission.summary.count},(_,i)=>omission.measure(i).top!==omission.summary.actual.top)
const badges=JSON.parse(await frozen('badges'))
const round=p=>Number(p.toFixed(6))
const image={
  original:z.originalRow.map(round),muted:z.mutedRow.map(round),
  sites:mask.map((flag,i)=>flag?i:null).filter(i=>i!==null),
  questions:omission.summary.count,context:sky.engine.spec.context,
  sun:badges.rows.map(row=>[row.step,round(row.B.probes[1].targetP)])
}
assert.deepEqual(image.sites,[5,12,63])
const js='// Generated from real experiments by scripts/previews.mjs --record\nexport const previews = '+JSON.stringify(image)+'\n'
const out='docs/runs/previews.js'
if(process.argv.includes('--record'))await writeFile(out,js)
else assert.equal(await readFile(out,'utf8'),js)
console.log(image)
