// Compute a small panel of actual interventions directly from public checkpoint
// arrays. The Python oracle reads those arrays independently from the archive.
import { readFile } from 'node:fs/promises'
import { recover } from '../docs/engine/archive.js'
import { routingTest } from '../docs/engine/routing.js'
import { stories } from '../docs/runs/frames.js'

const { exp }=await recover(await readFile('docs/runs/copy.json','utf8'),null,{pinned:stories.copy.digest})
const cases=[]
for (const side of ['A','B']) for (const step of [128,320,640]) {
  const state=exp.pair[side].saved.find(item=>item.state.step===step).state
  for (const upstream of [0,1]) {
    const test=routingTest(exp.engine,state,'BEACHBE',2,upstream,exp.engine.vocab.indexOf('A'))
    cases.push({step,side,upstream,clean:test.clean,muted:test.muted,
      heads:test.choices.map(c=>Object.fromEntries(['neither','row','value','both']
        .map(name=>[name,{top:c[name].top,p:c[name].p,confidence:c[name].confidence}])))})
  }
}
console.log(JSON.stringify(cases))
