import test from 'node:test'
import assert from 'node:assert/strict'
import {recipeConfig,continuations,editable,leakage} from '../docs/lab/recipe.js'
import {dateCase} from '../docs/lab/selection-view.js'
import {evidenceView} from '../docs/lab/recipe-view.js'
import {dataFor,readShape} from '../docs/lab/builder.js'
import {recipe} from '../docs/lab/lessons.js'
import {Laboratory} from '../docs/engine/branches.js'
import {save,recover} from '../docs/engine/archive.js'
import {readFile} from 'node:fs/promises'

test('the local text baseline counts overlapping matches, Unicode and incomplete suffixes',()=>{
  assert.deepEqual(continuations('aaaaa','aa',4),{needle:'aa',total:3,truncated:false,counts:[['a',3]]})
  assert.deepEqual(continuations('a🦀aßa🦀a','longa',1),
    {needle:'a',total:3,truncated:true,counts:[['🦀',2],['ß',1]]})
  assert.equal(continuations('abc','abc',3).total,0)
  assert.equal(leakage('abcde',[{prompt:'ab',answer:'c'},{prompt:'ab',answer:'d'}]),1)
  assert.throws(()=>continuations('abc','',3))
  const form=new Map([['prompt','<b>'],['tests','<b>a']])
  const html=evidenceView('<b>a<b><',form,{context:4},['','<','b','>','a'],false)
  assert.ok(html.includes('1 of 1') && html.includes('&lt;b&gt;') && !html.includes('<b>'))
})

test('explicit splits and tuning persist independently of context size and branch duration',()=>{
  const form=new Map(Object.entries({source:'separate',corpus:'abcd'.repeat(32),validation:'aß😀d'.repeat(4),
    width:'9',heads:'3',layers:'1',batch:'2',context:'3',seed:'42',duration:'43',
    schedule:'cosine',clip:'.5',decay:'.001',ramp:'3',warmup:'8',updates:'15'}))
  const t=dataFor(form)
  const spec=readShape(form)
  assert.deepEqual(spec.tuning,{decay:.001,clip:.5,ramp:3,cosine:true,end:43})
  form.set('context','9')
  assert.deepEqual(dataFor(form),t)
  assert.equal(t.validation,form.get('validation'))
  form.set('duration','')
  assert.equal(readShape(form).tuning.end,23)
})

test('the four CLI templates round-trip into validated private browser recipes',async()=>{
  for(const id of ['sky','copy','conflict','flags']){
    const c=recipe(id)
    const built=recipeConfig(JSON.stringify(c))
    assert.deepEqual(built,{...c,privateText:true})
    assert.ok(editable(built))
    const lab=new Laboratory({...built,warmup:0,updates:1})
    await lab.advance()
    const recovered=await recover(await save(lab))
    assert.deepEqual(recovered.exp.timeline(),lab.timeline())
  }
  const c=recipe('copy')
  assert.equal(editable({...c,prompt:'BE\n'}),false)
  assert.equal(editable({...c,texts:{...c.texts,train:'A\r\nB'}}),false)
  assert.throws(()=>recipeConfig('{"bad PRIVATE}'),/^Error: This file is not valid recipe JSON/)
  assert.throws(()=>recipeConfig({body:c}),/Files/)
  assert.throws(()=>recipeConfig({...c,rateB:25}),/learning rate/)
})

test('every selectable study cell projects the recorded paired intervention',async()=>{
  const read=async file=>JSON.parse(await readFile(file))
  const report=await read('docs/runs/selection.json')
  const raw=await read('results/selection.json')
  let cells=0
  for(const [k,row] of report.rows.entries()){
    for(const prompt of row.eligible)for(const date of row.eligible){
      const result=dateCase(report,{seed:row.seed,prompt,date})
      const s=raw.trials[k].steps[result.step-129]
      assert.equal(result.from,s.topB[prompt])
      assert.equal(result.to,s.topChanged[prompt])
      assert.equal(result.control,s.b)
      assert.equal(result.alternative,s.changed)
      assert.ok(Math.abs(result.originalP-s.p[prompt])<=5.01e-7)
      assert.ok(Math.abs(result.changedP-s.alternative[prompt])<=5.01e-7)
      cells++
    }
  }
  assert.equal(cells,11047)
})
