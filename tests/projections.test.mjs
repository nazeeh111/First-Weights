import test from 'node:test'
import assert from 'node:assert/strict'
import { verifyNumbers } from '../research/verify-numbers.mjs'

test('summary comparisons report rounding differences and reject changed values and metadata',()=>{
  const base={effect:0.004,seed:71002,pass:true,status:'measured',interval:[.001,.006]}
  const check=x=>verifyNumbers(base,x,'study')
  assert.equal(check(base).differences,0)
  assert.equal(check({...base,effect:base.effect+Number.EPSILON}).differences,1)
  for(const patch of [{effect:NaN},{effect:Infinity},{seed:71002.0000001},{effect:base.effect+1e-12},
      {pass:1},{status:'other'},{interval:[.001]},{metric:1}]){
    assert.throws(()=>check({...base,...patch}))
  }
})
