import test from 'node:test'
import assert from 'node:assert/strict'
import { deviceRoundTrip } from '../docs/engine/diagnostics.js'
import { ignoredLabel } from '../docs/engine/data.js'

// Test device-archive logic deterministically on CI, where no GPU is
// guaranteed. This stand-in supplies exact CPU gradients. Hardware checks
// are a separate operation in Run details.
test('four-layer device check preserves masked inputs and reopens both complete optimizer states', async()=>{
  let closed=0
  const ignored=[]
  const result=await deviceRoundTrip(async engine=>({
    async gradient(w,x,y){
      ignored.push(y.indexOf(ignoredLabel))
      return engine.cpu(w,x,y,true)
    },
    close(){closed++}
  }))
  assert.ok(result.matched && result.layers===4 && result.updates===7)
  assert.deepEqual(ignored,[-1,-1,16,-1,-1,-1,-1])
  assert.equal(closed,1)
})
test('device diagnostics never certify a CPU fallback', async()=>{
  await assert.rejects(deviceRoundTrip(async()=>{throw Error('No device')}),/could not start/)
})
