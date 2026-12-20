import { Laboratory } from './branches.js'
import { save, recover } from './archive.js'
import { lastState } from './experiment.js'
import { Engine, optimize } from './model.js'
import { webgpu } from './gpu.js'
import { ignoredLabel, sampleBatch, requireThat } from './data.js'
import { example } from '../lab/example.js'

// A GPU archive holds all intermediate checkpoints. Use the real paired
// path, verify each step on CPU, then check both model and optimizer buffers.
export async function deviceRoundTrip(open = webgpu) {
  const input=example()
  const spec={...input.spec,width:32,heads:4,layers:4,batch:2,context:12,
    tuning:{ramp:2,clip:.7,decay:.01,cosine:true,end:4}}
  const run=new Laboratory({...input,spec,warmup:1,rateA:.005,rateB:.005,updates:3,
    treatment:{kind:'omit',index:1,position:4}})
  const started=performance.now()
  try{
    requireThat(await run.runtime.use('webgpu',open)==='webgpu','The GPU could not start the archive check.')
    while(!run.done) {
      const rows=await run.advance()
      requireThat(rows.every(r=>r.backend==='webgpu'),'Device lost during the GPU archive check.')
    }
    const trained=performance.now()
    const raw=await save(run)
    const {exp}=await recover(raw)
    for(const side of ['A','B']){
      const a=lastState(run.pair[side]),b=lastState(exp.pair[side])
      requireThat(a.step===b.step && a.rng===b.rng &&
        ['w','m','v'].every(field=>a[field].every((x,i)=>Object.is(x,b[field][i]))),
        'Restored device tensors differ.')
    }
    requireThat(raw===await save(exp),'Re-export changed the GPU history.')
    return {layers:spec.layers,params:run.engine.plan.weights.count,
      bytes:new TextEncoder().encode(raw).length,updates:7,
      trainMs:trained-started,restoreAndExportMs:performance.now()-trained,matched:true}
  } finally {run.runtime.close()}
}

// Diagnostic runs always use the public example, never the user's text.
// Compare updates from the same input state at every step. Tiny differences
// can accumulate if two independent trajectories are compared directly.
export async function checkDevice() {
  const config = example()
  const samples = []
  for (const spec of [config.spec, { ...config.spec, layers: 2, batch: 3, context: 9, width: 12, heads: 3 }]) {
    const engine = new Engine(spec, config.texts)
    const gpu = await webgpu(engine)
    try {
      let state = engine.start(), gradientError = 0, lossError = 0, weightError = 0, probabilityError = 0
      for (let i = 0; i < 4; i++) {
        const batch = sampleBatch(spec, engine.data.training, state.rng)
        const { x, y } = batch
        if (i === 3) y[1] = ignoredLabel
        const cpu = engine.cpu(state.w, x, y, true)
        const other = await gpu.gradient(state.w, x, y)
        lossError = Math.max(lossError, Math.abs(cpu.loss - other.loss))
        for (let k = 0; k < state.w.length; k++) {
          gradientError = Math.max(gradientError, Math.abs(cpu.gradient[k] - other.gradient[k]))
        }
        const step = result => optimize(state, result, batch, 0.01, engine.plan.weights.tensors)
        const a = step(cpu)
        const b = step(other)
        for (let k = 0; k < state.w.length; k++) {
          weightError = Math.max(weightError, Math.abs(a.state.w[k] - b.state.w[k]))
        }
        const p = engine.probe(a.state, config.prompt).probs
        const q = engine.probe(b.state, config.prompt).probs
        for (let k = 0; k < p.length; k++) probabilityError = Math.max(probabilityError, Math.abs(p[k] - q[k]))
        state = a.state
      }
      const passed = lossError < 1e-4 && gradientError < 2e-4 && weightError < 2e-3 && probabilityError < 2e-4
      samples.push({ spec, steps: 4, maskedSteps: 1, lossError, gradientError, weightError, probabilityError, passed })
    } finally { gpu.close() }
  }
  requireThat(samples.length === 2, 'Device check incomplete.')
  let archive
  try {archive=await deviceRoundTrip()} catch(err) {archive={matched:false,error:err.message}}
  return { passed: samples.every(r => r.passed) && archive.matched, samples, archive }
}
