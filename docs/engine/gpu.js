import { kernels } from './graph.js'
import { ignoredLabel, requireThat, sampleBatch } from './data.js'

// Each invocation owns its destination. An attention invocation owns one
// complete (batch,head) slice, including all contributions into K and V.
// This deliberately trades parallelism for avoiding atomic float reductions.
const shader = `
struct Op {
  kind: u32, work: u32, a: u32, b: u32, c: u32, d: u32,
  e: u32, f: u32, g: u32, h: u32, layer: u32, pad: u32
}
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> dx: array<f32>;
@group(0) @binding(2) var<uniform> o: Op;

@compute @workgroup_size(64)
fn compute(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= o.work) { return; }
  let a = o.a; let b = o.b; let c = o.c;
  let d = o.d; let e = o.e; let f = o.f;
  var total = 0.0;
  switch (o.kind) {
    case ${kernels.indexOf('embed')}u: {
      x[d + i] = x[b + u32(x[a + i / e]) * e + i % e] + x[c + i % (f * e)];
    }
    case ${kernels.indexOf('embedBack')}u: {
      for (var r = 0u; r < o.g; r++) {
        let token = b + u32(x[a + r]) * e + i;
        let pos = c + (r % f) * e + i;
        dx[token] += dx[d + r * e + i];
        dx[pos] += dx[d + r * e + i];
      }
    }
    case ${kernels.indexOf('matmul')}u: {
      for (var j = 0u; j < d; j++) { total += x[a + (i/e)*d + j] * x[b + j*e + i%e]; }
      x[c + i] = total;
    }
    case ${kernels.indexOf('leftBack')}u: {
      for (var j = 0u; j < e; j++) { total += dx[c + (i/d)*e + j] * x[b + (i%d)*e + j]; }
      dx[a + i] += total;
    }
    case ${kernels.indexOf('rightBack')}u: {
      for (var j = 0u; j < f; j++) { total += dx[c + j*e + i%e] * x[a + j*d + i/e]; }
      dx[b + i] += total;
    }
    case ${kernels.indexOf('rms')}u, ${kernels.indexOf('rmsBack')}u: {
      let u = a + i*c; let v = b + i*c;
      for (var j = 0u; j < c; j++) { total += x[u+j] * x[u+j]; }
      let scale = inverseSqrt(0.00001 + total / f32(c));
      if (o.kind == ${kernels.indexOf('rms')}u) {
        for (var j = 0u; j < c; j++) { x[v+j] = x[u+j] * scale; }
      } else {
        var product = 0.0;
        for (var j = 0u; j < c; j++) { product += dx[v+j] * x[v+j]; }
        for (var j = 0u; j < c; j++) { dx[u+j] += scale * (dx[v+j] - x[v+j] * product / f32(c)); }
      }
    }
    case ${kernels.indexOf('add')}u: { x[c+i] = x[a+i] + x[b+i]; }
    case ${kernels.indexOf('addBack')}u: { dx[a+i] += dx[c+i]; dx[b+i] += dx[c+i]; }
    case ${kernels.indexOf('tanh')}u: { x[b+i] = tanh(x[a+i]); }
    case ${kernels.indexOf('tanhBack')}u: { dx[a+i] += dx[b+i] * (1.0 - x[b+i]*x[b+i]); }
    case ${kernels.indexOf('attend')}u, ${kernels.indexOf('attendBack')}u: {
      let heads = o.g; let time = o.h; let h = f / heads;
      let scale = inverseSqrt(f32(h));
      let base = (i/heads)*time*f + (i%heads)*h;
      for (var t = 0u; t < time; t++) {
        let row = base + t*f;
        let start = e + (i*time + t)*time;
        if (o.kind == ${kernels.indexOf('attend')}u) {
          var high = -3.4e38;
          for (var s = 0u; s <= t; s++) {
            var score = 0.0;
            for (var j = 0u; j < h; j++) { score += x[a+row+j] * x[b+base+s*f+j]; }
            x[start+s] = score * scale;
            high = max(high, x[start+s]);
          }
          var denom = 0.0;
          for (var s = 0u; s <= t; s++) {
            x[start+s] = exp(x[start+s] - high);
            denom += x[start+s];
          }
          for (var s = 0u; s <= t; s++) { x[start+s] /= denom; }
          for (var j = 0u; j < h; j++) {
            var value = 0.0;
            for (var s = 0u; s <= t; s++) { value += x[start+s] * x[c+base+s*f+j]; }
            x[d+row+j] = value;
          }
        } else {
          var avg = 0.0;
          for (var s = 0u; s <= t; s++) {
            var dp = 0.0;
            for (var j = 0u; j < h; j++) {
              let dv = dx[d+row+j];
              dp += dv * x[c+base+s*f+j];
              dx[c+base+s*f+j] += x[start+s] * dv;
            }
            dx[start+s] = dp;
            avg += dp * x[start+s];
          }
          for (var s = 0u; s <= t; s++) {
            let ds = (dx[start+s] - avg) * x[start+s] * scale;
            for (var j = 0u; j < h; j++) {
              dx[a+row+j] += ds * x[b+base+s*f+j];
              dx[b+base+s*f+j] += ds * x[a+row+j];
            }
          }
        }
      }
    }
    case ${kernels.indexOf('loss')}u: {
      let base = a + i*d;
      let label = u32(x[b+i]);
      if (label == ${ignoredLabel}u) {
        // dx was cleared for this dispatch sequence. Keep this whole row zero.
        x[c+i] = 0.0;
        return;
      }
      var high = -3.4e38;
      for (var j = 0u; j < d; j++) { high = max(high, x[base+j]); }
      for (var j = 0u; j < d; j++) {
        dx[base+j] = exp(x[base+j] - high);
        total += dx[base+j];
      }
      for (var j = 0u; j < d; j++) {
        dx[base+j] = (dx[base+j] / total - select(0.0, 1.0, j == label)) / f32(e);
      }
      x[c+i] = log(total) + (high - x[base+label]);
    }
    default: {}
  }
}`

export async function within(promise, ms, label) {
  let timer
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(label + ' timed out.')), ms)
  })
  try { return await Promise.race([promise, timeout]) } finally { clearTimeout(timer) }
}

export async function webgpu(engine, gpu = globalThis.navigator?.gpu) {
  requireThat(gpu, 'WebGPU is unavailable here.')
  const adapter = await within(gpu.requestAdapter(), 6000, 'GPU adapter')
  requireThat(adapter, 'No GPU adapter.')
  const device = await within(adapter.requestDevice(), 6000, 'GPU device')
  const plan = engine.plan
  let failure
  device.lost.then(() => { failure = new Error('GPU device lost.') })
  device.addEventListener('uncapturederror', event => { failure = event.error })
  try {
    const { STORAGE, COPY_SRC, COPY_DST, MAP_READ, UNIFORM } = GPUBufferUsage
    const module = device.createShaderModule({ code: shader })
    const pipeline = await within(device.createComputePipelineAsync({
      layout: 'auto', compute: { module, entryPoint: 'compute' }
    }), 15000, 'GPU compilation')
    const buffer = (size, usage) => device.createBuffer({ size, usage })
    const x = buffer(plan.size * 4, STORAGE | COPY_SRC | COPY_DST)
    const dx = buffer(plan.size * 4, STORAGE | COPY_SRC | COPY_DST)
    const count = plan.weights.count
    const staging = buffer((count + plan.n) * 4, MAP_READ | COPY_DST)
    const stride = Math.max(256, device.limits.minUniformBufferOffsetAlignment)
    const ops = buffer(plan.train.length * stride, UNIFORM | COPY_DST)
    const commands = plan.train.map((op, i) => {
      const offset = stride * i
      device.queue.writeBuffer(ops, offset, Uint32Array.of(kernels.indexOf(op.name), op.work, ...op.args))
      const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: x } }, { binding: 1, resource: { buffer: dx } },
        { binding: 2, resource: { buffer: ops, offset, size: 48 } }
      ] })
      return { group, blocks: Math.ceil(op.work / 64) }
    })
    async function gradient(w, input, labels) {
      if (failure) throw failure
      device.queue.writeBuffer(x, 0, w)
      device.queue.writeBuffer(x, plan.x * 4, Float32Array.from(input))
      device.queue.writeBuffer(x, plan.y * 4, Float32Array.from(labels))
      const encoder = device.createCommandEncoder()
      encoder.clearBuffer(dx)
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipeline)
      for (const { group, blocks } of commands) {
        pass.setBindGroup(0, group)
        pass.dispatchWorkgroups(blocks)
      }
      pass.end()
      encoder.copyBufferToBuffer(dx, 0, staging, 0, count * 4)
      encoder.copyBufferToBuffer(x, plan.losses * 4, staging, count * 4, plan.n * 4)
      device.queue.submit([encoder.finish()])
      await within(staging.mapAsync(GPUMapMode.READ), 8000, 'GPU readback')
      const data = new Float32Array(staging.getMappedRange()).slice()
      staging.unmap()
      if (failure) throw failure
      return { gradient: data.subarray(0, count), loss: data.subarray(count).reduce((s, v) => s + v, 0) / plan.n }
    }
    // Real data, real shape, independent CPU reference, before committing any step.
    const initial = engine.start()
    const { x: ids, y } = sampleBatch(engine.spec, engine.data.training, initial.rng)
    const ref = engine.cpu(initial.w, ids, y, true)
    const actual = await gradient(initial.w, ids, y)
    let maxError = 0
    for (let i = 0; i < count; i++) maxError = Math.max(maxError, Math.abs(actual.gradient[i] - ref.gradient[i]))
    const lossError = Math.abs(actual.loss - ref.loss)
    requireThat(maxError < 0.0002 && lossError < 0.0001, 'GPU failed the gradient parity check.')
    return { gradient, maxError, lossError, close: () => device.destroy() }
  } catch (error) {
    device.destroy()
    throw error
  }
}
