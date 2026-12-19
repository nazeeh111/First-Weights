// The same compact tape is executed by JavaScript and WGSL. All offsets are elements.
// Row-major [batch*time, channels]. Head channels occupy consecutive columns.
export const kernels = [
  'embed', 'embedBack', 'matmul', 'leftBack', 'rightBack', 'rms', 'rmsBack',
  'add', 'addBack', 'tanh', 'tanhBack', 'attend', 'attendBack', 'loss'
]

export function layout(spec, vocabSize) {
  const { width: d, layers, context } = spec
  const tensors = []
  let count = 0
  function matrix(name, rows, cols, scale = 1 / Math.sqrt(rows)) {
    const tensor = { name, rows, cols, start: count, size: rows * cols, scale }
    tensors.push(tensor)
    count += tensor.size
    return tensor.start
  }
  const token = matrix('token', vocabSize, d, 0.18)
  const position = matrix('position', context, d, 0.07)
  const blocks = Array.from({ length: layers }, (_, i) => {
    const weight = (name, rows, cols) => matrix('block' + (i + 1) + '.' + name, rows, cols)
    return {
      q: weight('query', d, d), k: weight('key', d, d), v: weight('value', d, d),
      out: weight('attention', d, d), up: weight('expand', d, 2 * d), down: weight('contract', 2 * d, d)
    }
  })
  const readout = matrix('readout', d, vocabSize, 0.5 / Math.sqrt(d))
  return { token, position, blocks, readout, count, tensors }
}

export function graph(spec, vocab, batch = spec.batch, time = spec.context) {
  const weights = layout(spec, vocab)
  const { width: d, heads } = spec
  const n = batch * time
  const forward = [], reverse = [], attention = [], residuals = []
  let size = weights.count
  function reserve(length) {
    const start = size
    size += length
    return start
  }
  const x = reserve(n), y = reserve(n), losses = reserve(n)
  const op = (name, work, ...args) => ({ name, work, args })
  function unary(kind, a, cols) {
    const z = reserve(n * cols)
    const work = kind === 'rms' ? n : n * cols
    forward.push(op(kind, work, a, z, cols))
    reverse.push(op(kind + 'Back', work, a, z, cols))
    return z
  }
  function linear(a, weight, rows, cols) {
    const z = reserve(n * cols)
    const args = [a, weight, z, rows, cols, n]
    forward.push(op('matmul', n * cols, ...args))
    reverse.push(op('leftBack', n * rows, ...args), op('rightBack', rows * cols, ...args))
    return z
  }
  function add(a, b) {
    const z = reserve(n * d)
    forward.push(op('add', n * d, a, b, z))
    reverse.push(op('addBack', n * d, a, b, z))
    return z
  }
  let h = reserve(n * d)
  const streams = [h]
  const embed = [x, weights.token, weights.position, h, d, time, n]
  forward.push(op('embed', n * d, ...embed))
  reverse.push(op('embedBack', d, ...embed))
  residuals.push({ name: 'Embedding', offset: h })
  for (const [layer, w] of weights.blocks.entries()) {
    const normalized = unary('rms', h, d)
    const [q, k, v] = [w.q, w.k, w.v].map(weight => linear(normalized, weight, d, d))
    const values = reserve(n * d), scores = reserve(n * heads * time)
    const params = [q, k, v, values, scores, d, heads, time, layer]
    forward.push(op('attend', batch * heads, ...params))
    reverse.push(op('attendBack', batch * heads, ...params))
    attention.push({ scores, values })
    const projected = linear(values, w.out, d, d)
    h = add(h, projected)
    residuals.push({ name: 'Attention ' + (layer + 1), offset: projected })
    const features = linear(unary('rms', h, d), w.up, d, 2 * d)
    const mlp = linear(unary('tanh', features, 2 * d), w.down, 2 * d, d)
    h = add(h, mlp)
    streams.push(h)
    residuals.push({ name: 'Feed-forward ' + (layer + 1), offset: mlp })
  }
  const last = unary('rms', h, d)
  const logits = linear(last, weights.readout, d, vocab)
  const loss = op('loss', n, logits, y, losses, vocab, n)
  return { weights, spec, vocab, batch, time, n, x, y, losses, logits, last, h, residuals, attention, streams,
    size, forward, loss, backward: reverse.reverse(), train: [...forward, loss, ...reverse] }
}
