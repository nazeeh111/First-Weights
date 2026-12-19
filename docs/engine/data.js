// Explicitly outside the tokenizer's 0..255 range. Only the loss kernel sees
// this sentinel. Inputs, true labels and the number of positions stay intact.
export const ignoredLabel = 65535

// Unicode scalar tokens. Index zero represents an unseen character. Fit on training only.
export const limits = Object.freeze({
  bytes: 256 * 1024, vocab: 256, steps: 512, archive: 32 * 1024 * 1024,
  context: 64, width: 64, layers: 4, batch: 8, heads: 4, pairs: 12
})

export function requireThat(ok, message) {
  if (!ok) throw new Error(message)
}

export function integer(value, min, max, name) {
  requireThat(Number.isSafeInteger(value) && value >= min && value <= max,
    name + ' must be a whole number from ' + min + ' to ' + max)
  return value
}

export function rate(value) {
  requireThat(Number.isFinite(value) && value >= 0.00001 && value <= 0.5,
    'Choose a learning rate between 0.00001 and 0.5.')
  return value
}

function trainingOptions(options) {
  requireThat(options && typeof options === 'object' && !Array.isArray(options), 'Invalid optimizer configuration.')
  const { decay, clip, ramp, cosine, end } = options
  requireThat(Number.isFinite(decay) && decay>=0 && decay<=1,'Weight decay must be between 0 and 1.')
  requireThat(Number.isFinite(clip) && clip>=0.01 && clip<=100,'Gradient limit must be between 0.01 and 100.')
  integer(ramp,0,128,'Rate warmup')
  integer(end,1,8192,'Schedule duration')
  requireThat(typeof cosine === 'boolean' && (!cosine || end > Math.max(1,ramp)),
    'Cosine decay needs at least one step after rate warmup.')
  return { decay, clip, ramp, cosine, end }
}

// Use absolute update numbers. Forking at step n continues with n+1 on
// the original schedule. A longer continuation stays at the final rate.
export function effectiveRate(base, step, tuning) {
  if (!tuning || step === 0) return base
  const { ramp, cosine, end } = tuning
  if (step <= ramp) return base * step / ramp
  if (!cosine) return base
  const peak = Math.max(1,ramp)
  const t = Math.min(1,(step-peak)/(end-peak))
  return base * (.1 + .45 * (1 + Math.cos(Math.PI*t)))
}

export function shape({ context, width, layers, heads, batch, seed, tuning }) {
  integer(context, 2, limits.context, 'Context')
  integer(width, 4, limits.width, 'Width')
  integer(heads, 1, limits.heads, 'Attention heads')
  requireThat(width % heads === 0, 'Width must be divisible by the number of heads.')
  integer(layers, 1, limits.layers, 'Layers')
  integer(batch, 1, limits.batch, 'Batch')
  integer(seed, 0, 0xffffffff, 'Seed')
  const spec = { context, width, layers, heads, batch, seed }
  if (tuning !== undefined) spec.tuning = trainingOptions(tuning)
  return spec
}

export function splitText(text, context) {
  requireThat(typeof text === 'string' && text.length <= limits.bytes &&
    new TextEncoder().encode(text).length <= limits.bytes, 'Use a UTF-8 text file up to 256 KiB.')
  const chars = Array.from(text)
  const n = Math.max(context + 1, Math.floor(chars.length * 0.15))
  requireThat(chars.length - n >= context + 1,
    'Provide at least ' + (2 * context + 2) + ' characters or reduce context.')
  return { train: chars.slice(0, -n).join(''), validation: chars.slice(-n).join('') }
}

export function corpus({ train, validation }, context) {
  requireThat(typeof train === 'string' && typeof validation === 'string' &&
    train.length + validation.length <= limits.bytes &&
    new TextEncoder().encode(train + validation).length <= limits.bytes, 'Training and validation data exceed 256 KiB.')
  requireThat(!/[\ud800-\udfff]/u.test(train + validation), 'Text contains an incomplete Unicode character.')
  const vocab = ['', ...Array.from(new Set(train)).sort()]
  requireThat(vocab.length >= 3, 'Use at least two different training characters.')
  requireThat(vocab.length <= limits.vocab, 'Use at most 255 distinct training characters.')
  const dict = new Map(vocab.map((c, i) => [c, i]))
  const encode = value => Uint16Array.from(Array.from(value, c => dict.get(c) ?? 0))
  const training = encode(train)
  const valid = encode(validation)
  requireThat(training.length > context && valid.length > context, 'Each split needs at least context + 1 characters.')
  return { vocab, encode, training, valid }
}

// Counter-like integer mixer with explicit 32-bit state. No ambient Math.random.
export function stream(seed) {
  let state = seed >>> 0
  return {
    next() {
      state = (state + 0x6d2b79f5) >>> 0
      let z = Math.imul(state ^ (state >>> 15), 1 | state)
      z ^= z + Math.imul(z ^ (z >>> 7), 61 | z)
      return ((z ^ (z >>> 14)) >>> 0) / 4294967296
    },
    get state() { return state }
  }
}

export function sampleBatch({ batch, context }, ids, rng) {
  const random = stream(rng)
  const offsets = Array.from({ length: batch }, () => Math.floor(random.next() * (ids.length - context)))
  return { ...windows(ids, context, offsets), offsets, rng: random.state }
}

export function windows(ids, t, offsets) {
  const x = new Uint16Array(offsets.length * t)
  const y = new Uint16Array(x.length)
  offsets.forEach((start, b) => {
    x.set(ids.subarray(start, start + t), b * t)
    y.set(ids.subarray(start + 1, start + t + 1), b * t)
  })
  return { x, y }
}

// Fixed held-out windows never consume sampler state. No overlap of scored targets.
export function holdout(ids, context, cap = 8) {
  const count = Math.floor((ids.length - 1) / context)
  const n = Math.min(count, cap)
  const offsets = Array.from({ length: n }, (_, i) => Math.floor(i * count / n) * context)
  return { ...windows(ids, context, offsets), offsets }
}
