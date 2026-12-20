import { bookmark } from './bookmark.js'
import { Laboratory, newFormat, restoreRule, peakFor } from './branches.js'
import { checkOrder, fingerprint, lastState, observe, sides, stride, validPrompt } from './experiment.js'
import { engineVersion } from './model.js'
import { effectiveRate, integer, limits, rate, requireThat } from './data.js'

import { sameRow, verifyTrack } from './verification.js'

const format = 'first-weights/1'
const studioFormat = 'first-weights/3'
const replayFormat = 'first-weights/4'
const once = body => body.config.treatment?.kind === 'once' || body.pairs.some(p => p.treatment?.kind === 'once')
const studio = ({ config: { spec, treatment }, pairs }) =>
  spec.tuning !== undefined || spec.width > 32 || spec.layers > 2 || spec.context > 32 ||
  treatment?.kind === 'omit' || pairs.some(p => p.treatment?.kind === 'omit')
const hostLittleEndian = new Uint8Array(Uint16Array.of(1).buffer)[0] === 1

export async function sha256(text) {
  requireThat(globalThis.crypto?.subtle, 'Open via localhost or HTTPS to verify experiment files.')
  const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text))
  return Array.from(new Uint8Array(hash), n => n.toString(16).padStart(2, '0')).join('')
}

function encodeArray(values) {
  const bytes = new Uint8Array(values.buffer, values.byteOffset, values.byteLength)
  let binary = ''
  for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192))
  return btoa(binary)
}

function decodeArray(text, count, variance = false) {
  requireThat(typeof text === 'string' && text.length === Math.ceil(count * 4 / 3) * 4, 'Invalid tensor length.')
  const bytes = atob(text)
  requireThat(bytes.length === count * 4, 'Truncated tensor.')
  const values = new Float32Array(Uint8Array.from(bytes, c => c.charCodeAt(0)).buffer)
  requireThat(values.every(v => Number.isFinite(v) && (!variance || v >= 0)), 'Invalid checkpoint value.')
  return values
}

function packTrack({ saved, rows }) {
  return { rows, saved: saved.map(({ at, state: s }) => ({
    at, step: s.step, rng: s.rng, w: encodeArray(s.w), m: encodeArray(s.m), v: encodeArray(s.v)
  })) }
}

export async function save(exp, guess = null, view = null) {
  requireThat(hostLittleEndian, 'This archive needs a little-endian device.')
  const body = {
    version: engineVersion, config: exp.config, vocab: exp.engine.vocab, active: exp.active, guess,
    stem: packTrack(exp.stem),
    pairs: exp.pairs.map(p => ({ ...p, A: packTrack(p.A), B: packTrack(p.B) }))
  }
  if (view) body.view = bookmark(exp, view)
  const digest = await sha256(JSON.stringify(body))
  const extended = body.view || exp.config.tests || exp.config.treatment || exp.pairs.some(p => p.treatment)
  const text = JSON.stringify({ format: once(body) ? replayFormat : studio(body) ? studioFormat : extended ? newFormat : format, digest, body })
  requireThat(new TextEncoder().encode(text).length <= limits.archive, 'Archive size limit exceeded.')
  return text
}

function readTrack(track, engine, base, limit, prompt) {
  const { rows, saved } = track
  requireThat(Array.isArray(rows) && Array.isArray(saved) && rows.length > 0 &&
    rows.length <= limit + 1 && saved.length <= rows.length, 'Invalid history length.')
  let rng = base.rng
  let cursor = 0
  const count = engine.plan.weights.count
  const checkpoints = []
  for (const [i, row] of rows.entries()) {
    integer(row.top, 0, engine.vocab.length - 1, 'Token ID')
    requireThat(row.step === base.step + i && /^[0-9a-f]{8}$/.test(row.hash) &&
      Number.isFinite(row.valid) && row.valid >= 0 && Number.isFinite(row.confidence) &&
      row.confidence >= 0 && row.confidence <= 1, 'Invalid history row.')
    integer(row.total, 1, engine.spec.context * 8, 'Scored tokens')
    integer(row.correct, 0, row.total, 'Correct predictions')
    if (i) {
      requireThat(['cpu', 'webgpu'].includes(row.backend), 'Unknown training backend.')
      const u = row.update
      requireThat(Array.isArray(u.byTensor) && u.byTensor.length === engine.plan.weights.tensors.length &&
        [u.loss, u.norm, u.clip, u.change, ...u.byTensor].every(v => Number.isFinite(v) && v >= 0) &&
        [u.largest.before, u.largest.after, u.largest.gradient].every(Number.isFinite), 'Invalid update.')
      integer(u.largest.index, 0, count - 1, 'Weight index')
      rng = checkOrder(engine, row, rng)
    } else {
      requireThat(row.update === null && row.backend === null && fingerprint(base) === row.hash, 'Wrong fork state.')
    }
    if (i === rows.length - 1 || i % stride === 0 || row.backend === 'webgpu') {
      const s = saved[cursor++]
      requireThat(s?.at === i && s.step === row.step && s.rng === rng, 'Missing or misordered checkpoint.')
      const state = { step: s.step, rng, w: decodeArray(s.w, count), m: decodeArray(s.m, count),
        v: decodeArray(s.v, count, true) }
      requireThat(fingerprint(state) === row.hash, 'Checkpoint fingerprint mismatch.')
      // Re-evaluate boundary scores on the local engine before offering Resume.
      if (!i || i === rows.length - 1) {
        const fresh = observe(engine, state, prompt)
        requireThat(fresh.top === row.top && Math.abs(fresh.valid - row.valid) < 1e-4 &&
          Math.abs(fresh.confidence - row.confidence) < 1e-4 && fresh.total === row.total,
        'Checkpoint predictions do not match this engine.')
      }
      checkpoints.push({ at: i, state })
    }
  }
  requireThat(cursor === saved.length, 'Unexpected checkpoint.')
  return { rows, saved: checkpoints }
}

export async function recover(text, warn, { pinned, progress, onState } = {}) {
  requireThat(hostLittleEndian, 'This archive needs a little-endian device.')
  requireThat(typeof text === 'string' && text.length <= limits.archive &&
    new TextEncoder().encode(text).length <= limits.archive, 'Use an experiment file up to 32 MiB.')
  const { format: type, body, digest } = JSON.parse(text)
  requireThat([format, newFormat, studioFormat, replayFormat].includes(type) && body?.version === engineVersion, 'Unsupported experiment version.')
  requireThat(await sha256(JSON.stringify(body)) === digest, 'Experiment checksum mismatch.')
  if (pinned) requireThat(digest === pinned, 'The recording differs from the released version.')
  requireThat(Array.isArray(body.pairs) && body.pairs.length <= limits.pairs, 'Too many branches.')
  requireThat((type===replayFormat)===once(body) && (type===replayFormat || (type===studioFormat)===studio(body)),'Experiment version and optimizer settings or interventions disagree.')
  requireThat(type !== format || (!body.view && !body.config.tests && !body.config.treatment && !body.pairs.some(p => p.treatment)),
    'A legacy file cannot specify additional training evidence.')
  const exp = new Laboratory(body.config, warn)
  const { engine, config } = exp
  requireThat(JSON.stringify(body.vocab) === JSON.stringify(engine.vocab), 'Vocabulary mismatch.')
  requireThat([null, 'A', 'B', 'tie'].includes(body.guess), 'Invalid prediction.')
  exp.stem = readTrack(body.stem, engine, engine.start(), config.warmup, config.prompt)
  requireThat((exp.stem.rows.length === config.warmup + 1) === !!body.pairs.length, 'Bad shared prefix.')
  // The distributed recording has an independently pinned digest and is
  // regenerated in CI. Imported files undergo semantic verification of every row.
  if (!pinned) await verifyTrack(engine, exp.stem, engine.start(), config.initialRate, config.prompt, progress, (t, i, state) => onState?.(exp, t, i, state))
  exp.pairs = []
  for (const [index, p] of body.pairs.entries()) {
    let base = lastState(exp.stem), parent = null
    if (index === 0) {
      requireThat(p.parent === null && p.rateA === config.rateA && p.rateB === config.rateB &&
        p.limit === config.updates && p.prompt === config.prompt, 'Wrong first comparison.')
    } else {
      const { pair, side, at } = p.parent
      integer(pair, 0, index - 1, 'Parent comparison')
      base = await exp.seek(side, at, pair)
      parent = { pair, side, at }
    }
    const prompt = validPrompt(p.prompt), limit = integer(p.limit, 1, limits.steps, 'Paired steps')
    const pair = { parent, prompt, rateA: rate(p.rateA), rateB: rate(p.rateB), limit }
    for (const side of sides) pair[side] = readTrack(p[side], engine, base, limit, prompt)
    restoreRule(exp, pair, p.treatment, index)
    requireThat(pair.A.rows.length === pair.B.rows.length &&
      pair.A.rows.every((row, j) => row.backend === pair.B.rows[j].backend), 'Unmatched branches.')
    // The score observer needs this pair's own sampling interval and endpoint.
    exp.active = exp.pairs.push(pair) - 1
    if (!pinned) for (const side of sides) {
      await verifyTrack(engine, pair[side], base, pair['rate' + side], prompt, progress, (t, i, state) => onState?.(exp, t, i, state))
    }
  }
  exp.active = integer(body.active, 0, Math.max(0, exp.pairs.length - 1), 'Active comparison')
  return { exp, digest, guess: body.guess, view: bookmark(exp, body.view) }
}

// Full reproducibility check. Stored weights are never used as initial weights here.
// GPU runs can be recovered exactly from stored frames even if CPU retraining differs.
export async function replay(original, progress = () => {}) {
  const run = new Laboratory(original.config)
  let checked = 0, mismatch = null
  const check = (row, expected, pair, side) => {
    checked++
    if (!sameRow(row, expected)) {
      mismatch ??= { pair, side, step: expected.step, expected: expected.hash, actual: row.hash }
    }
  }
  check(run.stem.rows[0], original.stem.rows[0], null, 'shared')
  while (run.stem.rows.length < original.stem.rows.length) {
    const [row] = await run.advance()
    check(row, original.stem.rows[row.step], null, 'shared')
    await progress(checked)
  }
  for (const [index, p] of original.pairs.entries()) {
    if (index) {
      run.active = p.parent.pair
      await run.fork(p.parent.side, p.parent.at, { ...p, updates: p.limit })
    }
    for (const side of sides) check(run.pair[side].rows[0], p[side].rows[0], index, side)
    for (let i = 1; i < p.A.rows.length; i++) {
      await run.advance()
      for (const side of sides) check(run.pair[side].rows[i], p[side].rows[i], index, side)
      await progress(checked)
    }
  }
  return { checked, mismatch }
}

export function metricsCSV(exp) {
  const rows = [['comparison', 'parent', 'side', 'step', 'rate', 'backend', 'train_nats',
    'validation_nats', 'correct', 'total', 'top_id', 'confidence', 'gradient_norm',
    'clip_scale', 'update_norm', 'offsets', 'state_hash']]
  const masked = exp.pairs.some(p => p.treatment?.kind === 'omit')
  const changed = exp.pairs.some(p => p.treatment?.kind === 'once')
  if (changed) rows[0].push('changed_update')
  if (masked) rows[0].push('omitted_example_1based','omitted_target_1based')
  function write(track, id, parent, side, rate, rule) {
    for (const [i,r] of track.rows.entries()) {
      const u = r.update
      rows.push([id, parent, side, r.step, u ? effectiveRate(peakFor(track,i,rate),r.step,exp.engine.spec.tuning) : rate, r.backend, u?.loss, r.valid, r.correct, r.total, r.top,
        r.confidence, u?.norm, u?.clip, u?.change, u?.offsets.join(' '), r.hash])
      if (changed) rows.at(-1).push(rule?.kind === 'once' && side === 'B' && i === 1 ?
        (rule.rate === undefined ? 'batch' : 'rate') : '')
      if (masked) {
        const omit = rule?.kind === 'omit' && side === 'B' && r === track.rows[1]
        rows.at(-1).push(omit ? rule.index+1 : '', omit ? rule.position+1 : '')
      }
    }
  }
  write(exp.stem, '', '', 'shared', exp.config.initialRate)
  exp.pairs.forEach((p, i) => {
    for (const side of sides) {
      const parent = p.parent ? [p.parent.pair + 1, p.parent.side, p.parent.at].join('/') : 'shared'
      write(p[side], i + 1, parent, side, p['rate' + side], p.treatment)
    }
  })
  return rows.map(row => row.join(',')).join('\r\n') + '\r\n'
}
