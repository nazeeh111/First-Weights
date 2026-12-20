import { fingerprint, sides, lastState, validPrompt } from '../engine/experiment.js'
import { batchFor } from '../engine/branches.js'
import { weightTrace, attentionTrace, combinations, intervene } from '../engine/microscope.js'
import { meter } from '../engine/meters.js'
import { exchangeRate } from '../engine/intervene.js'
import { capture, snapshot, mutedProbe, patchedFlow } from './telemetry.js'
import { positionTests } from './head-effects.js'
import { donorTest } from './donor.js'
import { expectedFor } from './lessons.js'

const treatmentOf = (exp, track) => exp.pairs.find(p => p.A === track || p.B === track)?.treatment

// Light views go out during training, expensive traces only on demand.
// Values are copied out of the engine's reusable workspaces before the next pass.
export function previousStates(exp) {
  const tracks = exp.pair ? [exp.pair.A,exp.pair.B] : [exp.stem]
  return new Map(tracks.map(track=>[track,lastState(track)]))
}

function ignoredLast(exp,track,i) {
  const rule = treatmentOf(exp,track)
  return i === 1 && rule?.kind === 'omit' && rule.index === 0 &&
    rule.position === exp.engine.spec.context - 1 && exp.pairs.some(p=>p.B===track)
}

export function currentFrame(exp, previous) {
  const prompt = exp.pair?.prompt ?? exp.config.prompt
  const pick = track => {
    const state = lastState(track)
    const i = track.rows.length-1
    return snapshot(exp.engine, state, prompt, track, i, previous?.get(track), ignoredLast(exp,track,i))
  }
  const a = pick(exp.pair?.A ?? exp.stem)
  return { step: a.step, a, b: exp.pair && exp.pair.B.rows.length > 1 ? pick(exp.pair.B) : null }
}

function challengeResults(engine, state, challenges, edit) {
  const run = tests => tests?.map(({ prompt, answer, ids, target, alternate }) => {
    const p = engine.forward(state, ids)
    const row = { prompt, answer, alternate, top: p.top, probability: p.probs[target] }
    if (edit?.kind === 'head') {
      const q = engine.forward(state, ids, edit)
      row.muted = { top: q.top, probability: q.probs[target] }
    }
    return row
  })
  return { main: run(challenges.main), other: run(challenges.contrast) }
}

export async function inspect(exp, { at, prompt, intervention, side: selected = 'B', tab, layer = 0, head = 0, index, focus, headMode }) {
  validPrompt(prompt)
  const { engine } = exp
  const result = {}
  const goals = meter(exp)
  const target = goals?.main.find(row => row.prompt === prompt)?.answer ?? expectedFor(goals?.id, prompt)?.answer
  const shared = at <= 0 ? await exp.seek('A', at) : null
  for (const side of sides) {
    const state = shared ?? await exp.seek(side, at)
    const { track, i } = exp.locate(side, at)
    const row = track.rows[i]
    const prior = i && side === selected ? await exp.seek(side,at-1) : null
    const before = capture(engine,state,prompt,track,i,true,prior,ignoredLast(exp,track,i))
    const item = result[side] = { row, before, hash: fingerprint(state), treatment: treatmentOf(exp, track)?.kind }
    const edit = !intervention?.side || intervention.side === side ? intervention : null
    if (edit?.kind === 'rate') {
      item.after = await exchangeRate(exp, side, at, prompt)
    } else if (edit?.kind === 'head') {
      item.after = mutedProbe(engine, state, prompt, edit)
    } else if (edit?.kind === 'weight' && edit.index === undefined) {
      if (row.update) {
        const { index, before } = row.update.largest
        const w = state.w.slice()
        w[index] = before
        item.after = engine.probe({ w }, prompt)
      }
    } else if (edit) {
      item.after = intervene(engine,state,prompt,edit)
      if (edit.kind==='activation' && edit.stage==='head') item.after.flow = patchedFlow(engine,state,prompt,edit,item.after)
    }

    if (tab === 'update' || tab === 'opening') {
      item.embeddings = Array.from(state.w.slice(0, engine.vocab.length * engine.spec.width))
      if (row.update) {
        const { rng } = await exp.seek(side, at - 1)
        const { x, y } = batchFor(engine, rng, track, i)
        item.sample = [...x.slice(0, engine.spec.context), y[engine.spec.context - 1]]
      }
    }
    if (tab === 'tests' && goals) item.tests = challengeResults(engine, state, goals, edit)
    if (side !== selected) continue
    if (goals?.id === 'copy' && prompt === 'BEACHBE' && engine.spec.context >= 7) {
      item.donors = donorTest(engine, state, layer, head)
      if (headMode && engine.spec.layers===2 && engine.spec.heads===2) {
        item.sites = positionTests(engine,state,layer,head)
      }
    }
    if (tab === 'attention') item.trace = attentionTrace(engine, state, prompt, layer, head)
    if (tab === 'update' || tab === 'examples') {
      const detail = item.weight = await weightTrace(exp, side, at, index)
      const t = engine.plan.weights.tensors.find(t => detail.index >= t.start && detail.index < t.start + t.size)
      detail.matrix = state.w.slice(t.start, t.start + t.size)
      if (!detail.start) {
        const old = await exp.seek(side, at - 1)
        detail.deltas = detail.matrix.map((v, j) => v - old.w[t.start + j])
      }
    }
    if (tab === 'changes' && row.update) {
      const old = await exp.seek(side, at - 1)
      const correct = engine.vocab.indexOf(target)
      item.changes = combinations(engine, old, state, prompt, focus ?? (correct >= 0 ? correct : before.top))
    }
  }
  return result
}
