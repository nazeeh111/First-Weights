import { sides } from '../engine/experiment.js'
import { measurementHistory } from '../engine/meters.js'

// Follow the actual inherited checkpoint. A branch forked from an earlier
// ancestor does not inherit edits that occurred after that point.
export function dataEdits(exp) {
  function edited(pair, side, at) {
    if (!pair) return false
    const rule = pair.treatment
    if (at >= 1 && rule) {
      if (rule.kind === 'once' && rule.rate === undefined &&
        ((side === 'B' && rule.B !== exp.config.texts.train) || ((side === 'A' || at > 1) && rule.A !== exp.config.texts.train))) return true
      if (rule.kind === 'example' && side === 'B') return true
      if (rule.kind === 'corpus' && rule[side] !== exp.config.texts.train) return true
    }
    const parent = pair.parent
    return !!parent && edited(exp.pairs[parent.pair],parent.side,parent.at + Math.min(0,at))
  }
  return sides.filter(s => edited(exp.pair,s,(exp.pair?.[s].rows.length ?? 1) - 1))
}

export function displayedScores(exp) {
  const result = measurementHistory(exp,true)
  if (!result) return null
  const edits = dataEdits(exp)
  if (edits.length && ['copy','clock'].includes(result.id)) {
    result.edited = edits
    if (!exp.config.tests || result.id === 'clock') {
      result.label = result.id === 'clock' ? 'Probe sums' : 'Probe loops'
    }
  }
  return result
}
