import { fingerprint } from './experiment.js'
import { requireThat } from './data.js'

// One-step counterfactual. First prove that the original transition is
// reproducible, then substitute only the learning rate on the same batch.
export async function exchangeRate(exp, side, at, prompt) {
  const pair = exp.pair
  requireThat(pair && !pair.treatment && at > 0 && pair[side].rows[at]?.backend === 'cpu',
    'Choose a CPU update after the fork to exchange rates.')
  const previous = await exp.seek(side, at - 1)
  const saved = pair[side].rows[at]
  const ref = await exp.engine.step(previous, pair['rate' + side])
  requireThat(fingerprint(ref.state) === saved.hash, 'Original step could not be reproduced exactly.')
  const other = side === 'A' ? 'B' : 'A'
  const alternative = await exp.engine.step(previous, pair['rate' + other])
  requireThat(alternative.update.offsets.every((offset, i) => offset === saved.update.offsets[i]),
    'Counterfactual data order does not match.')
  return exp.engine.probe(alternative.state, prompt)
}
