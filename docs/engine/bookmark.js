import { integer, requireThat } from './data.js'
import { sides, validPrompt } from './experiment.js'

// Visual state is optional. Canonicalize every field before rendering or
// running an intervention. Never hydrate HTML, result claims or executable code.
const optional = (n, count, name) => n == null ? null : integer(n, 0, count - 1, name)
const replacement = value => {
  requireThat(Number.isFinite(value) && Math.abs(value) <= 100, 'Invalid edit value.')
  return value
}
const branch = value => {
  requireThat(sides.includes(value), 'Unknown inspection branch.')
  return value
}

function intervention(exp, at, edit, time) {
  if (edit == null) return null
  const { kind } = edit
  const { spec } = exp.engine
  const scope = edit.side == null ? {} : { side: branch(edit.side) }
  if (kind === 'rate') {
    requireThat(!exp.pair?.treatment && at > 0 && exp.pair?.A.rows[at]?.backend === 'cpu',
      'A rate swap needs a CPU update on an ordinary comparison.')
    return { kind }
  }
  if (kind === 'weight') {
    if (edit.index == null) return { kind }
    return { kind, ...scope, index: integer(edit.index, 0, exp.engine.plan.weights.count - 1, 'Weight'), value: replacement(edit.value) }
  }
  const layer = integer(edit.layer, 0, spec.layers - 1, 'Layer')
  const head = integer(edit.head, 0, spec.heads - 1, 'Head')
  if (kind === 'head') return { kind, ...scope, layer, head }
  const { stage } = edit
  requireThat(kind === 'activation' && scope.side && ['head','mlp','residual'].includes(stage), 'Choose an activation site.')
  const width = stage === 'head' ? spec.width / spec.heads : stage === 'mlp' ? spec.width * 2 : spec.width
  const result = { kind, ...scope, stage, layer, head,
    channel: optional(edit.channel, width, 'Activation channel'), position: optional(edit.position, time, 'Activation position') }
  if (edit.donor == null) return { ...result, value: replacement(edit.value) }
  const donor = validPrompt(edit.donor)
  requireThat([...donor].length === time, 'Donor length does not match.')
  return { ...result, donor }
}

export function bookmark(exp, input) {
  if (input == null) return null
  const { at, tab, lens } = input
  exp.locate('A', at)
  const { spec, vocab, plan } = exp.engine
  const prompt = validPrompt(input.prompt)
  const time = Math.min([...prompt].length, spec.context)
  requireThat(['tokens','attention','changes','update','examples','tests','generate'].includes(tab), 'Unknown inspector.')
  const position = optional(lens.position, time, 'Input position')
  const view = {
    at, tab, prompt,
    lens: {
      side: branch(lens.side), layer: integer(lens.layer, 0, spec.layers - 1, 'Layer'),
      head: integer(lens.head, 0, spec.heads - 1, 'Head'), position,
      channel: integer(lens.channel, 0, spec.width / spec.heads - 1, 'Head channel'),
      index: optional(lens.index, plan.weights.count, 'Weight'),
      focus: optional(lens.focus, vocab.length, 'Target'),
      mask: integer(lens.mask, 0, 15, 'Update mask')
    },
    intervention: intervention(exp, at, input.intervention, time)
  }
  if (lens.view != null) {
    requireThat(['network','arcs','atlas','training'].includes(lens.view),'Unknown model view.')
    view.lens.view = lens.view
  }
  if (lens.example != null) view.lens.example = integer(lens.example,0,31,'Challenge index')
  if (lens.temperature != null) {
    requireThat(Number.isFinite(lens.temperature) && lens.temperature >= 0.1 && lens.temperature <= 3, 'Invalid worksheet temperature.')
    view.lens.temperature = lens.temperature
    view.lens.tokenId = integer(lens.tokenId,0,vocab.length - 1,'Worksheet token')
  }
  if (lens.mathOpen === true) view.lens.mathOpen = true
  // No custom links, callbacks, DOM state or untrusted numerical results.
  return view
}
