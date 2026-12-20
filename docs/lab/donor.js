import { intervene } from '../engine/microscope.js'
import { requireThat } from '../engine/data.js'

export const donors = { swap: 'BECAHBE', control: 'BEAHCBE' }
export const modes = ['view', 'mute', 'swap', 'control']

export function change(lens, mode) {
  const { side, layer, head } = lens
  if (mode === 'mute') return { kind: 'head', side, layer, head }
  if (/^mute\/[1-7]$/.test(mode)) {
    return { kind:'activation', stage:'head', side, layer, head, position:Number(mode[5])-1, value:0 }
  }
  if (Object.hasOwn(donors, mode)) return { kind: 'activation', stage: 'head', side, layer, head, donor: donors[mode] }
  return null
}

export function publicMode(lens, edit) {
  if (edit?.side !== lens.side || edit.head !== lens.head || edit.layer !== lens.layer) return 'view'
  if (edit.kind === 'head') return 'mute'
  if (edit.kind==='activation' && edit.stage==='head' && edit.donor==null && edit.channel==null &&
      Number.isInteger(edit.position) && edit.position>=0 && edit.position<7 && edit.value===0) {
    return 'mute/'+(edit.position+1)
  }
  if (edit.kind !== 'activation' || edit.stage !== 'head' || edit.position != null || edit.channel != null) return 'view'
  return Object.keys(donors).find(k => edit.donor === donors[k]) ?? 'view'
}

export function donorTest(engine, state, layer, head) {
  const a = engine.vocab.indexOf('A'), c = engine.vocab.indexOf('C')
  requireThat(a > 0 && c > 0 && engine.spec.context >= 7, 'Use the loop recording for this test.')
  const brief = p => ({ top: p.top, a: p.probs[a], c: p.probs[c], margin: p.logits[a] - p.logits[c] })
  return Object.fromEntries(modes.map(mode => {
    const edit = change({ layer, head }, mode)
    const q = edit ? intervene(engine, state, 'BEACHBE', edit) : engine.probe(state, 'BEACHBE')
    return [mode, brief(q)]
  }))
}
