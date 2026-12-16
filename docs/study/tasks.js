import { stream } from '../engine/data.js'

// All strings are generated here. History and development share mechanics but
// no task IDs, generators with identical parameters, or data streams.
export const historyTasks = [
  ['lanterns', 'cycle', 'abcdefgh', 0.03, 12, 1],
  ['chimes', 'cycle', 'xyzw', 0.25, 16, 1],
  ['birds', 'echo', 'abcde', 0.10, 12, 1],
  ['signals', 'echo', '012345678', 0.20, 16, 2],
  ['market', 'lines', 'apple bear cloud dune elm finch', 0.05, 16, 1],
  ['garden', 'lines', 'oat nut pear fig herb yam', 0.25, 12, 2]
]
export const developmentTasks = [
  ['compass', 'cycle', 'NSEWULR', 0.14, 16, 1],
  ['ripples', 'echo', 'pqrsuv', 0.04, 12, 2],
  ['harbor', 'lines', 'sail mast tide rope sand pier', 0.16, 12, 1],
  ['switches', 'xor', '01234', 0.08, 16, 1],
  ['ribbons', 'mirror', 'jklt', 0.12, 12, 1]
]
export const seeds = [11, 23, 37, 53, 71, 89, 109, 131]
export const sourceSeeds = [701, 907]
export const budget = { trials: 4, steps: 32, batch: 3, context: 12 }

function makeText([, kind, symbols, noise], seed, length) {
  const rng = stream(seed)
  const alphabet = kind === 'lines' ? symbols.split(' ') : [...symbols]
  const n = alphabet.length, draw = () => Math.floor(rng.next() * n)
  let text = ''
  let a = draw(), b = draw()
  while (text.length < length) {
    const corrupt = rng.next() < noise
    if (kind === 'lines') {
      a = draw()
      b = corrupt ? draw() : (a + 1) % n
      text += 'a ' + alphabet[a] + ' by the ' + alphabet[b] + '.\n'
    } else if (kind === 'echo' || kind === 'mirror') {
      const w = Array.from({ length: 3 }, draw)
      const copy = kind === 'mirror' ? w.slice().reverse() : w.slice()
      if (corrupt) copy[1] = draw()
      text += [...w, ...copy].map(x => alphabet[x]).join('') + '|'
    } else {
      const choice = kind === 'cycle' ? (b + 1) % n : (a ^ b) % n
      a = b
      b = corrupt ? draw() : choice
      text += alphabet[b]
    }
  }
  return text.slice(0, length)
}

export function task(def) {
  const [id, , , , width, layers] = def
  const i = [...historyTasks, ...developmentTasks].findIndex(r => r[0] === id)
  if (i < 0) throw Error('Unknown task.')
  const key = (i + 1) * 10007
  const { batch, context } = budget
  return {
    id, spec: { width, layers, batch, context, heads: 2 },
    texts: { train: makeText(def, key, 1536), validation: makeText(def, key + 1, 289) },
    // Do not even generate this split during policy search.
    test: () => makeText(def, key + 2, 289)
  }
}

export function trialSeed(seed, slot) {
  return (Math.imul(seed, 100003) + Math.imul(slot + 1, 1009)) >>> 0
}
