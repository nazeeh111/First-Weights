// Six new setups. No candidate, score or policy enters this generator.
// Every length-12 substring in either evaluation stream is absent from
// the earlier splits of that setup. Shorter strings can and do overlap.
import { stream } from '../../docs/engine/data.js'
import { budget } from '../../docs/study/tasks.js'

export const seeds = [157, 163, 179, 191, 211, 223, 241, 263, 271, 293, 307, 331]
export const setups = ['clocks', 'brackets', 'beacon', 'receipts', 'lanes', 'station']

const prose = [
  `at the south end of the lake a little station sits above the rocks. most days we arrive by bicycle. the track cuts through a patch of wild mint and turns twice before it reaches the door. there are six hooks for coats and a blue bench for visitors. we sign a ledger when we get in. beside each name goes a time and a mark for the weather. for fog we draw a short wave. for rain we draw a crooked line. on the wall is a map of the shore with a grid of fine blue squares. a red pin in each square means we have left a jar there. the jars sit just under the surface and catch a sample every hour. in july the water is so clear we can count the pebbles on the bottom. the winter brings a very different view. snow coats each roof and every sound comes from far away. we haul the jars up using long poles. sometimes a jar comes back full of weeds. sometimes we find a small green shrimp that jumps as soon as we touch the glass. our job is to keep notes and to measure how much light passes through each sample. i like to fill a spare jar with tap water and stand it next to a cloudy sample. even a quick glance shows the difference. at lunch we eat bread on the bench and watch the little ferry cross the bay. the pilot waves at us each time she passes. by five we have washed the glass and hung the poles on their hooks. the last person out checks the door and brings the red pins back to the desk. on the way home i stop at a quiet bend to watch the birds. they turn all at once as if a single pair of wings had carried them across the lake. beyond them a yellow stripe of sun shines on the hills.`,
  `this morning a fox walked past our gate before anyone had taken off a coat. it waited near a pile of rope while we made tea. then a gull called from the jetty and the fox slipped through a gap in the fence. we took a bucket down to the edge of the bay and found a film of ice as thin as paper. i wrote the time on my sleeve.`,
  `wind rattled our windows all afternoon. by sunset the waves were breaking over the wooden steps. from behind the west window i could see an empty boat rolling at its post. each time a wave hit the side it made a soft drum beat. we stayed late to make sure the ropes would hold. at nine the moon came out and the wind fell still.`
]

function line(name, r) {
  const draw = n => Math.floor(r.next() * n)
  const pick = alphabet => alphabet[draw(alphabet.length)]
  const word = (n, alphabet) => Array.from({ length: n }, () => pick(alphabet)).join('')
  const pad = n => String(n).padStart(2, '0')
  switch (name) {
    case 'clocks':
      return pad(draw(24)) + ':' + pad(draw(60)) + ':' + pad(draw(60)) + ' ' + pick('abcde') + '\n'
    case 'brackets': {
      const left = word(5, '([{<')
      return left + [...left].reverse().map(c => ')]}>'['([{<'.indexOf(c)]).join('') + '|'
    }
    case 'beacon': {
      const key = word(4, 'abcefg')
      return key + ':' + key.slice(1) + key[0] + '.' + word(2, 'abcefg') + '|'
    }
    case 'receipts':
      return pick(['tea', 'fig', 'jam', 'oat', 'rye', 'egg', 'nut']) + ' ' + (1 + draw(7)) + 'x' + (1 + draw(9)) +
        '.' + pad(draw(100)) + '\n'
    case 'lanes': {
      let i = draw(8)
      return Array.from({ length: 17 }, () => {
        i = (i + pick([1, 1, 2, 3, 7])) % 8
        return 'abcdefgh'[i]
      }).join('')
    }
    default: throw Error('Unknown generator.')
  }
}

export function overlap(text, reference, size = budget.context) {
  let count = 0
  for (let i = 0; i + size <= text.length; i++) count += Number(reference.includes(text.slice(i, i + size)))
  return count
}

function generate(id, split, exclude) {
  const length = split === 0 ? 1536 : 289
  if (id === 'station') return prose[split].slice(0, length)
  const r = stream(101701 * (setups.indexOf(id) + 1) + 1009 * split)
  let text = ''
  for (let tries = 0; text.length < length; tries++) {
    if (tries > 10000) throw Error('Insufficient variety in ' + id)
    const extra = line(id, r).slice(0, length - text.length)
    const crossing = text.slice(1 - budget.context) + extra
    if (exclude.some(old => overlap(crossing, old))) continue
    text += extra
  }
  return text
}

export function setup(id) {
  const i = setups.indexOf(id)
  if (i < 0) throw Error('Unknown setup.')
  const train = generate(id, 0, [])
  const validation = generate(id, 1, [train])
  const spec = { context: budget.context, batch: budget.batch, heads: 2,
    width: [12, 12, 16, 16, 12, 16][i], layers: [1, 2, 1, 1, 2, 1][i] }
  return { spec, texts: { train, validation }, test: () => generate(id, 2, [train, validation]) }
}

export function verifySplits(id) {
  const { texts: { train, validation }, test } = setup(id)
  const held = test()
  const counts = {
    trainValidation: overlap(validation, train),
    trainTest: overlap(held, train),
    validationTest: overlap(held, validation),
    unknown: [...validation + held].filter(c => !train.includes(c)).length
  }
  if (train.length !== 1536 || validation.length !== 289 || held.length !== 289 ||
    Object.values(counts).some(v => v !== 0)) throw Error(id + ' failed split audit ' + JSON.stringify(counts))
  return counts
}
