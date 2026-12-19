import { stream, requireThat, integer } from '../engine/data.js'
import { example } from './example.js'

export const alphabet = 'ABCDEFGH'
export const lessons = {
  copy: { title: 'Learning to copy', question: 'Can a transformer learn to copy?',
    description: 'Predict the next letter in an unfamiliar loop. Follow the head that looks back.' },
  flags: { title: 'Forgetting a rule', question: 'Can it learn a new code and keep the old one?',
    description: 'Teach a second code. Give one branch reminders and measure what survives.' },
  conflict: { title: 'Contradictory evidence', question: 'When does new evidence win?',
    description: 'Keep the cue identical and change its answer in one branch.' },
  sky: { title: 'The color of the sky', question: 'Which branch will learn faster?',
    description: 'Revisit the original color experiment and isolate a single update.' }
}

function motif(random, length) {
  const available = [...alphabet]
  return Array.from({ length }, () => available.splice(Math.floor(random.next() * available.length), 1)[0]).join('')
}

function loops(seed, size, repeats = 12) {
  const random = stream(seed)
  let text = ''
  while (text.length < size) {
    const length = 3 + Math.floor(random.next() * 4)
    text += motif(random, length).repeat(repeats) + '|'
  }
  return text
}

export function copying(seed = 42) {
  return {
    title: lessons.copy.title,
    spec: { seed, width: 16, layers: 2, heads: 2, context: 12, batch: 8 },
    texts: { train: loops(803, 16000), validation: loops(1601, 2000) },
    prompt: 'BEACHBE', warmup: 128, initialRate: 0.005,
    rateA: 0.001, rateB: 0.005, updates: 512, privateText: false
  }
}

const keys = 'ABCD'
function codes(seed, n) {
  const random = stream(seed)
  return Array.from({ length: n }, () => Math.floor(random.next() * keys.length))
}

export function flagText(input, cue, shift) {
  return input.map(i => cue + keys[i] + ((i + shift) % keys.length) + ' ').join('')
}

export function flags(conflict = false, seed = 42) {
  const sequence = codes(491, 1024)
  const train = flagText(sequence, '0', 0)
  const alternate = flagText(sequence, conflict ? '0' : '1', 2)
  const rate = conflict ? 0.007 : 0.01
  const rehearsal = stream(987)
  const reminders = sequence.map((_, i) =>
    (rehearsal.next() < 0.5 ? train : alternate).slice(i * 4, i * 4 + 4)).join('')
  return {
    title: lessons[conflict ? 'conflict' : 'flags'].title,
    spec: { seed, width: 16, layers: conflict ? 1 : 2, heads: 2, batch: 4, context: 12 },
    texts: { train, validation: flagText(codes(731, 128), '0', 0) },
    warmup: 112, initialRate: 0.012, rateA: rate, rateB: rate, prompt: '0A',
    updates: conflict ? 128 : 224, privateText: false,
    treatment: { kind: 'corpus', A: conflict ? train : reminders, B: alternate }
  }
}

export function recipe(key) {
  if (key === 'sky') return example()
  if (key === 'copy') return copying()
  if (key === 'flags' || key === 'conflict') return flags(key === 'conflict')
  throw Error('Unknown recording.')
}

export function identify(config) {
  for (const key of Object.keys(lessons)) {
    const source = recipe(key)
    if (source.texts.train === config.texts.train && source.texts.validation === config.texts.validation &&
      JSON.stringify(source.treatment) === JSON.stringify(config.treatment)) return key
  }
  return null
}

// Hold out both the query and the edited version. They have the same length,
// multiset, repeated key and final position. Only two successor candidates swap.
// balance all eight possible answers within each bank.
function probeSet(seed, count, exclude, training) {
  const rng = stream(seed)
  const examples = []
  for (let j = 0; j < count; j++) {
    const size = 5 + Math.floor(j / 8) % 2
    const answer = alphabet[j % alphabet.length]
    for (let tries = 0; ; tries++) {
      requireThat(tries < 100000, 'Could not build disjoint tests.')
      const word = motif(rng, size)
      const key = Math.floor(rng.next() * (size - 2))
      const source = key + 1
      if (word[source] !== answer) continue
      const foil = source + 1 + Math.floor(rng.next() * (size - source - 1))
      const swap = [...word]
      ;[swap[source], swap[foil]] = [swap[foil], swap[source]]
      const prefix = word.slice(0, key + 1)
      const prompt = word + prefix, alternate = swap.join('') + prefix
      if ([prompt, alternate].some(x => exclude.has(x) || training.some(t => t.includes(x)))) continue
      exclude.add(prompt)
      exclude.add(alternate)
      examples.push({ prompt, alternate, answer, foil: word[foil], source, key, size })
      break
    }
  }
  return examples
}

let banks
export function copyBanks() {
  if (!banks) {
    const { train, validation } = copying().texts
    const exclude = new Set(['BEACHBE', 'BECAHBE'])
    const bank = (seed, count) => probeSet(seed, count, exclude, [train, validation])
    const seen = train.split('|').map(chunk => {
      const size = chunk.indexOf(chunk[0], 1)
      if (size < 5) return null
      const key = 1
      return { prompt: chunk.slice(0, size + key + 1), answer: chunk[key + 1], source: key + 1, key, size }
    }).filter(Boolean).slice(0, 32)
    banks = { screen: bank(11009, 32), calibration: bank(21478, 48), test: bank(33827, 96), seen }
  }
  return banks
}

export function codeProbes(cue, shift) {
  return [...keys].map((k, i) => ({ prompt: cue + k, answer: String((i + shift) % keys.length) }))
}

export function expectedFor(key, prompt) {
  if (key === 'copy') {
    const size = prompt.indexOf(prompt[0], 1)
    if (size >= 3 && size <= 6 && [...prompt].every(x => alphabet.includes(x)) &&
        new Set(prompt.slice(0, size)).size === size &&
        [...prompt].every((ch, j) => prompt[j % size] === ch)) {
      const source = prompt.length % size
      return { answer: prompt[source], source, key: (source + size - 1) % size, size }
    }
  }
  if (key === 'sky') {
    const hit = [...recipe('sky').texts.train.matchAll(/^the (\w+) is (\w+)/gm)]
      .find(row => 'the ' + row[1] + ' is ' === prompt)
    if (hit) return { answer: hit[2][0], word: hit[2] }
  }
  if (key === 'flags' || key === 'conflict') {
    const row = [...codeProbes('0', 0), ...(key === 'flags' ? codeProbes('1', 2) : [])].find(r => r.prompt === prompt)
    if (row) return { answer: row.answer, alternative: key === 'conflict' ? String((+row.answer + 2) % 4) : '' }
  }
  return null
}

export function customTests(lines, vocab, context) {
  const entries = lines.split('\n').filter(Boolean)
  integer(entries.length, 1, 32, 'Number of tests')
  return entries.map((line, i) => {
    const chars = [...line]
    const answer = chars.pop(), prompt = chars.join('')
    requireThat(prompt && chars.length <= context && [...line].every(c => vocab.includes(c)),
      'Row ' + (i + 1) + ' needs a prompt within the context and a final answer, all in the training alphabet.')
    return { prompt, answer }
  })
}
