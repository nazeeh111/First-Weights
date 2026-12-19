import assert from 'node:assert/strict'
import { stream } from '../../docs/engine/data.js'
import { methods, mean, propose, rates } from '../../docs/study/controller.js'
import { seeds, setups } from './splits.mjs'

export const policies = [...methods, 'random']

export function choose(policy, features, seed, local, history) {
  if (policy !== 'random') return propose(policy, features, seed, local, history).rate
  const random = stream(seed ^ 0xba5eba11)
  const remaining = rates.slice()
  let choice
  for (let i = 0; i <= local.length; i++) {
    choice = remaining.splice(Math.floor(random.next() * remaining.length), 1)[0]
  }
  return choice
}

export function paired(rows, comparator, field = 'gain') {
  const difference = (setup, seed) => {
    const block = rows.filter(row => row.id === setup && row.seed === seed)
    const value = k => {
      const matches = block.filter(row => row.policy === k)
      assert.equal(matches.length, 1)
      return matches[0].test[field]
    }
    return value('history') - value(comparator)
  }
  const raw = Object.fromEntries(setups.map(id => [id, seeds.map(seed => difference(id, seed))]))
  const columns = Object.values(raw)
  const bySeed = seeds.map((_, j) => mean(columns.map(column => column[j])))
  const all = columns.flat()
  const draw = stream(8128)
  const samples = Array.from({ length: 10000 }, () =>
    mean(seeds.map(() => bySeed[Math.floor(draw.next() * seeds.length)]))).sort((a, b) => a - b)
  return { mean: mean(all), low: samples[249], high: samples[9749], raw,
    wins: all.filter(x => x > 0).length, ties: all.filter(x => x === 0).length, losses: all.filter(x => x < 0).length,
    byTask: Object.fromEntries(setups.map(id => [id, mean(raw[id])])),
    excluding: Object.fromEntries(setups.map(id => [id, mean(setups.filter(k => k !== id).flatMap(k => raw[k]))])) }
}
