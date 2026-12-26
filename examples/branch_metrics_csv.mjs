#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Run with node examples/branch_metrics_csv.mjs. This uses the same export
// as Files and "lab.mjs metrics copy --out copy.csv", entirely in memory.
import { readFile } from 'node:fs/promises'
import { metricsCSV, recover } from '../docs/engine/archive.js'
import { stories } from '../docs/runs/frames.js'

// Only apply the release pin to this bundled recording. For your own files
// call recover(text) to check their entire training history.
const file = new URL('../docs/runs/copy.json', import.meta.url)
const { exp } = await recover(await readFile(file, 'utf8'), null, { pinned: stories.copy.digest })
const tokens = exp.engine.vocab

// The lab exports only numbers, identifiers and space-separated offsets.
function parseCSV(text) {
  const [header, ...lines] = text.trim().split(/\r?\n/)
  const columns = header.split(',')
  return lines.map(line => {
    const cells = line.split(',')
    if (cells.length !== columns.length) throw new Error(`bad CSV row: ${line}`)
    return Object.fromEntries(columns.map((name, i) => [name, cells[i]]))
  })
}

function byStep(rows, side) {
  const table = new Map()
  for (const row of rows) if (row.side === side) table.set(Number(row.step), row)
  return table
}

// A state fingerprint also covers the optimizer and sampler. Inspect the
// weight arrays themselves at consecutive steps until the first difference.
async function firstWeightChange(steps) {
  for (const step of steps) {
    const offset = step - steps[0]
    const { w: left } = await exp.seek('A', offset)
    const { w: right } = await exp.seek('B', offset)
    if (left.some((weight, i) => weight !== right[i])) return step
  }
  return null
}

function letter(id) {
  return tokens[Number(id)] || '<blank>'
}

function fixed(value) {
  return Number(value).toFixed(4)
}

const rows = parseCSV(metricsCSV(exp))
const shared = byStep(rows, 'shared')
const a = byStep(rows, 'A')
const b = byStep(rows, 'B')
const branchSteps = [...a.keys()].filter(step => b.has(step)).sort((x, y) => x - y)
const fork = branchSteps[0]
const last = branchSteps.at(-1)
const splitWeights = await firstWeightChange(branchSteps)
const splitGuess = branchSteps.find(s => a.get(s).top_id !== b.get(s).top_id) ?? null

console.log(`copy experiment metrics: ${rows.length} CSV rows, ` +
  `${shared.size} shared steps, ${branchSteps.length} steps per branch`)
console.log(`branches start at step ${fork}: A rate ${a.get(fork).rate}, B rate ${b.get(fork).rate}`)
console.log(`same weights at step ${fork}: ${splitWeights !== fork ? 'yes' : 'no'}` +
  ` (state ${a.get(fork).state_hash})`)
console.log(`first step with different weights: ${splitWeights ?? 'none'}`)
if (splitGuess !== null) {
  const ga = a.get(splitGuess)
  const gb = b.get(splitGuess)
  console.log(`first step with different top guesses: ${splitGuess}, ` +
    `A picks ${letter(ga.top_id)}, B picks ${letter(gb.top_id)}`)
}

console.log()
console.log('step  A loss  B loss  A correct  B correct  A top  B top')
const marks = [...new Set([fork, splitWeights, splitGuess, last])].filter(s => s !== null).sort((x, y) => x - y)
for (const s of marks) {
  const ra = a.get(s)
  const rb = b.get(s)
  console.log(
    String(s).padStart(4) + '  ' +
    fixed(ra.validation_nats).padStart(6) + '  ' +
    fixed(rb.validation_nats).padStart(6) + '  ' +
    `${ra.correct}/${ra.total}`.padStart(9) + '  ' +
    `${rb.correct}/${rb.total}`.padStart(9) + '  ' +
    letter(ra.top_id).padStart(5) + '  ' +
    letter(rb.top_id).padStart(5))
}

console.log()
const lower = Number(a.get(last).validation_nats) < Number(b.get(last).validation_nats) ? 'A' : 'B'
console.log(`at step ${last}, branch ${lower} has the lower validation loss`)
