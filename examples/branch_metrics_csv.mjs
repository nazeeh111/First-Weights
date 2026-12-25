#!/usr/bin/env node
// SPDX-License-Identifier: MIT
/**
 * Export copying-experiment metrics to CSV and locate where branches A and B diverge.
 *
 * First Weights trains two branches that share the first 128 steps before
 * splitting onto different learning rates. This script exports all per-step
 * metrics via `node scripts/lab.mjs metrics copy --out FILE` into a temporary
 * directory, parses the CSV, and prints the first step where the branches differ
 * in weights, the first step where their top prompt predictions diverge, and a
 * summary table through the final step.
 *
 * Uses only Node built-ins and scripts/lab.mjs; leaves the checkout clean.
 *
 * Run from the repository root:
 *
 *     node examples/branch_metrics_csv.mjs
 */

import { spawnSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('..', import.meta.url))

function lab(args) {
  const proc = spawnSync(process.execPath, [join(root, 'scripts', 'lab.mjs'), ...args], {
    cwd: root, encoding: 'utf8', timeout: 60000,
  })
  if (proc.status !== 0) {
    process.stderr.write(proc.stdout + proc.stderr)
    throw new Error(`lab.mjs ${args[0]} exited with ${proc.status}`)
  }
  return proc.stdout
}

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

function firstStep(steps, predicate) {
  for (const step of steps) if (predicate(step)) return step
  return null
}

function letter(vocab, id) {
  const token = vocab[Number(id)]
  return token === '' ? '<blank>' : token
}

function fixed(value, digits = 4) {
  return Number(value).toFixed(digits)
}

const work = mkdtempSync(join(tmpdir(), 'fw-metrics-'))
try {
  const csvPath = join(work, 'copy-metrics.csv')
  lab(['metrics', 'copy', '--out', csvPath])
  const rows = parseCSV(readFileSync(csvPath, 'utf8'))
  const shared = byStep(rows, 'shared')
  const a = byStep(rows, 'A')
  const b = byStep(rows, 'B')
  const vocab = lab(['inspect', 'copy', '--step', '0', '--side', 'B'])
  const tokens = JSON.parse(vocab).probe.vocab

  const branchSteps = [...a.keys()].filter(step => b.has(step)).sort((x, y) => x - y)
  const fork = branchSteps[0]
  const last = branchSteps.at(-1)
  const splitWeights = firstStep(branchSteps, s => a.get(s).state_hash !== b.get(s).state_hash)
  const splitGuess = firstStep(branchSteps, s => a.get(s).top_id !== b.get(s).top_id)

  console.log(`copy experiment metrics: ${rows.length} CSV rows, ` +
    `${shared.size} shared steps, ${branchSteps.length} steps per branch`)
  console.log(`branches start at step ${fork}: A rate ${a.get(fork).rate}, B rate ${b.get(fork).rate}`)
  console.log(`same weights at step ${fork}: ${a.get(fork).state_hash === b.get(fork).state_hash ? 'yes' : 'no'}` +
    ` (state ${a.get(fork).state_hash})`)
  console.log(`first step with different weights: ${splitWeights}`)
  if (splitGuess !== null) {
    const ga = a.get(splitGuess)
    const gb = b.get(splitGuess)
    console.log(`first step with different top guesses: ${splitGuess}, ` +
      `A picks ${letter(tokens, ga.top_id)}, B picks ${letter(tokens, gb.top_id)}`)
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
      letter(tokens, ra.top_id).padStart(5) + '  ' +
      letter(tokens, rb.top_id).padStart(5))
  }

  console.log()
  const lower = Number(a.get(last).validation_nats) < Number(b.get(last).validation_nats) ? 'A' : 'B'
  console.log(`at step ${last}, branch ${lower} has the lower validation loss`)
} finally {
  rmSync(work, { recursive: true, force: true })
}
