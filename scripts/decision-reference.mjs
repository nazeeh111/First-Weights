// The Python reference reads its weights and draws its own windows.
// Only the resulting JS predictions are sent to the independent checker.
import {readFile} from 'node:fs/promises'
import {recover} from '../docs/engine/archive.js'
import {decisionScan} from '../docs/engine/decision.js'
import {stories} from '../docs/runs/frames.js'
const {exp}=await recover(await readFile('docs/runs/copy.json','utf8'),null,{pinned:stories.copy.digest})
const scan=await decisionScan(exp,{side:'B',step:137})
console.log(JSON.stringify([scan.result,...scan.rows.map(r=>r.end)]))
