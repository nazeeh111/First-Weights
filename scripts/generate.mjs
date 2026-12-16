import { readFile, stat } from 'node:fs/promises'
import { Engine, engineVersion } from '../docs/engine/model.js'
import { limits, shape, requireThat } from '../docs/engine/data.js'
import { recover } from '../docs/engine/archive.js'
import { lastState } from '../docs/engine/experiment.js'

const [path, prompt = 'the sky is ', side = 'B', count = '80', temperature = '0.8', seed = '1234'] = process.argv.slice(2)
if (!path) throw Error('Pass a model JSON or full experiment, then prompt, side, length, temperature and sampling seed.')
requireThat((await stat(path)).size <= limits.archive, 'File exceeds 32 MiB.')
const text = await readFile(path, 'utf8')
const model = JSON.parse(text)
let engine, state
if (model.format === 'first-weights/model-1') {
  const spec = shape(model.spec)
  requireThat(model.version === engineVersion && Array.isArray(model.vocab) && model.vocab[0] === '' &&
    model.vocab.slice(1).every(c => typeof c === 'string' && [...c].length === 1), 'Unsupported vocabulary.')
  const alphabet = model.vocab.slice(1).join('')
  const fill = alphabet + alphabet.repeat(spec.context)
  engine = new Engine(spec, { train: fill, validation: fill })
  requireThat(JSON.stringify(engine.vocab) === JSON.stringify(model.vocab) &&
    JSON.stringify(engine.plan.weights.tensors) === JSON.stringify(model.tensors), 'Model layout mismatch.')
  requireThat(Array.isArray(model.weights) && model.weights.length === engine.plan.weights.count &&
    model.weights.every(Number.isFinite), 'Invalid weights.')
  state = { w: Float32Array.from(model.weights) }
} else {
  requireThat(['A', 'B'].includes(side), 'Choose branch A or B.')
  const { exp } = await recover(text)
  engine = exp.engine
  state = lastState(exp.pair?.[side] ?? exp.stem)
}
console.log(prompt + engine.generate(state, prompt, Number(count), Number(temperature), Number(seed)))
