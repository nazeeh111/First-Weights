# A local experiment in scripts

Use Node 22.14+ from the project root. The commands here use the same decoder, sampling, comparison and archive modules as the browser. They run on CPU and require no packages, server or API key.

## Teach the last layer of a pretrained model

Use a directory that exists. Each output must be new. The following creates a saved public run at the reworded Earth sky question, compares extra protection, then repeats with one training answer omitted.

```sh
node scripts/lab.mjs teach vela --question 7 --test eight --out my-world.lesson.json
node scripts/lab.mjs teach my-world.lesson.json --omit 3 --out without-sky.lesson.json
node scripts/lab.mjs adapter my-world.lesson.json --side B --out first-weights-B.zip
```

At seed 42 and step 64 expect a probability of about 0.972 for pink in B, then about 0.153 after omitting practice example 3. The extra challenge counts 15 changed Earth predictions for B and 9 with eight protected prompts, out of 16. Open a saved lesson using **Teach 1.7B → Open**. Read [the model guide](../native/STUDIO.md) before applying an exported ZIP.

A quoted public link works as input, including its selected prompt and step. Question and practice indices are one-based, so question 7 has URL index 6. Omitting an answer reruns the same optimizer with that loss term set to zero. Use `--omit 0` to restore it. New settings restart both branches. Use `--to` to move to an absolute step, up to 128, and `--side` to select a branch. The adapter command exports only the cursor or `--step`.

```sh
node scripts/lab.mjs teach '#studio/1/6735/42/8/0.3/0.8/64/64/B/6/-1'
node scripts/lab.mjs teach vela --targets 3,6,9,4 --rank 4 --rate 0.125 --seed 12 --to 96
```

To train from your own [local files](../native/STUDIO.md), use Node 24 with a compatible model under `./model`. The first command performs the entire forward pass in the same CPU decoder as the browser. The second reuses the measurements.

```sh
node scripts/lab.mjs features native/lunar.json --base ./model --out lunar.features.json
node scripts/lab.mjs teach lunar.features.json --out lunar.lesson.json
```

Treat the generated files as private. File input produces no share URL or prompt text in normal terminal output.

## Change one update and save the result

```sh
node scripts/lab.mjs decide copy --step 137 --side B --change 136 --out changed.fw.json
node scripts/lab.mjs inspect changed.fw.json --pair 1 --step 137 --side B
node scripts/lab.mjs inspect changed.fw.json --pair 2 --step 137 --side B
node scripts/lab.mjs replay changed.fw.json
node scripts/lab.mjs metrics changed.fw.json --out changed.csv
```

The public copying archive is pinned. A control recomputation in the selected window must match its stored states. At 137 the original B chooses H (token 8, state `62f4c033`). Changing update 136 gives B (token 2, state `fc76f58f`). Open `changed.fw.json` in **Files**. The second comparison has A repeating the source and B taking a single smaller update. **Return to parent** goes back to the original history. Full CPU replay checks 1,161 rows including the new fork’s two copies of its starting state.

Run without `--out` for a read-only scan. A kept fork is constructed privately and verified before it is added. On evidence comparisons such as `conflict`, the replacement borrows one batch at the same offsets. The next update uses the ordinary data stream again.

## Reproduce a published matrix cell

```sh
node scripts/lab.mjs case '#selection/74001/1/1'
node scripts/lab.mjs case '#selection/74001/1/2'
```

The first case changes C to A at step 159. The second retains A at step 155. The number after the seed identifies the test prompt. The final number identifies the prompt that supplies the step. Both numbers are one-based positions in the [24-prompt bank](../docs/runs/selection.json), so excluded prompts leave gaps. You can also paste the full public link in quotes. The command parses its coordinates without fetching it. It trains the model, replays at the chosen step and checks both winners, both state fingerprints and probability of the original winner in both paths to the precision in the public data file. Add `--out case.fw.json` to keep the alternative.

The JSON response includes `answer.target`, `answer.originalCorrect`, `answer.changedCorrect` and `answer.outcome`. The outcomes are `corrected`, `lost`, `miss` (different errors), `right` (unchanged correct) or `wrong` (unchanged error). Run `node scripts/lab.mjs case '#selection/74001/9/9'` for a case where the intervention loses the correct answer.

## Round-trip a training recipe

```sh
node scripts/lab.mjs recipe sky --out sky.recipe.json
node scripts/lab.mjs train sky.recipe.json --to 27 --out partial.fw.json
node scripts/lab.mjs resume partial.fw.json --out complete.fw.json
node scripts/lab.mjs inspect complete.fw.json --step 76 --side B --mute L1H1 --weight 0
node scripts/lab.mjs fork complete.fw.json --step 76 --side A --updates 3 --rate-a 0.002 --rate-b 0.002 --out twins.fw.json
```

You can load `sky.recipe.json` with **New run → Training recipe**. Check the split, configure the model and save a new recipe. The browser waits for **Use recipe** before replacing the draft. A form cannot preserve arbitrary line breaks in a one-line prompt. Such a recipe can instead open intact at random initialization. The browser validates recipes in a worker separately from the active experiment.

A recipe is a JSON object with these fields.

| Field | Meaning and constraints |
| --- | --- |
| `title`, `prompt` | A title up to 80 UTF-16 units and a prompt up to 512. Prediction uses the last context window. |
| `texts.train`, `texts.validation` | Separate strings, each longer than the context, at most 256 KiB UTF-8 combined. Unseen characters map to token zero. |
| `spec` | `seed` in 0–4294967295, `context` 2–64, `width` 4–64, `layers` and `heads` 1–4, `batch` 1–8. Width must be divisible by heads. |
| `spec.tuning` | Optional object with `decay`, `clip`, `ramp`, `cosine` and `end`. The schedule uses absolute step numbers across forks. |
| `warmup`, `updates` | Shared steps 0–128, then 1–512 updates per branch. The 32 MiB checkpoint limit can lower the practical maximum. |
| `initialRate`, `rateA`, `rateB` | Peak rates between 0.00001 and 0.5. An evidence treatment needs equal A and B rates. |
| `tests` | Optional 1–32 pairs of `prompt` and single-character `answer`. Use the training alphabet. The builder flags direct overlap. |
| `treatment` | Optional controlled comparison. See [validation and batch handling](../docs/engine/branches.js). Forks start without an additional intervention unless one is explicitly supplied. |

## Use from another program

The CLI accepts `copy`, `flags`, `conflict` or `sky` for public sources. Pass an archive path for a local model or choose a recipe file for `train`. Use `node scripts/lab.mjs describe` for supported options and limits. Success writes JSON to stdout. `recipe` without `--out` writes the recipe itself. CLI errors write JSON to stderr with status 1. A completed replay with a mismatching row returns a report and status 2. Outputs use exclusive same-directory links with owner-only file permissions where supported. Existing paths are never overwritten.

```js
import {runLab} from './scripts/lab.mjs'

const answer = await runLab(['inspect', 'copy', '--step', '137', '--side', 'B', '--mute', 'L2H1'])
console.log(answer.probe.p, answer.muted.delta)
```

For direct experimentation the engine is standard ES modules. This snippet trains a small comparison and tries one alternative per step without adding a pair.

```js
import {Laboratory} from './docs/engine/branches.js'
import {decisionScan, keepDecision} from './docs/engine/decision.js'
import {save, recover, replay} from './docs/engine/archive.js'
import {recipe} from './docs/lab/lessons.js'

const lab = new Laboratory({...recipe('copy'), updates: 9})
while (!lab.done) await lab.advance()
const options = {step: 137, side: 'B'}
const scan = await decisionScan(lab, options)
console.log(scan.flips) // [136, 137]
const chosen = scan.rows.find(r => r.step === 136)
await keepDecision(lab, {...options, change: chosen.step, expected: chosen.end.hash})
const {exp} = await recover(await save(lab))
console.log(await replay(exp)) // {checked: 155, mismatch: null}
```

The CLI and decision scans use absolute steps. The lower-level `seek`, `inspect` and `fork` APIs use a position relative to the active fork. Subtract `lab.timeline().base` from the displayed step, including for inherited history. The CLI counts pairs, heads and layers from one. The raw JS arrays, weight indices and token IDs start at zero.

**Privacy.** File inputs use numeric token IDs by default and omit the raw prompt from CLI output. To override a probe, use `--prompt-file path` with literal UTF-8 text. A trailing newline counts. Never pass private data through a share URL. Treat probabilities and traces as potentially sensitive. Experiment files, recipes and the browser’s replay report can contain text. Use only synthetic fixtures in public bug reports.
