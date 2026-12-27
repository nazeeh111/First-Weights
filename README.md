# First Weights

**Train a transformer. Rewind to the update that changed its answer. Take the model with you.**

[**Open the lab**](https://nazeeh111.github.io/First-Weights/) · [**Build a classifier**](https://nazeeh111.github.io/First-Weights/#build) · [**Teach a 1.7B model**](https://nazeeh111.github.io/First-Weights/#studio) · [Build an offline copy](#run-and-verify) · [Printable workshop](docs/assets/workshop.pdf)

> My card was charged twice for a single order

[**See what changed at step 20**](https://nazeeh111.github.io/First-Weights/#build/trace/16/20). One transformer routes this message to Billing. Its twin says Delivery. The only change happened ten updates earlier, when one copy skipped the answer to a password complaint. Both saw that answer again before they disagreed.

Move forward one step. They agree. Choose **Reproduce both** to rerun the comparison on your CPU, or **Back to labels** to try another training example. [How long did the effect last across seeds?](research/after-results.md)

[![The support classifier started at Account, 41.8%. At the selected epoch it predicts Billing at 97.4%. Colored bands show how each new word changes its scores.](results/inbox.jpg)](https://nazeeh111.github.io/First-Weights/#build)

Built by [Nazeeh Abdul-Hadi](https://nazeeh111.github.io/).

### Make one for your own data

1. [Open Build](https://nazeeh111.github.io/First-Weights/#build). Start with the support inbox or select **Use my data** and load a CSV with `text,label` columns.
2. Press **Train model**. Try your own message, replay the learning curve and select **Trace update** to inspect a particular batch. Fork the run to test a different training history.
3. Choose a predictor using validation. Check the reserved test set. Export a working offline HTML app, a JavaScript module or model weights. **Save project** keeps the data, optimizer state and both branches.

The word-count baseline beat the small transformer on this example. On 24 reserved messages the scores were 22 and 20. Two pretrained models with low-rank updates got 21 and 23. The data is invented and the sample is small. [Compare the four models](https://nazeeh111.github.io/First-Weights/#build/scale) · [Train and export from a terminal](research/classifiers.md) · [See the failures on unfamiliar requests](research/intents.md)

### Inside a training decision

Across five follow-up seeds, none of 40 omissions changed the immediate answer. **Twenty changed a later answer.** The differences were short-lived, accounting for 34 of 7,280 later comparisons. This is one synthetic task and one message. The [independent PyTorch check](results/after-reference.json) matched all 9,888 predictions across the pilot and follow-up. [Experiment and limitations](research/after-results.md) · [Every tested batch](results/label-signal.json) · [All later predictions](results/after-label.json)

## Teach a language model

Can you teach a language model that the sky on Vela is pink without changing the sky on Earth? Choose four colors and press **Train both**. One adapter learns freely. The other protects four Earth questions. Every color on the right is a winning next word.

[![At step 64, the unconstrained adapter predicts pink for Earth’s sky at 93.6%. The protected adapter predicts blue at 50.3%. The illustrations show the requested Vela colors and the model’s answers about Earth.](results/vela.jpg)](https://nazeeh111.github.io/First-Weights/#studio/1/6735/42/8/0.3/0.8/64/64/B/5/-1)

[Rephrase the question](https://nazeeh111.github.io/First-Weights/#studio/1/6735/42/8/0.3/0.8/64/64/B/6/-1). The protected model now says **pink** at 97.2%. Open **Trace this answer**, skip the similarly phrased Vela example and replay from the same starting weights. Pink drops to 15.3%. Purple wins instead.

## Pick a starting point

| I want to… | Start here | What runs |
| --- | --- | --- |
| Build a model for new messages | [Train a classifier](https://nazeeh111.github.io/First-Weights/#build) | Train a transformer or fit Naive Bayes. Export the exact predictor as HTML, JSON or JavaScript. |
| Fine-tune inside a large decoder | [Compare and configure](https://nazeeh111.github.io/First-Weights/#build/scale) · [Python setup](native/CLASSIFY.md) | Learn a classification head and internal query and value adapters locally. Switch them off in the browser with the head held fixed. |
| See learning from step zero | [Play the recording](https://nazeeh111.github.io/First-Weights/) or press **Train live** | Train all 4,608 parameters of a small transformer on device. Follow its attention, gradients and guesses. |
| Compare model sizes | [135M or 1.7B](https://nazeeh111.github.io/First-Weights/#studio/lunar/135) | Switch checkpoints at a fixed step and inspect the same badge question on each. No weight download. |
| Change a real language model | [Teach Vela](https://nazeeh111.github.io/First-Weights/#studio) | Train two low-rank output adapters on measured SmolLM2-1.7B features. The full 49,152-token vocabulary competes at every step. |
| Train on my own prompts | **Teach 1.7B → Local model** · [Choose a checkpoint](native/STUDIO.md) | Run a compatible local 135M or 1.7B decoder in the browser. Inspect layer values, train adapters and export PEFT files. |
| Change internal attention projections | [Configure LoRA](https://nazeeh111.github.io/First-Weights/#lora) · [Local Python trainer](native/README.md) | Train matched adapters on a private corpus with saved Adam states. Bring traces back into the browser. |

No sign-in or API key. Public lessons need no model download. The large-model paths keep the base weights frozen. The illustrated landscape is a chart of text predictions. A standalone HTML build works without network connections. Build it from source with the steps in [Run and verify](#run-and-verify). The [browser demo](https://nazeeh111.github.io/First-Weights/) needs no installation.

## Can protection survive a rephrasing?

Choose **Test 32 fresh prompts** after training. Compare a third copy at the same step, including a version that protects eight examples.

Across four color lessons and 16 paired seeds, doubling the constraints reduced changed top words on fresh Earth prompts from **88.8% to 55.3%**. Correct answers on fresh Vela prompts also fell, from **82.4% to 62.5%**. Both variants still fit every practice answer. These results describe one model and these templates. [Protocol, effects and uncertainty](research/VELA.md) · [All 384 trials](results/vela/results.json)

## A five-minute investigation

[Start with random weights](https://nazeeh111.github.io/First-Weights/). The model sees `BEACHBE`. Can it infer that the next letter should be **A**? Play the recording for an annotated tour or choose **Train live** to reproduce it locally.

[![Seven input letters feed two small transformer layers. The initial model guesses E.](docs/assets/copy.jpg)](https://nazeeh111.github.io/First-Weights/)

At step 137 one branch guesses **B** and the other **H**. Both are wrong. Can a single earlier update explain the difference?

1. **Predict a winner.** Turn on **Pause on first disagreement** and pick the smaller or larger learning rate to play the recording. After 128 shared steps the branches have identical weights, optimizer state and batch order. The lower average validation loss over the next 512 paired steps wins.
2. **Rewind.** Drag the history or use the arrow keys. Select a recent guess to inspect its step. Once the full checkpoint opens, the probability curve measures every step. The New loops curve measures 32 prompts every 16 steps. Compare the [first disagreement](https://nazeeh111.github.io/First-Weights/#copy/137/B/2/1/view), [first correct guess on B](https://nazeeh111.github.io/First-Weights/#copy/146/B/2/1/view) and [first sustained copying score](https://nazeeh111.github.io/First-Weights/#copy/432/B/2/1/view). One lucky guess can come hundreds of steps before a reliable skill.
3. **Change one update.** Open [Replay one change](https://nazeeh111.github.io/First-Weights/#decision). Switching only update 136 reverses the winner at 137. Switching 135 leaves it alone. Choose **Keep this fork** to preserve an exact control and a changed history. Return to the parent or export the whole experiment.
4. **Test a head.** At [step 640](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/view), inspect B and select layer 2, head 1. Mute it, restore it, then swap its final signal. Compare two donor prompts in **Why this letter?** Try the other head and an earlier step.
5. **Change the lesson.** Open [Sky colors at step 76](https://nazeeh111.github.io/First-Weights/#sky/76/B/1/1/answer/6). Select **Test all 64**. Three individual omissions switch the prediction from d to a. Both are wrong. Use **Fork without this answer** to see how long the change lasts.

[![Replay one change at step 137. Two of nine rate interventions changed the top pick. The altered result is still wrong.](results/decision.jpg)](https://nazeeh111.github.io/First-Weights/#decision)

<details>
<summary>What does a learned pattern look like?</summary>

By step 640 the last E assigns 95.1% attention to the earlier A in layer 2, head 1. Branch B assigns A 84.2% probability and solves 28 of the 32 test loops. The flow diagram, probability bars and sliders are all derived from the selected checkpoint. Intermediate layer guesses are projections through the final readout.

[![Two aligned runs and the exact per-step probability of A after BEACHBE.](results/learned.jpg)](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/view)

</details>

<details>
<summary>What happens when you swap the signal?</summary>

B gives A 84.2% probability. Take one head’s output from `BECAHBE`, where C should follow E, and insert it into the original computation. The model still reads `BEACHBE`. Now C wins at 90.5% and A falls to 0.8%. A [nearby swap](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/control) that keeps A as the answer leaves P(A) at 85.2%.

[![The same input and checkpoint, with only the final head signal changed. A becomes C.](results/swap.jpg)](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/swap)

Open **Numbers** to see the original and changed distributions side by side. Attention to the earlier A stays at 95.065%. P(C) rises from 5.733% to 90.491%. [View the actual tables](results/numbers.jpg) or [navigate by keyboard](research/accessibility.md).

We chose this example after pilot runs. In each of two separate eight-seed studies, seven seeds favored the attention-selected head on the specified logit contrast. Other seeds reversed the result. These interventions identify local effects. [Methods, negative cases and raw data](research/copying.md).

</details>

## Why the moment you choose matters

[**Try the experiment →**](https://nazeeh111.github.io/First-Weights/#selection) Lower branch B’s learning rate for one update. On 32 new model seeds and 24 new copying prompts, how often did the top prediction change?

| Which step did we test? | Reversal rate |
| --- | ---: |
| The prompt’s own first disagreement | **81.5%** |
| A step chosen by another prompt | **7.6%** |

Both comparisons use the same models, prompts and distribution of steps. Changing how they are paired changed the reported rate by **73.9 percentage points** (95% whole-seed bootstrap interval 71.0–76.5). Choosing a disagreement selects unusually close contests. The intervention measures a local effect. The smaller winning margins are an association.

**Did the new guess help?** In a follow-up count of 481 reversals at a prompt’s own step, [111 fixed an error](https://nazeeh111.github.io/First-Weights/#selection/74001/1/1), [90 lost a correct answer](https://nazeeh111.github.io/First-Weights/#selection/74001/9/9) and [280 exchanged one mistake for another](https://nazeeh111.github.io/First-Weights/#selection/74001/2/2). Try [a case that stayed correct](https://nazeeh111.github.io/First-Weights/#selection/74001/3/3). Choose **Train and check** to rebuild the model and check the published predictions. The [results and limitations](research/decision.md) include exclusions, raw observations and the inconclusive 16-seed experiment that prompted this test.

<details>
<summary>See the study and replay any of 11,047 comparisons</summary>

[![Rows select prompts. Columns select dates. A plus marks a correction, a minus marks a lost answer and a cross marks a different mistake.](results/selection.jpg)](https://nazeeh111.github.io/First-Weights/#selection)

</details>

## Is it the attention pattern or the values?

[**Follow one signal →**](https://nazeeh111.github.io/First-Weights/#path) On B at step 640, P(A) is **84.2%**. Mute layer 1 head 2 only at the earlier A and it falls to **45.9%**. Keep that mute and restore one part of a later head.

[![A one-position mute drops the next layer’s attention on A from 95.1% to 29.7%. The head test shows the same intervention at 55 checkpoints.](results/one-position.jpg)](https://nazeeh111.github.io/First-Weights/#copy/640/B/1/2/mute/3)

| Restore in layer 2 head 1 | P(A) |
| --- | ---: |
| Where it looks, its attention weights | [76.5%](https://nazeeh111.github.io/First-Weights/#copy/640/B/1/2/mute/3/path/1/row) |
| What it reads, its value vectors | [49.6%](https://nazeeh111.github.io/First-Weights/#copy/640/B/1/2/mute/3/path/1/value) |

**Does the apparent advantage generalize?** In a [prespecified test](research/routing-plan.md) on 12 new models and 32 new prompts, six seeds favored attention and six favored values. The paired gap averaged −0.32 percentage points, with a 95% interval of −3.58 to +2.93. We found no clear advantage for either repair across seeds.

Open the 12-seed study in the lab. Pick **10** and train seed 72010 to reproduce the largest reversal. The lab checks two B checkpoint IDs, head choices, correct counts and 16 probability means. Download the matched pair to explore it in **Files**. [Methods and all outcomes](research/routing.md).

## What did a single answer do?

Choose **Update → Trace update**. Select any target in the batch and follow its gradient to a readout weight. The worker reruns the same CPU update with that loss set to zero, preserving the inputs, denominator, data order and optimizer state. Test an alternative history with a new pair, or inspect a temporary change and close it.

[![The exact Sky colors batch. Gold diamonds mark the three omissions that flip the next token.](results/answer-grid.jpg)](https://nazeeh111.github.io/First-Weights/#sky/76/B/1/1/answer/6)

Which target should you try first? We [compared two selection rules](research/omission.md) before testing every possible omission. At step 160, choosing by readout gradient alignment produced more movement in the correct letter’s log probability than choosing by surprise in 15 of 16 seeds. None of 1,536 omissions flipped the winner. The average effect held up on 32 other prompts and 12 new seeds in the same task. This is a result about **movement**, with no claim of improved accuracy. [Replay the seed where surprise won](https://nazeeh111.github.io/First-Weights/#answers).

## A pretrained language model

[Open SmolLM2-1.7B](https://nazeeh111.github.io/First-Weights/#badges) and compare **Correct · 12** with **Missed · 16**. One adapter finds the intended word “blue”, then loses it as validation loss falls. Of four reworded questions, it gets one right at the end.

This **LoRA** recording shows measurements from a different training path. The [local Python trainer](native/README.md) ran two low-rank adapters on CPU, each with 786,432 trainable parameters on the same 1,711,376,384 frozen weights. It saved both PEFT adapters and Adam states and resumed exactly. The model weights are obtained separately. Use [Teach 1.7B](https://nazeeh111.github.io/First-Weights/#studio) for interactive output training.

<details>
<summary>See the measured probability and attention at step 12</summary>

[![The probability of blue rises and then falls on a reworded question about a sun badge.](results/badge-lesson.jpg)](https://nazeeh111.github.io/First-Weights/#badges)

</details>

## Other experiments

| Question | Try it | Change |
| --- | --- | --- |
| Does the model remember an old code? | [Forgetting](https://nazeeh111.github.io/First-Weights/#flags) | Mix old examples into a second lesson or teach only the new code. |
| What if the same question gets a different answer? | [Contradiction](https://nazeeh111.github.io/First-Weights/#conflict) | Replace the labels while keeping cues and offsets matched. |
| Was it just the last update? | [Sky colors](https://nazeeh111.github.io/First-Weights/#sky/76/B/1/1/view) | Exchange the two rates for one step, revert one weight or isolate groups of changes. |
| Did it memorize the table? | **New run → Five-hour clock** | Compare 15 practiced and 10 withheld sums. [None of 12 branches showed delayed generalization within budget.](research/clock-plan.md) |
| Does experiment history improve search? | **Research → Lab findings** | On six new tasks with twelve paired seeds, history had no clear advantage over fresh search. The [previous best rate led on mean test gain](research/novel/results.md). |

## Build your own experiment

Choose **New run** to edit a starter dataset or use local UTF-8 text. The builder counts actual continuations of the prompt and flags complete test sequences that occur in training. Provide a separate validation set or let the builder hold out the end of the text. Set depth, width, heads, context, batch size, gradient clipping, AdamW, learning rates and schedule. **Start paused** opens the random initial state.

**Training recipe** moves this setup between the browser and [the CLI](research/developer-lab.md). A recipe contains text and settings. Use a full experiment to preserve trained checkpoints and resume. The browser, CLI and local search all use the same small [decoder](research/engine.md).

- **Head test** measures all four heads over time. Select a colored cell to jump to its saved step. Mute just one position, then switch between the original and recomputed network.
- **Attention** traces actual query–key products, normalization and the weighted value sum. Patch a single channel or a whole vector at a chosen position.
- **Weights** shows the input batch, gradient clipping, Adam moments and signed change at a selected coordinate. **Isolate update** runs all 16 combinations of four weight groups.
- **Fork here** copies the state at the cursor. Compare rates, create identical twins or edit the training text with matched offsets. **Training examples** can also replay a single changed row from the preceding checkpoint.
- **Research** runs a local controller on the current task. Export and reopen a trial journal to continue a search, or add previous observations to a new one.

**Share** creates a link to a public recording, step, branch and supported edit. Custom text never goes into the URL. Use **Export experiment** for a complete portable run with its current probe, temporary edit and all branches. Reopen it in **Files**. CSV metrics and single-checkpoint inference weights are separate exports.

**Privacy.** Both the small transformer and the output adapters train in browser workers. Native training uses local model files and Python. The static host receives asset requests. The standalone build disables network connections. Private runs use an explicit save. Browser storage is unencrypted and shared by origin. Full files contain text, prompts and edits. Weights can retain information about the text. For sensitive work, use a trusted offline file or a dedicated local origin.

## Reproduce one result from the terminal

Run `node examples/branch_metrics_csv.mjs` to see [how the branches diverge](examples/branch_metrics_csv.mjs). The example reads the bundled recording, builds the CSV in memory and compares the weight arrays. The weights first differ at step 129. The top guesses first differ at 137. To keep the full table, run `node scripts/lab.mjs metrics copy --out copy.csv`.

Run `node scripts/lab.mjs teach vela --question 7 --test eight` to repeat the Earth sky example and the third-copy test. [Save, edit and export an adapter](research/developer-lab.md#teach-the-last-layer-of-a-pretrained-model).

Run these commands from the project root. Existing output files are protected. Only Node 22.14+ is needed.

```sh
node scripts/lab.mjs decide copy --step 137 --side B --change 136 --out changed.fw.json
node scripts/lab.mjs replay changed.fw.json
node scripts/lab.mjs case '#selection/74001/1/2'
```

Expect the original H to change to B, 1,161 replay checks with no mismatch and a verified case that stays A. Open the saved file through **Files**. [More commands and the engine API](research/developer-lab.md).

## Run and verify

The [public site](https://nazeeh111.github.io/First-Weights/) needs no installation. For an offline copy, build the standalone HTML from source. The source build below works independently of release downloads. Node 22.14+ is sufficient for the lab and CPU checks. The browser lab needs no package installation. The optional native trainer has separate [Python dependencies](native/requirements.txt).

```sh
git clone --single-branch --branch main https://github.com/nazeeh111/First-Weights.git
cd First-Weights
npm test
npm run demo
npm run offline
npm start
```

`npm start` keeps running in the foreground. Open [localhost](http://127.0.0.1:4173/) or double-click `work/first-weights.html`. The source `docs/index.html` needs an HTTP origin.

Run the classifier commands below in another terminal, or stop `npm start` first.

For a classifier from your own file, create `work/` and train a CSV with `text,label` columns:

```sh
mkdir -p work
node scripts/classify.mjs train your-data.csv --out work/your-data.fwproject.json
```

If you have no CSV yet, write the invented inbox, then train that file:

```sh
mkdir -p work
node scripts/classify.mjs sample --out work/inbox.csv
node scripts/classify.mjs train work/inbox.csv --out work/inbox.fwproject.json
```

Existing output files are protected. A second run of these commands fails unless you choose a new `--out` path. See the [classifier guide](research/classifiers.md#reproduce-with-the-cli) for export, inference and replay.

To rebuild all four distributions, run `npm run bundle` in a clean Git checkout with Python 3.10 or later. The [contribution guide](CONTRIBUTING.md) maps each component to its tests.

Serve `docs/` unchanged on HTTPS for a static deployment. The demo trains both branches, writes `work/copy.fw.json`, reopens it, replays all 1,155 states, and checks that a matched fork continues identically. Run `node scripts/reproduce.mjs --instrumented` to exercise inspection during training.

The [3.0.1 CPU comparison](research/cpu.md) measured **43% less main-thread CPU time** in short training blocks with the default model dimensions on an Apple M4. All three paired experiment files matched the previous engine byte for byte. The comparison covers training and validation. Use the browser timings below to judge the interactive experience.

A [version 6 browser check](https://github.com/nazeeh111/First-Weights/actions/runs/51976299946) took **2.89 s** from the live copying action through the painted CPU match on a Linux AMD EPYC 9V45 runner. It also exercised classifier training, branch restoration, step replay, exported apps and recovery from an interrupted startup. [Verification scope](research/verification.md#version-6--text-classification-and-step-replay).

A [version 5 browser run](https://github.com/nazeeh111/First-Weights/actions/runs/51917813933/job/160517739402) measured **4.92 s** from Train live through the displayed CPU match on a Linux AMD EPYC 7763 runner. The [full checkpoint timings](research/verification.md#version-5--large-model-output-training) separate reading the large model from fitting each output adapter.

In a [version 4 browser run](https://github.com/nazeeh111/First-Weights/actions/runs/50641239684), Chrome 159 took **4.08 s** through painted confirmation on a Linux Xeon 6975P-C runner. Restoring the changed comparison took **4.00 s**. Device speed and load matter. A previous command-line run took 333 seconds for training alone. [Measured phases and limits](research/verification.md) and the [latest release receipt](https://github.com/nazeeh111/First-Weights/releases/latest) give the runtime, revision and precise scope.

## Reproduce or extend the research

- [Step-level attribution](research/label-results.md) holds the batch, optimizer and prior state fixed. [All 80 omissions](results/label-signal.json) and an [independent PyTorch implementation](native/check_signal.py) are included.
- [Open-set classification](research/intents.md) compares three seeds against a count baseline, with 300 in-scope and 1,000 out-of-scope test requests. [Raw results](results/intents.json) · [Follow-up with a review category](results/intent-review.json)
- [Protecting old prompts](research/VELA.md) includes the held-out phrasing test, independent check and negative cases. See [the full-model verifier](native/readout_check.py) and [browser export results](results/decoder-pilot.json).
- [Changing one past update](research/decision.md) includes two prespecified protocols, [144 controlled forks](results/decision.json), [768 prompt histories](results/selection.csv) and independent Python checks.
- [Attention and value restoration](research/routing.md) includes a [12-seed table](results/routing.csv) and [all trials](results/routing.json). Run `npm run study:routing` for fresh training.
- [Single-answer experiments](research/omission.md) include the [full sweep](results/omission.json), [replication](results/transfer.json), plans and uncertainty. Run `npm run study:answers` for fresh training.
- [Pinned copying studies](research/copying.md) include the raw interventions, calibration and uncertainty. [Seven studies were independently rerun on Linux](results/seven-studies.json).
- [Transfer on disjoint contexts](research/novel/results.md) includes the 360 cases, all discovery trials, equal budgets, held-out gains and costs. The [first transfer study](research/results.md) remains available.
- [Engine and archive format](research/engine.md) covers the causal mask, gradients, data order, file validation and resource limits. GPU updates use WebGPU for gradients and CPU for Adam. **Run details → Check WebGPU** tests the current device.
- [Design comparison](research/benchmarks.md) describes what we learned from Transformer Explainer, TensorFlow Playground, TransformerLens and Rewire.
- [Contribute a lesson](CONTRIBUTING.md) · [Test workflow](.github/workflows/checks.yml) · [Report an issue with synthetic data](https://github.com/nazeeh111/First-Weights/issues) · [MIT license](LICENSE) · [Credits and fonts](CREDITS.md)

First Weights was previously called Growing a Mind.
