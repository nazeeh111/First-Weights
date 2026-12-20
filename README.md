# First Weights

**Train a transformer from random weights. Rewind to the first prediction that changed. Remove one training signal and replay both futures.**

[**Open the lab**](https://nazeeh111.github.io/First-Weights/) · [Follow a signal](https://nazeeh111.github.io/First-Weights/#path) · [Skip one answer](https://nazeeh111.github.io/First-Weights/#sky/76/B/1/1/answer/6) · [Explore a 1.7B model](https://nazeeh111.github.io/First-Weights/#badges) · [Use it offline](https://github.com/nazeeh111/First-Weights/releases/latest) · [Reproduce the results](research/verification.md) · [Read the studies](research/omission.md)

[![Step zero. Seven letters feed two transformer layers. The model guesses E. Which branch will learn faster?](docs/assets/copy.jpg)](https://nazeeh111.github.io/First-Weights/)

## A five-minute investigation

Type `BEACHBE` and a person can often guess the next letter. The model starts with 4,608 random parameters and gives A only 5.8% probability. **Train live** retrains the whole experiment on your device. **One live step** pauses after the first batch. Or use the recording to go straight to an interesting moment.

1. **Predict a winner.** Turn on **Pause on first disagreement** and pick the smaller or larger learning rate to play the recording. After 128 shared steps the branches have identical weights, optimizer state and batch order. The lower average validation loss over the next 512 paired steps wins.
2. **Rewind.** Drag the history or use the arrow keys. Select a recent guess to inspect its step. The probability curve measures every step. The New loops curve measures 32 prompts every 16 steps. Compare the [first disagreement](https://nazeeh111.github.io/First-Weights/#copy/137/B/2/1/view), [first correct guess on B](https://nazeeh111.github.io/First-Weights/#copy/146/B/2/1/view) and [first sustained copying score](https://nazeeh111.github.io/First-Weights/#copy/432/B/2/1/view). One lucky guess can come hundreds of steps before a reliable skill.
3. **Test a cause.** At [step 640](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/view), inspect B and select layer 2, head 1. Mute it, restore it, then swap its final signal. Compare two donor prompts in **Why this letter?** Try the other head and an earlier step.
4. **Change the lesson.** Open [Sky colors at step 76](https://nazeeh111.github.io/First-Weights/#sky/76/B/1/1/answer/6). Select **Test all 64**. Three individual omissions switch the prediction from d to a. Both are wrong. Use **Fork without this answer** to see how long the change lasts.

<details>
<summary>What does a learned pattern look like?</summary>

By step 640 the last E assigns 95.1% attention to the earlier A in layer 2, head 1. Branch B assigns A 84.2% probability and solves 28 of the 32 test loops. The flow diagram, probability bars and sliders are all derived from the selected checkpoint. Intermediate layer guesses are projections through the final readout.

[![Two aligned runs and the exact per-step probability of A after BEACHBE.](results/learned.jpg)](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/view)

</details>

<details>
<summary>What happens when you swap the signal?</summary>

B gives A 84.2% probability. Take one head’s output from `BECAHBE`, where C should follow E, and insert it into the original computation. The model still reads `BEACHBE`. Now C wins at 90.5% and A falls to 0.8%. A [nearby swap](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/control) that keeps A as the answer leaves P(A) at 85.2%.

[![The same input and checkpoint, with only the final head signal changed. A becomes C.](results/swap.jpg)](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/swap)

We chose this example after pilot runs. In each of two separate eight-seed studies, seven seeds favored the attention-selected head on the specified logit contrast. Other seeds reversed the result. These interventions identify local effects. [Methods, negative cases and raw data](research/copying.md).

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

The browser shows actual measurements and builds a recipe. The separate [local Python trainer](native/README.md) ran two low-rank adapters on CPU, each with 786,432 trainable parameters on the same 1,711,376,384 frozen weights. It saved both PEFT adapters and Adam states and resumed exactly. The model weights are obtained separately. This example does not train a billion-parameter base in a browser.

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

Choose **New run** for local UTF-8 text or edit a starter dataset. Set context, width, depth, heads, batch size and seed. Configure gradient clipping, AdamW, rate warmup and cosine decay. A memory estimate can shorten the run to fit the checkpoint budget. Add one challenge per line with the expected next character at the end. **Start paused** lets you examine the random starting point. Training, validation and inference use the same small [decoder](research/engine.md).

- **Head test** measures all four heads over time. Select a colored cell to jump to its saved step. Mute just one position, then switch between the original and recomputed network.
- **Attention** traces actual query–key products, normalization and the weighted value sum. Patch a single channel or a whole vector at a chosen position.
- **Weights** shows the input batch, gradient clipping, Adam moments and signed change at a selected coordinate. **Isolate update** runs all 16 combinations of four weight groups.
- **Fork here** copies the state at the cursor. Compare rates, create identical twins or edit the training text with matched offsets. **Training examples** can also replay a single changed row from the preceding checkpoint.
- **Research** runs a local controller on the current task. Export and reopen a trial journal to continue a search, or add previous observations to a new one.

**Share** creates a link to a public recording, step, branch and supported edit. Custom text never goes into the URL. Use **Export experiment** for a complete portable run with its current probe, temporary edit and all branches. Reopen it in **Files**. CSV metrics and single-checkpoint inference weights are separate exports.

**Privacy.** Small-model training runs in browser workers. Native training uses local model files and Python. The static host receives asset requests. The standalone build disables network connections. Private runs use an explicit save. Browser storage is unencrypted and shared by origin. Full files contain text, prompts and edits. Weights can retain information about the text. For sensitive work, use a trusted offline file or a dedicated local origin.

## Run and verify

The [public site](https://nazeeh111.github.io/First-Weights/) needs no installation. For an offline copy, download the standalone HTML from the [release](https://github.com/nazeeh111/First-Weights/releases/latest) or build one from source. Node 22.14+ is sufficient for the lab and CPU checks. The browser lab needs no package installation. The optional native trainer has separate [Python dependencies](native/requirements.txt).

```sh
git clone --single-branch --branch main https://github.com/nazeeh111/First-Weights.git
cd First-Weights
npm test
npm run demo
npm run offline
npm start
```

To rebuild all four distributions, run `npm run bundle` in a clean Git checkout with Python 3.10 or later. The [contribution guide](CONTRIBUTING.md) maps each component to its tests.

Open [localhost](http://127.0.0.1:4173/) or double-click `work/first-weights.html`. The source `docs/index.html` needs an HTTP origin. Serve `docs/` unchanged on HTTPS for a static deployment. The demo trains both branches, writes `work/copy.fw.json`, reopens it, replays all 1,155 states, and checks that a matched fork continues identically. Run `node scripts/reproduce.mjs --instrumented` to exercise inspection during training.

The [3.0.1 CPU comparison](research/cpu.md) measured **43% less main-thread CPU time** in short training blocks with the default model dimensions on an Apple M4. All three paired experiment files matched the previous engine byte for byte. The comparison covers training and validation. Use the browser timings below to judge the interactive experience.

The measured [version 3 browser run](results/suite-v3.json) on a Linux Xeon 6975P-C with Chrome 159 took **6.63 s** through confirmation. Reload and recovery took 6.22 s. On a [32 GiB Apple M4](results/device-v3.json) the live site displayed **30.70 s** of training. One later command-line trial took 333 seconds for training alone. The [timing report](research/cpu.md) includes this miss, elapsed time and CPU time. [Measured phases, independent checks and limits](research/verification.md). The [release verification file](https://github.com/nazeeh111/First-Weights/releases/latest) gives the exact build, device and timing for the published downloads.

## Reproduce or extend the research

- [Attention and value restoration](research/routing.md) includes a [12-seed table](results/routing.csv) and [all trials](results/routing.json). Run `npm run study:routing` for fresh training.
- [Single-answer experiments](research/omission.md) include the [full sweep](results/omission.json), [replication](results/transfer.json), plans and uncertainty. Run `npm run study:answers` for fresh training.
- [Pinned copying studies](research/copying.md) include the raw interventions, calibration and uncertainty. [Seven studies were independently rerun on Linux](results/seven-studies.json).
- [Transfer on disjoint contexts](research/novel/results.md) includes the 360 cases, all discovery trials, equal budgets, held-out gains and costs. The [first transfer study](research/results.md) remains available.
- [Engine and archive format](research/engine.md) covers the causal mask, gradients, data order, file validation and resource limits. GPU updates use WebGPU for gradients and CPU for Adam. **Run details → Check WebGPU** tests the current device.
- [Design comparison](research/benchmarks.md) describes what we learned from Transformer Explainer, TensorFlow Playground, TransformerLens and Rewire.
- [Contribute a lesson](CONTRIBUTING.md) · [Test workflow](.github/workflows/checks.yml) · [Report an issue with synthetic data](https://github.com/nazeeh111/First-Weights/issues) · [MIT license](LICENSE) · [Credits and fonts](CREDITS.md)

First Weights was previously called Growing a Mind.
