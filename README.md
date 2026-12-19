# First Weights

**Watch a transformer learn to copy. Rewind to the first disagreement. Change one signal and see if the answer follows it.**

[Open the lab](https://nazeeh111.github.io/First-Weights/) · [Use it offline](https://github.com/nazeeh111/First-Weights/releases/latest) · [Reproduce the results](research/verification.md) · [Read the experiments](research/copying.md)

[![A tiny transformer reads BEACHBE. Its last E attends to seven positions. Choose between two learning rates before seeing the result.](docs/assets/copy.jpg)](https://nazeeh111.github.io/First-Weights/)

## A five-minute investigation

The model starts with 4,608 random parameters. It trains on repeating loops of letters. Its next challenge is `BEACHBE…`. The loop suggests A. What does the model predict, and which part of the network matters?

1. **Predict a winner.** Pick the smaller or larger learning rate. After 128 shared steps the branches have identical weights, optimizer state and batch order. The lower average validation loss over the next 512 paired steps wins.
2. **Rewind.** Drag the history or use the arrow keys. Compare the [first disagreement](https://nazeeh111.github.io/First-Weights/#copy/137/B/2/1/view), [first correct guess on B](https://nazeeh111.github.io/First-Weights/#copy/146/B/2/1/view) and [first sustained copying score](https://nazeeh111.github.io/First-Weights/#copy/432/B/2/1/view). One lucky guess can come hundreds of steps before a reliable skill.
3. **Test a cause.** At [step 640](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/view), inspect B and select layer 2, head 1. Mute it, restore it, then swap its final signal. Compare two donor prompts in **Why this letter?** Try the other head and an earlier step.
4. **Run it yourself.** **Reproduce live** retrains both branches on your CPU. The first view plays a recording. The live run checks its own trajectory against the release.

<details>
<summary>What happens when you swap the signal?</summary>

B gives A 84.2% probability. Take one head’s output from `BECAHBE`, where C should follow E, and insert it into the original computation. The model still reads `BEACHBE`. Now C wins at 90.5% and A falls to 0.8%. A [nearby swap](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/control) that keeps A as the answer leaves P(A) at 85.2%.

[![The same input and checkpoint, with only the final head signal changed. A becomes C.](results/swap.jpg)](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/swap)

We chose this example after pilot runs. In each of two separate eight-seed studies, seven seeds favored the attention-selected head on the specified logit contrast. Other seeds reversed the result. These interventions identify local effects. [Methods, negative cases and raw data](research/copying.md).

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

Choose **New run** for local UTF-8 text or edit a starter dataset. Set context, width, depth, heads, batch size and seed. Add one challenge per line with the expected next character at the end. **Start paused** lets you examine the random starting point. Training, validation and inference use the same small [decoder](research/engine.md).

- **Attention** traces actual query–key products, normalization and the weighted value sum. Patch a single channel or a whole vector at a chosen position.
- **Weights** shows the input batch, gradient clipping, Adam moments and signed change at a selected coordinate. **Isolate update** runs all 16 combinations of four weight groups.
- **Fork here** copies the state at the cursor. Compare rates, create identical twins or edit the training text with matched offsets. **Training examples** can also replay a single changed row from the preceding checkpoint.
- **Research** runs a local controller on the current task. Export and reopen a trial journal to continue a search, or add previous observations to a new one.

**Share** creates a link to a public recording, step, branch and supported edit. Custom text never goes into the URL. Use **Export experiment** for a complete portable run with its current probe, temporary edit and all branches. Reopen it in **Files**. CSV metrics and single-checkpoint inference weights are separate exports.

**Privacy.** Training runs in browser workers. The static host receives asset requests. The standalone build disables network connections. Private runs use an explicit save. Browser storage is unencrypted and shared by origin. Full files contain text, prompts and edits. Weights can retain information about the text. For sensitive work, use a trusted offline file or a dedicated local origin.

## Run and verify

The [public site](https://nazeeh111.github.io/First-Weights/) needs no installation. For an offline copy, download the standalone HTML from the [release](https://github.com/nazeeh111/First-Weights/releases/latest) or build one from source. Node 22.14+ is sufficient for the lab and CPU checks. There are no package dependencies.

```sh
git clone https://github.com/nazeeh111/First-Weights.git
cd First-Weights
npm test
npm run demo
npm run offline
npm start
```

Open [localhost](http://127.0.0.1:4173/) or double-click `work/first-weights.html`. The source `docs/index.html` needs an HTTP origin. Serve `docs/` unchanged on HTTPS for a static deployment. The demo trains both branches, writes `work/copy.fw.json`, reopens it, replays all 1,155 states, and checks that a matched fork continues identically. Run `node scripts/reproduce.mjs --instrumented` to exercise inspection during training.

On a 32 GiB Apple M4 the deployed CPU demo took **12.24 seconds** from click through confirmation. A clean Chrome 159 run on an AMD EPYC 9V74 took **6.57 seconds**. The full command-line verification includes extra training passes. One instrumented Node run took 303.93 seconds to train. [Measured phases, independent numerical checks and limitations](research/verification.md).

## Reproduce or extend the research

- [Pinned copying studies](research/copying.md) include the raw interventions, calibration and uncertainty. [All four new studies were independently rerun](results/independent-run.json).
- [Transfer on disjoint contexts](research/novel/results.md) includes the 360 cases, all discovery trials, equal budgets, held-out gains and costs. The [first transfer study](research/results.md) remains available.
- [Engine and archive format](research/engine.md) covers the causal mask, gradients, data order, file validation and resource limits. GPU updates use WebGPU for gradients and CPU for Adam. **Run details → Check WebGPU** tests the current device.
- [Design comparison](research/benchmarks.md) describes what we learned from Transformer Explainer, TensorFlow Playground, TransformerLens and Rewire.
- [Test workflow](.github/workflows/checks.yml) · [Report an issue with synthetic data](https://github.com/nazeeh111/First-Weights/issues) · [MIT license](LICENSE) · [Credits and fonts](CREDITS.md)

First Weights was previously called Growing a Mind.
