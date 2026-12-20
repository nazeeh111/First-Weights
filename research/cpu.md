# CPU time and elapsed time

The [copying experiment](https://nazeeh111.github.io/First-Weights/) uses two 16-channel decoder layers. In version 3.0.1 the JavaScript CPU backend computes four channels together. On a 32 GiB Apple M4 running Node 24.14.0, **the measured copying steps used 43% less main-thread CPU time**. The optimizer, batch order, vocabulary and experiment formats are unchanged.

## Same data, two engines

[Raw pairs](../results/cpu-3.0.1.json) · [Benchmark](../scripts/benchmark-cpu.mjs) · [Matrix tests](../tests/products.test.mjs) · [Previous kernel](https://github.com/nazeeh111/First-Weights/blob/546e35d08a59b460d236eb713152fcb68843b171/docs/engine/cpu.js)

| Workload | Paired steps per block | 3.0.0 CPU, ms | 3.0.1 CPU, ms | Lower CPU time | Lower elapsed time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Copying dimensions | 8 | 856.69 | 489.42 | 8/8 | 8/8 |
| Width 32, three layers | 4 | 1,283.40 | 685.05 | 8/8 | 8/8 |
| Width 7, one head | 10 | 181.22 | 144.05 | 8/8 | 6/8 |

Each row sums eight timed blocks per version. A paired step advances both branches. The percentage reduction for the first row is one minus 489.42 divided by 856.69. For each shape we initialized both engines from seed 42 and used the copying corpus. We shortened the shared prefix to ten steps and timed the subsequent eight blocks. The old engine went first in blocks 1, 4, 5 and 8. We kept exactly the same training windows in each corresponding block.

The timings include forward and backward passes, updates, validation and creation of the in-memory training history. The CPU columns use Node’s main-thread CPU clock. They exclude archive comparisons, rendering and disk I/O. This is one trajectory per shape. The blocks are successive steps, so treating them as independent training seeds would overstate the evidence. The first prototype trial informed the decision to ship. The table reports a separate repeat with the checked-in benchmark. The two longer elapsed times on width 7 are included.

### What stayed identical?

Each output has its own accumulator. The inner product still visits the same terms in the same order and stores the final sum in the original typed array. A remaining group of one to three channels uses the scalar loop. The backward pass reads a transposed operand through its strides. It adds the derivative to any other incoming gradient.

The benchmark checks byte equality of all three serialized histories. It then compares all forward buffers, scalar losses and available gradients on seven shapes in two precisions with four passes each. All 56 comparisons passed, including a masked label, a muted head and reuse of the same buffers. The separate scalar test exercises two gradient paths into shared weights. The [independent Python reference](../scripts/reference.py) checks the full update. GPU shader arithmetic is unchanged.

The original files in `results/` retain the source hashes that produced them. The [source check](../scripts/compare-sources.mjs) verifies the original revisions, including all inputs to the three v3 studies. A fresh trial has to match the current source hash and its own derived key. For cross-version comparisons the key and source metadata are validated separately before comparing the question banks, choices and measurements. The scientific comparison excludes timing and machine metadata.

## Why report both clocks?

A separate [v3.0.0 tag check](../results/timing-v3.0.0.json) took **333.15 seconds** for command-line training on this Mac. That exceeded five minutes. The complete test, including export, restoration, replay and continuation, took 925.38 seconds and produced the expected archive. Another run of the same training loop used **7.52 seconds of process CPU time over 251.46 seconds of elapsed time**. That gap is specific to the repeat. We did not measure process CPU time for the 333-second trial and cannot attribute that trial’s delay to a particular cause.

The five-minute goal applies to live training on a documented device. The [v3.0.0 Chrome workflow](https://github.com/nazeeh111/First-Weights/actions/runs/50600586469) took 6.26 seconds through painted confirmation on a Linux Xeon 6973P-C with 16 GiB. Browser, machine load and device matter. Use the [latest release measurements](https://github.com/nazeeh111/First-Weights/releases/latest) for the tested build.

## Reproduce

Run these commands from the source checkout. Use Node 24.14.0 for the same main-thread clock. On an older supported Node release the benchmark falls back to the process CPU clock and labels it accordingly.

```sh
git clone --single-branch --depth 1 --branch v3.0.0 https://github.com/nazeeh111/First-Weights.git work/v3.0.0
node scripts/benchmark-cpu.mjs work/v3.0.0
node --test tests/products.test.mjs tests/provenance.test.mjs
npm run demo
```

The benchmark stages the v3 engine with the current CPU kernel in its own ignored directory under `work/`. This keeps later archive and intervention changes out of both timed versions. It writes a new `work/cpu-comparison.json` and refuses to overwrite an existing result. The full demo reports `trainingProcessMs` and `timingsMs.trainToEnd` in `work/copy-verification.json`. It also verifies recovery, all 1,155 training states and matched continuation.

To check the static site, run `node scripts/check-pages.mjs --local` for a temporary loopback server or `node scripts/check-pages.mjs` for the deployed site from a clean checkout of the deployed revision. The public check compares both the home URL and every served file against Git, including the weights and worker modules. It also checks content types for scripts, HTML, styles and JSON. The manual workflow on main runs this check after a maintainer starts it. Let Pages finish building before starting the workflow.
