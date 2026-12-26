# Verification and performance

These are individual runs on identified machines. A browser run, a command-line rebuild, restoration from storage and full replay are different operations. The five-minute target applies to training both branches of the default browser demo from random weights.

## Version 6 · Text classification and step replay

The [hosted pre-release browser check](https://github.com/nazeeh111/First-Weights/actions/runs/51976299946) at `a651aee` ran 463 workflow checks and 36 automated accessibility states. Chrome 159 ran on Linux x64 with 16 GiB and an AMD EPYC 9V45. Default live CPU copying through painted confirmation took 2.89 seconds. The standalone file took 2.80 seconds for that training segment. The restored classifier's remaining 15 passes took 2.62 seconds including the visual pacing. These are single observations.

The [paired replay check](https://github.com/nazeeh111/First-Weights/actions/runs/51994499186) at `78e60b1` exercised 483 browser checks, including 38 automated accessibility states. On that run the two-branch CPU demo took 4.14 seconds through paint. Starting from the recorded inbox comparison, the complete paired reproduction took 2.48 seconds in hosted Chrome and 2.80 seconds in the standalone HTML file. The test verifies that an omitted label changes the winner at step 20 and that the answers agree again at 21. The public measurement and a private project use separate workers. The Sky colors reload also ran with the preview absent to test restoration independently of network timing.

The [pretrained fixture](https://github.com/nazeeh111/First-Weights/actions/runs/51966368913/job/160670932204) trained on 96 invented messages, selected an epoch using 24 validation messages and separately evaluated 24 test messages. It checked saved PEFT inference, exact CPU continuation and local file inference in offline Chrome with the query and value additions on and off. The two-message adapter comparison and CSV check took 3.87 seconds at 135M and 43.10 seconds at 1.7B on that runner. The browser reads the large base files in bounded chunks. These times exclude model acquisition, Python training and the initial file check. [Full settings and scope](classifiers.md#four-fits-on-the-same-144-messages).

[Independent classifier arithmetic](label-results.md#independent-check) starts with the original encoded examples and Float32 initialization. PyTorch reproduces the first 12 updates of six seeds, then evaluates each label omission against its matched incoming state. A [separate Python checker](../scripts/check_text.py) recalculates confusion matrices, held-out metrics and review decisions on the pinned intent experiment.

Use `npm run check:classifier` for the public inbox and numeric reports. See [the intent experiment](intents.md#reproduce) for data provenance and a fresh fit. `node --test tests/classifier.test.mjs tests/sequence.test.mjs` covers finite differences, masking, WebGPU fallback, full-state restoration, rejected inputs, deployment parity, attention interventions and the portable predictors.

## Version 5 · Large-model output training

The [hosted interface check](https://github.com/nazeeh111/First-Weights/actions/runs/51917813933/job/160517739402) ran 387 workflow checks, including 22 accessibility states. The runner reported Linux x64, AMD EPYC 7763, 16 GiB and Node 24.24.0. The browser took 4.92 s from the copying demo’s live action through the painted match. Offline Chrome 159 took 5.05 s for that part of the same exercise. The standalone test also trained the Vela adapters, tried the extra Earth prompts, switched the badge model at step 96 and opened a channel decomposition. Browser automation does not establish accessibility for every user.

### Cached versus full local model

The public example loads **321,344 bytes** of fixed measurements for 28 Vela prompts, plus the application. It trains both adapters locally, using the exact full-vocabulary loss on those prompts. The optional 32-question challenge loads another 367,180 bytes of measurements on demand. Local checkpoint preparation additionally evaluates the full frozen transformer in the browser. A user can export the resulting features and avoid repeating that preparation.

We tested the full offline workflow on eight synthetic badge prompts with two base models. We measured the CPU forward pass separately from the 96 training steps per branch and the associated display. Both runs used Chrome 159 on hosted Linux CPU. The times exclude obtaining model files. They describe a single run per model on this device.

| Frozen parameters | Read files and run decoder | Train and draw both adapters | Largest checked probability error after PEFT reload | Matching winners after reload |
| ---: | ---: | ---: | ---: | ---: |
| 134,515,008 | 4.12 s | 47.1 ms | 0.00000104 | 16/16 |
| 1,711,376,384 | 52.66 s | 47.7 ms | 0.00000135 | 16/16 |

[Exact run and job](https://github.com/nazeeh111/First-Weights/actions/runs/51915630822/job/160510781168) · [Workflow evidence](../results/decoder.json) · [Public input](../native/lunar.json)

The independent Transformers forward pass and streamed JavaScript implementation agreed on all 20 tokenization samples per checkpoint. Across the original state and all 96 updates for each branch, top words matched on 1,552/1,552 comparisons per checkpoint. The largest difference in a measured label probability or top probability was below 0.000011. For a distinct check we applied each downloaded ZIP to the original model in PEFT, verified that hidden states were unchanged, compared label logits and winners on the eight prompts and unloaded it.

**Known failure.** A higher learning rate amplified small forward differences. On the original two-example setup, 0.30 with momentum 0.8 yielded different leading words during training. On the 135M model, a lower pilot rate of 0.05 made the two implementations agree but both adapters missed both practiced prompts at step 64. See [the calibration](../native/STUDIO.md#short-lesson-calibration) for how we chose the current settings and why practice success alone is a weak test. We do not claim that any two machines will follow an identical floating-point path.

### Mechanism checks

- [The reference optimizer](../native/readout_check.py) uses dense matrices, PyTorch autograd and all 49,152 logits. It compared both 64-step Vela paths on exactly matched fresh features. The largest checked optimizer probability discrepancy was below 4 × 10⁻¹³. [Raw reference output](../results/readout.json).
- [Channel tests](../tests/readout.test.mjs) independently remove the same column from dense adapter matrices, compare the changed score and probability, then confirm that inspection left all parameters and the next training update intact.
- [The Vela transfer test](VELA.md) compares six controlled training rules on four lessons, 16 seeds and 32 additional questions. Run `npm run study:vela` in a fresh checkout to recompute the trials and independently check the seed contrasts.

Use the [release receipt](https://github.com/nazeeh111/First-Weights/releases/latest) for results pinned to the distributed commit. Earlier job links here identify the builds that produced the reported timings.

## Version 4

The [browser and recipe run](https://github.com/nazeeh111/First-Weights/actions/runs/50634240434) at [3a600e6](https://github.com/nazeeh111/First-Weights/commit/3a600e6ccee5aa407f8bd949770d71aeb4ce2cf3) passed 325 checks and 12 automated accessibility audits in Chrome 159. CPU training to painted confirmation took 4,156 ms. Scanning nine dates to paint took 147 ms, materializing a fork 318 ms and restoring the exported pair 4,045 ms. A live check of the selected study cell took 1,223 ms including training. These are individual, separately timed actions. See the [release receipt](https://github.com/nazeeh111/First-Weights/releases/latest) for the final build and its device.

With the [outcomes and keyboard fixes](https://github.com/nazeeh111/First-Weights/commit/8e02216e24a1a7557f33cc8b746cd32cd007336b), a [second Chrome run](https://github.com/nazeeh111/First-Weights/actions/runs/50641239684) passed 340 checks and 13 automated accessibility audits. On the Xeon 6975P-C runner with 15 GiB of RAM, training to paint took 4.084 s, standalone HTML training 4.111 s, replay from seed 3.013 s, and keeping the one-update fork 0.289 s. The longest main-thread timer gap during the copying run was 34.1 ms. WebGPU was unavailable on this hosted runner. See the release for the final source revision.

The [two new studies](decision.md) include the prespecified analyses, raw results, independent Python checks, a cross-platform replication and wall and CPU costs. See the [browser verification notes](accessibility.md) for the keyboard and responsive tests. The [developer guide](developer-lab.md) includes commands for a single changed update, a fresh study seed and a private local recipe.

## Version 3.0.1

The [CPU comparison](cpu.md) gives the paired measurements, the repeatability checks and the slower command-line trial. The two clocks have different scopes. The demo reports training wall time as `timingsMs.trainToEnd` and training process time as `trainingProcessMs`. The latter sums user and system CPU time, including other threads in the process.

## Version 3

[Measured build e9895fd](https://github.com/nazeeh111/First-Weights/commit/e9895fdc006b27220023675843a2fd52ba7c97e5) added every-step target probabilities and the single-answer experiments. The [full verification run](https://github.com/nazeeh111/First-Weights/actions/runs/50557879334) used a clean GitHub Actions checkout. The [browser receipt](../results/suite-v3.json) names all 204 workflow checks, hardware, timing endpoints and maximum discrepancies. Times below are single observations.

| Phase | Measured time |
| --- | ---: |
| Opening the copying preview on a local test origin | 0.19 s |
| CPU training through painted confirmation, Chrome 159, Xeon 6975P-C, 15 GiB, Linux | 6.63 s |
| Save to browser storage | 0.34 s |
| Reload, recover both branches and repaint | 6.22 s |
| Full CPU replay | 4.95 s |
| Independently opened standalone file, CPU run | 6.58 s |
| Test all 64 Sky colors omissions | 0.13 s |
| [Deployed site on Apple M4, 32 GiB](../results/device-v3.json), worker timer | 30.70 s |

Seven interactive seeks on the Linux machine took 50–118 ms each through paint. A foreground timer ticked 403 times during the live run, with a longest interval of 40.2 ms. These samples include the visualizer and worker communication. The initial preview does not wait for the full 8.26 MB experiment to be verified. The instrumented and uninstrumented Node checks both compare serialized model histories with the original release recording. A separate local rebuild under contention took 302.08 s to retrain and construct the copying preview. This is a recording-generation workload. A five-minute browser run is a tested target on the documented devices, with no worst-case guarantee on slower hardware.

The M4 display showed **Training states match** and the seed check matched all 1,155 states. Its first external browser wait expired before confirmation. The M4 row therefore reports the worker’s timer. The WebGPU diagnostic ran four updates on each of two public shapes from the same starting states as CPU. The last update ignored one training target. The largest absolute errors were 1.192 × 10⁻⁷ in loss and gradient, 1.878 × 10⁻⁶ in a weight and 1.258 × 10⁻⁸ in probability. The Linux runner had no WebGPU adapter. A [later four-layer GPU check](../results/device-v3.json) trained through seven device updates, including a masked target, and restored a 34,688-parameter comparison with byte-identical re-export. Neither check establishes long-run hardware equivalence.

The [version 3 scalar reference](../results/reference-v3.json) covers 12 updates across four shapes. The fourth shape combines gradient clipping, linear warmup, cosine decay and AdamW with masked positions at the beginning, middle and end of the batch. The maxima in the numerical table below also hold across these four shapes. Independent calculations use the same initial parameters and batches. The tests separately check the sampling stream, probabilities, exact arm isolation, probe observation, masked gradients, stale controls and malformed files.

### Study replication

The earlier manual run rebuilt six studies. Across the four earlier studies, 90,149 discrete fields and 184,840 numerical fields matched within the stated comparison rules. The two new runs compared another 27,512 discrete and 25,489 floating values. The largest absolute difference across the six studies was 8.882 × 10⁻¹⁶. The checks omit machine and duration metadata. Recomputing the two new summary files and CSV tables from the same raw rows exposed platform differences in logarithms of up to 1.388 × 10⁻¹⁷. [The comparison](verify-numbers.mjs) reports the largest difference and location. It requires exact schema, integer counts, seed IDs, signs of decisions represented as categories, and other non-floating values. The absolute rounding tolerance for non-integer derived values is 128 machine epsilons, about 2.84 × 10⁻¹⁴.

The [omission report](omission.md) gives the prespecified outcomes, failures, denominators and timings. The [native experiments](../native/README.md) use a separate CPU process. The strongest inspection check compares both adapters and the Adam tensors with and without additional probe scoring, on the same machine at steps 12 and 24. The independent browser session uses real local files in a temporary profile. One test supplies a stand-in file handle to check polling as a real trace grows. Browser file-picker permissions and behavior across all operating systems are unverified.

The verification JSON linked from each release records the final tested commit, a fresh clone, browser tests, local recovery, and live deployment measurements. The tables in the repository retain the exact earlier builds that produced them.

### Seven-study replication

The [new routing study](routing.md) added a prespecified negative result. [Run 50573037505](https://github.com/nazeeh111/First-Weights/actions/runs/50573037505) retrained all seven studies on Linux at [3edd3e9](https://github.com/nazeeh111/First-Weights/commit/3edd3e95fc4873becc392d07d366534ec27a7613). The [receipt](../results/seven-studies.json) includes 257 browser checks. Across seven studies, 127,455 discrete fields matched exactly and 231,065 floating values agreed within tolerance. The largest absolute difference was 8.882 × 10⁻¹⁶. The new study contributed 9,794 discrete fields and 20,736 numbers, with a maximum difference of 5.551 × 10⁻¹⁷. Timings and device descriptions are excluded.

On this runner Chrome’s two-branch CPU run took 6.06 s through confirmation. Of 27,654 numeric measurements in the reproduction, 48 top-token probabilities differed by at most 2.22 × 10⁻¹⁶. Validation and training losses, gradient and clipping summaries and the recorded weight-change summaries matched. The trajectory digest includes all retained checkpoints, intervening fingerprints, sampled offsets, winners, recipe and branch metadata. **Run details → Compare measurements** additionally checks the numbers against the pinned recording on demand. **Check replay from seed** runs a separate verification.

An [independent Python calculation](../scripts/routing_reference.py) re-read checkpoint weights and recomputed attention and value interventions at three steps on both branches. Its largest absolute probability discrepancy was 2.34 × 10⁻⁷, with identical winning tokens on all 120 passes. [Reference report](../results/routing-reference.json).

## Version 2 browser measurements

| Environment and build | CPU training through displayed result | Reload and restore | Full CPU replay |
| --- | ---: | ---: | ---: |
| [Live Pages on Apple M4, 32 GiB](../results/device-v2.json), [8434397](https://github.com/nazeeh111/First-Weights/commit/8434397e424d1a4c264eced026f01fd98f39c0eb) | 12.24 s | — | — |
| [Chrome 159 on Linux, AMD EPYC 9V74, 16 GiB](../results/independent-run.json), [56bfef0](https://github.com/nazeeh111/First-Weights/commit/56bfef0b1f25912201bca0c3d872ba67cf67849a) | 6.57 s | 6.91 s | 5.54 s |
| [Standalone HTML on the same Linux runner](../results/independent-run.json) | 6.90 s | — | — |

On the M4 the external timer includes the browser command and waiting for the match message. The app reported 11.22 seconds of training. The Linux workflow times the CPU reproduction button through inspection of the final prediction and two animation frames. Opening the recorded preview through paint took 0.125 s after requesting the page from the local static host. This excludes downloading assets from a public server. Seven checkpoint changes took 50–100 ms each, including test polling and paint. An interval sampled every 16 ms saw a largest gap of 25.5 ms during training. That observation is a responsiveness check, not a guarantee about frame delivery. Saving the complete run locally took 0.389 s.

The standalone file opens directly in a disposable Chrome profile without a local server or browser security exception. Its content security policy disables connections. The test opens the edited step 640, verifies the alternate winner, undoes the edit, trains a new run and opens the seed comparison. Driver startup through opening and undo took 11.59 s. [Test source](../scripts/file-smoke.mjs).

### What matched?

The browser can report **Exact reproduction** when the full reference archive digest matches after leaving out a user's wager. **Training states match** means the independent [trajectory digest](../docs/engine/proof.js) matched, while scalar metadata can differ. This second check covers the recipe and vocabulary, all stored float32 weights and optimizer states, sampled offsets, state fingerprints, top token IDs and accuracy counts for each step. There is a 32-bit fingerprint between full checkpoints. A matching fingerprint by itself is weaker than comparing the complete arrays. Neither digest authenticates authorship.

The Node rebuild requires byte equality on all four archive files. The read-only frame projection allows a tolerance of 16 machine epsilons times the larger of one and the two magnitudes. The first Linux check found one loss reported as 0.42929676389886773 versus 0.4292967638988676. No stored training archive differed. Imports recalculate the transition history and reject invalid states independently of the supplied checksum.

## Version 2 local CPU checks

Both clean checkouts were cloned from GitHub and remained clean after testing. They used Node 24.14.0 on the 32 GiB Apple M4. The scripts wrote under `work/`.

| Measured phase | [Instrumented](../results/copy-instrumented.json) | [Standard](../results/copy-verification.json) |
| --- | ---: | ---: |
| Initialize, train and score both branches | 303.93 s | 147.08 s |
| Write archive and CSV | 6.73 s | 6.25 s |
| Read, verify and reconstruct | 219.06 s | 186.04 s |
| Verify and inspect | 5.74 s | 4.38 s |
| Replay all 1,155 states from the seed | 284.95 s | 183.67 s |
| Continue the paired control | 1.26 s | 0.65 s |
| Total | 821.67 s | 528.08 s |

The [instrumented run](https://github.com/nazeeh111/First-Weights/commit/643e67336583668f33c96975be618d13664df22d) exceeded five minutes by 3.93 seconds for training. Its additional probe scoring took 23.62 seconds, and inspection with generation every 16 steps took 3.46 seconds. Other work was running on the machine. The [standard run](https://github.com/nazeeh111/First-Weights/commit/a8d9c9ac243807fbe225b9bdb2f7021207f3aaf2) reconstructed the challenge scores during import. Load, scheduling and measurement differ. The gap between those two wall times cannot be attributed solely to inspection.

Both wrote the **same 8,256,634 bytes** as [the release recording](../docs/runs/copy.json). Both reopened both optimizer buffers, weights, sampler and step exactly, confirmed step 137, and replayed all 1,155 states. After restoring B at 640, two extra paired steps at identical rates matched an independent continuation at 642. This tests the effect of inspection on training within the measured cases. [Tests](../tests/math.test.mjs) also exercise failed updates and generation isolation.

## Numerical checks on the original three shapes

A separate [Python scalar reverse-mode implementation](../scripts/reference.py) takes the same weights, optimizer state, mini-batches and rate for each of three successive updates on each of three shapes. It implements the attention mask, normalization, projections, nonlinearity, loss, differentiation, clipping and Adam update independently of the JavaScript kernels. The input generator supplies starting arrays. This check does not independently certify initialization or the sampler. Shapes include the full 4,608-parameter demo. [Raw errors and tolerances](../results/reference.json).

| Quantity | Largest absolute error |
| --- | ---: |
| Loss | 6.62 × 10⁻⁸ |
| Logits | 4.04 × 10⁻⁷ |
| Gradients | 5.93 × 10⁻⁷ |
| First moments | 1.32 × 10⁻⁸ |
| Second moments | 6.81 × 10⁻¹¹ |
| Updated weights | 7.47 × 10⁻⁸ |

On the M4, **Run details → Check WebGPU** passed on the two public verification shapes. Maximum probability error was 1.258 × 10⁻⁸. See [displayed values](../results/device-v2.json) and [tolerances](../docs/engine/diagnostics.js). The Linux runner had no WebGPU adapter. These three-step comparisons start from the same input state at each step. They establish neither long-run numerical equivalence nor a GPU speedup.

## Reproduce from a clean checkout

```sh
git clone https://github.com/nazeeh111/First-Weights.git
cd First-Weights
git rev-parse HEAD
node --test tests/*.test.mjs
python3 scripts/reference.py
python3 -B scripts/routing_reference.py
python3 -B scripts/decision_reference.py
node scripts/reproduce.mjs
cmp docs/runs/copy.json work/copy.fw.json
node scripts/reproduce.mjs --instrumented
node scripts/demo.mjs
node scripts/record.mjs
node scripts/proofs.mjs
node scripts/impacts.mjs
node scripts/first-difference.mjs
node scripts/previews.mjs
npm run check:research
python3 -B -m unittest native.test_recipe
node scripts/compare-sources.mjs
node scripts/offline.mjs
node scripts/file-smoke.mjs
node scripts/workflow.mjs
npm run bundle
git status --short
```

Use Node 22.14+ and Python 3.10+. The browser workflow needs Chrome or Chromium and permission to serve a disposable loopback origin. Set `CHROME_BIN` if needed. The standalone smoke test also needs a compatible `chromedriver` on PATH or `CHROMEDRIVER`. These are test prerequisites. No build tools or Python are needed to use the public lab or the standalone file. On the original macOS workspace, restrictions on loopback hosting and launching disposable Chrome prevented the local browser harness from completing. Hosted Chrome checks ran on GitHub Actions and the live site was separately inspected in the in-app browser.

## Retrain the nine studies

A [manual clean-run verification](https://github.com/nazeeh111/First-Weights/actions/runs/50518736379) regenerated the arithmetic, two-head, matched-swap and disjoint transfer studies on Linux, then checked the results against the Apple M4 observations. It matched 90,149 exact entries and 184,840 numerical entries. The largest floating-point difference was 4.44 × 10⁻¹⁶. Timing and platform metadata are excluded. [Machine-readable evidence with named checks](../results/independent-run.json) · [Comparison rules](../scripts/compare-studies.mjs).

```sh
node research/clock.mjs
node research/mechanism.mjs --fresh
node research/control.mjs --fresh
node research/novel/run.mjs --fresh
node scripts/compare-studies.mjs
npm run study:answers
npm run study:routing
npm run study:decision
npm run study:selection
```

To rerun the separate public-adapter checks, see the [native guide](../native/README.md). The manual workflow has a `pretrained` option for the 3.42 GB model download. For GitHub release checks, `node scripts/receipt.mjs RUN_ID COMMIT_SHA` uses the GitHub CLI to require a successful run, verify the head, reconstruct the named checks and write a report under `work/`. Each report describes the indicated build. Older v1 device readings are retained separately in [browser.json](../results/browser.json) and [device.json](../results/device.json).
