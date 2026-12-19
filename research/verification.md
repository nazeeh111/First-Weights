# Verification and performance

These are individual runs on identified machines. A browser run, a command-line rebuild, restoration from storage and full replay are different operations. The five-minute target applies to training both branches of the default browser demo from random weights.

## Browser measurements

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

## Local CPU checks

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

## Numerical checks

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
node scripts/reproduce.mjs
cmp docs/runs/copy.json work/copy.fw.json
node scripts/reproduce.mjs --instrumented
node scripts/demo.mjs
node scripts/record.mjs
node scripts/proofs.mjs
node scripts/impacts.mjs
node scripts/first-difference.mjs
npm run check:research
node scripts/check-clock.mjs
node scripts/offline.mjs
node scripts/file-smoke.mjs
node scripts/workflow.mjs
git status --short
```

Use Node 22.14+ and Python 3.10+. The browser workflow needs Chrome or Chromium and permission to serve a disposable loopback origin. Set `CHROME_BIN` if needed. The standalone smoke test also needs a compatible `chromedriver` on PATH or `CHROMEDRIVER`. These are test prerequisites. No build tools or Python are needed to use the public lab or the standalone file. On the original macOS workspace, restrictions on loopback hosting and launching disposable Chrome prevented the local browser harness from completing. Hosted Chrome checks ran on GitHub Actions and the live site was separately inspected in the in-app browser.

## Retrain every new study

A [manual clean-run verification](https://github.com/nazeeh111/First-Weights/actions/runs/50518736379) regenerated the arithmetic, two-head, matched-swap and disjoint transfer studies on Linux, then checked the results against the Apple M4 observations. It matched 90,149 exact entries and 184,840 numerical entries. The largest floating-point difference was 4.44 × 10⁻¹⁶. Timing and platform metadata are excluded. [Machine-readable evidence with named checks](../results/independent-run.json) · [Comparison rules](../scripts/compare-studies.mjs).

```sh
node research/clock.mjs
node research/mechanism.mjs --fresh
node research/control.mjs --fresh
node research/novel/run.mjs --fresh
node scripts/compare-studies.mjs
```

For GitHub release checks, `node scripts/receipt.mjs RUN_ID COMMIT_SHA` uses the GitHub CLI to require a successful run, verify the head, reconstruct the named checks and write a report under `work/`. Each report describes the indicated build. Older v1 device readings are retained separately in [browser.json](../results/browser.json) and [device.json](../results/device.json).
