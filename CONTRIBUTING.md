# Working on First Weights

Start with one observable prediction. A useful change lets a reader check what the model actually did.

## Set up a working copy

Use Node 22.14 or later. Run `npm start` at the repository root and open [the local site](http://127.0.0.1:4173/). There is no browser package installation or account. Python 3.10+ runs the independent numerical reference. The [optional native trainer](native/README.md) has its own Python 3.12 environment.

| Area | Start here | Check |
| --- | --- | --- |
| Labeled data and portable inference | [Parser](docs/engine/text-data.js), [training graph](docs/engine/text-trainer.js), [standalone predictor](docs/engine/text-runtime.js) | `node --test tests/classifier.test.mjs` and `npm run check:classifier` |
| Training label effects | [Replay](docs/engine/text-trace.js), [results](research/label-results.md), [independent reference](native/check_signal.py) | `node research/label-signal.mjs` and `python -m native.check_signal` in the optional environment |
| One skipped label over time | [Isolated replay](docs/engine/after-label.js), [paired timeline](docs/lab/after-view.js), [matched study](research/after-results.md) | `npm run study:after` and `python -m native.check_after` in the optional environment |
| Native classifiers and browser adapter removal | [Trainer](native/class_net.py), [export](native/sequence_export.py), [inference](docs/engine/sequence.js) | `node --test tests/sequence.test.mjs` and [the pinned checkpoint procedure](native/CLASSIFY.md) |
| Model and derivatives | [Shared tape](docs/engine/graph.js), [CPU](docs/engine/cpu.js), [GPU](docs/engine/gpu.js) | `node --test tests/math.test.mjs` and `python3 scripts/reference.py` |
| CPU performance and numerical parity | [Matrix products](docs/engine/cpu.js), [benchmark and clocks](research/cpu.md) | `node --test tests/products.test.mjs tests/provenance.test.mjs` |
| Checkpoints, interventions and restoration | [Branches](docs/engine/branches.js), [verification](docs/engine/verification.js), [archive](docs/engine/archive.js) | `npm run demo` |
| Lesson and visual measurements | [Lessons](docs/lab/lessons.js), [telemetry](docs/lab/telemetry.js), [trajectory](docs/lab/trajectory.js) | `node --test tests/history.test.mjs tests/telemetry.test.mjs` |
| Head interventions and routing | [Time samples](docs/lab/head-effects.js), [two-factor test](docs/engine/routing.js), [paired replay](docs/lab/repeat-path.js) | `node --test tests/head-effects.test.mjs tests/routing.test.mjs` and `python3 -B scripts/routing_reference.py` |
| Skipping one target | [Engine](docs/engine/teaching.js), [interface](docs/lab/teaching.js), [method](research/omission.md) | `node --test tests/teaching.test.mjs` |
| Earlier updates and their effects | [Scanner](docs/engine/decision.js), [replay sheet](docs/lab/decision-view.js), [timing study](research/decision.md) | `node --test tests/decision.test.mjs tests/interaction.test.mjs` and `python3 -B scripts/decision_reference.py` |
| Local developer commands and recipes | [Usage](research/developer-lab.md), [CLI](scripts/lab.mjs), [recipe](docs/lab/recipe.js) | `node --test tests/cli.test.mjs tests/recipe.test.mjs` |
| Search | [Controller](docs/study/controller.js), [journal](docs/study/journal.js), [evaluation](research/novel/protocol.md) | `npm run check:research` |
| Output adapter and channel tests | [Optimizer](docs/engine/readout.js), [exact replay](docs/engine/readout-run.js), [channel contributions](docs/engine/channel.js) | `node --test tests/readout.test.mjs tests/lesson-cli.test.mjs` |
| Private model files | [Streaming decoder](docs/engine/decoder.js), [tensor checks](docs/engine/safe-decoder.js), [workflow](native/STUDIO.md) | `node --test tests/decoder.test.mjs` |
| Protection and transfer | [Protocol](research/vela-protocol.md), [measurements](research/VELA.md) | `npm run study:vela` and `node research/calibrate.mjs` |
| Adapter training | [CLI](native/train.py), [viewer](docs/lab/adapter-view.js) | `python3 -B -m unittest native.test_recipe` and `node --test tests/adapters.test.mjs` |

Run `npm test` for the Node suite. With Chrome or Chromium installed, `npm run workflow` opens a temporary profile on a disposable local origin. `npm run offline` builds the self-contained HTML. `npm run smoke:offline` also requires a matching ChromeDriver. See [verification](research/verification.md) for command-line options, timings and hardware coverage.

## Test the experience

Use `npm run test:accessibility` to run the browser workflow with an additional automated audit. This test fetches the pinned axe-core 4.14.1 tarball, checks its integrity and serves it to the disposable test page only. It requires tar, Chrome and loopback access. The production site and standalone file contain no axe-core code. Consult the [testing notes](research/accessibility.md) for keyboard, contrast and assistive-technology checks.

The [CLI guide](research/developer-lab.md) shows how to make and reopen a branch in a few lines. Keep new code in the shared engine where possible. Verify the same input through the UI and the command line. A saved child must survive a fresh semantic import and a full replay.

## Add a classifier fixture

Use invented examples and an explicit split. Keep private text, checkpoints, exported modules and pretrained weights out of Git. Use a fresh destination under `work/`. The static site uses native modules. The offline packager requires named static imports with paths relative to each module. Browser-only asset loading lives in `docs/lab/source.js`, with the offline implementation in `scripts/file-adapter.js`.

Run `node scripts/classify.mjs --help` for the supported formats. `node scripts/scale-example.mjs` checks the recorded measurements used in the UI against the raw reports. If you change those measurements, run the underlying experiment before regenerating the compact view with `--write`. The command never fetches a model.

## Add a lesson

Try your idea through **New run** first. Include a prompt whose answer can be scored independently of the training objective. Choose what information to withhold. Check for overlap between the training stream and full test prompts. If you select a compelling seed after looking at the result, call it a demonstration.

A bundled lesson needs a seeded recipe, a score defined before observing test results, an initial state and an understood stopping rule. Keep observations apart from training. Reading weights, measuring held-out answers, rendering and sampling should leave all training buffers and the sampler unchanged. The numerical workspace is reused on the next call. Copy any view you retain. Never infer a head’s causal role solely from an attention plot.

The public recordings are commitments. `node scripts/record.mjs` rebuilds the original four runs into `work/` and compares every archive and frame. Use `--frames` only when intentionally changing the derived visual projection. Changing a study input should prompt a review of its original source hashes, a new version and a fresh replication. Preserve earlier results and the commits that generated them.

The offline builder bundles named module imports and an explicit list of public resources. Check any new asset in both the hosted page and the disconnected build. For UI work, try keyboard navigation, 320-pixel and laptop layouts, interrupted training, malformed input and a complete export and reopen.

## Check a distribution

From a clean Git checkout run `npm run bundle` once per commit. It creates the standalone HTML, a static site zip, a source zip and the recording set under `work/release-vVERSION-SHA/`. The script reads the committed blobs, checks their bytes against the working copy and passes their SHA-256 digests to the standalone builder. It verifies each zip in memory and creates new files with exclusive writes. It refuses modified, unlisted and linked inputs. CI compares the standalone HTML to the separately built file. It never uploads this directory. The release also includes a verification receipt and a checksum file.

## Report a result safely

Include the commit, device, browser or runtime, recipe, seed, intervention coordinates and a minimal synthetic example. State whether the run used WebGPU, CPU fallback or native Python. For a numerical discrepancy, report the earliest differing update and the quantities that changed.

Keep personal text, probe lists, model files, credentials and generated checkpoints under `work/` or outside the checkout. Check the staged diff and every file before publishing. Archives contain literal text. Traces and weights can reveal it. Public issue reports should use synthetic fixtures only.
