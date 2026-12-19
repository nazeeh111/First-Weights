# How the lab works

## Model

The [graph](../docs/engine/graph.js) is a single instruction tape shared by the [CPU](../docs/engine/cpu.js) and [WebGPU](../docs/engine/gpu.js) executors. Every matrix is initialized from a seeded uniform distribution scaled for its role. The model has no imported weights. The tokenizer maps Unicode code points to an ordered vocabulary fitted on training only. ID 0 means unknown. The character counts in this lab are code points, which can differ from grapheme counts.

For width *d*, context *T*, vocabulary size *V* and *L* layers, there are *2Vd + Td + 8Ld²* parameters. The copying experiment has *V = 10*, *T = 12*, *d = 16*, two heads and two layers, for 4,608 parameters. Sky colors uses *V = 24*, *T = d = 16*, two heads and one layer, for 3,072 parameters. There are no bias vectors or learned RMS gains.

1. Add token and learned position embeddings. In each block, divide by the root mean square with epsilon 0.00001. Compute the query, key and value projections for each head.
2. For each target position, take scaled dot products with keys at that or earlier positions. Softmax produces nonnegative weights summing to one. Mix the values, concatenate heads, project and add the residual.
3. Normalize again and apply a width-doubling linear map, tanh and a projection back to model width. Add the residual.
4. Normalize the final residual stream and project into the vocabulary. The winning character is the largest logit, with ties resolved by the lowest ID. Softmax subtracts the maximum logit for stability. Temperature affects sampling and the optional probability worksheet. It leaves the model and training scores unchanged.
5. Minimize mean next-character cross-entropy at all positions. The reverse tape accumulates each gradient path. Clip the global gradient norm to 1 and use Adam with β₁ = 0.9, β₂ = 0.999, bias correction and ε = 10⁻⁸. No dropout, decay or hidden learning-rate schedule.

Copying samples eight length-12 windows per step. Sky colors uses four length-16 windows. Both sample from the training split with replacement. At each step the viewer evaluates eight fixed windows when available. A branch's score is the arithmetic mean of its held-out losses after each paired update. The initial fork state is excluded. Differences under 10⁻⁸ nats count as a tie. The study uses 24 windows, a distinct selection metric, and separate test data.

## Track a computation

At position *i*, each head takes the dot product of its query with each key at position *j ≤ i*, divides by the square root of the head width, and normalizes across keys. It then forms the weighted sum of the corresponding value vectors. **Attention** reads each query, key, value, weight, product and output from a private forward pass at the chosen checkpoint. Selecting a column follows its contribution to the final query. The triangle excludes future inputs. [The inspector](../docs/engine/microscope.js) shares kernels with the training tape.

**Weights** recomputes the loss gradient on the exact previous checkpoint and batch. For a raw gradient vector *g*, the clip factor is `1 / max(1, ||g||₂)`. For one coordinate let *u* be its clipped gradient. The stored moments update as `m ← 0.9m + 0.1u` and `v ← 0.999v + 0.001u²`. Divide by `1 − 0.9ᵗ` and `1 − 0.999ᵗ` and update the weight by `−rate × m̂ / (√v̂ + 10⁻⁸)`. The grid displays signed changes and the input fields select exact zero-based tensor coordinates. GPU steps use CPU gradient recomputation for inspection and the archive's actual moments and weight deltas.

**Patch an activation** splits the forward tape immediately after the selected head mixture, the feed-forward tanh or the block residual. It can replace one channel or the whole vector with a fixed number or with the value produced by another prompt at the same site. The remaining operations are rerun. A whole-head mute zeros that head at every position. A temporary weight edit changes a single number in a copy. These changes never update a checkpoint. Generation restores the unedited model.

**Isolate update** constructs all 16 mixtures of four groups from adjacent steps. Each hybrid receives the same prompt. A group can be sufficient for the observed top token without being necessary. The [copying report](copying.md) gives the data at step 137. **Training examples** can fork at the immediately preceding step and change one row for B once. The A update uses the original row. For an equal-length replacement corpus use **Fork here** and choose **Training text**. Both sides use equal rates and shared offsets. Descendants inherit the selected state and return to the original corpus unless another change is specified. The viewer warns when test material may have entered training through an edited ancestor.

## Sky colors at step 76

At step 75, both branches choose `i` after `the sky is `. At 76, A chooses `i` with 30.84% probability and B chooses `d` with 17.60%. The text calls for `b`. At step 96, B chooses `b` with 24.47% and A still chooses `i`.

| Controlled change on B at step 76 | New pick | Change in probability of d |
| --- | --- | ---: |
| Use 0.002 instead of 0.016 for update 76 only | i | −1.4830 points |
| Zero head 1's values before output projection | w | −10.7832 points |
| Zero head 2's values before output projection | i | +2.7675 points |
| Revert the largest single weight change | d | −0.0037 points |

The [rate exchange](../docs/engine/intervene.js) verifies that B’s original update reproduces from step 75 and reuses the same offsets, weights and optimizer for the alternative. Changing just this rate changes the winning token in this state. The other rows are inference-only tests. They show that a different character can win even when the original character's probability increases. Effects are local, may interact, and need not add up. The [full observations](../results/inspection.json) include A and B.

Attention weights describe mixing. The residual breakdown projects each additive path through the final normalization scale and winning output column. Terms sum to the winning score up to rounding. These summaries alone do not identify a cause.

## State and reproducibility

A full JSON archive stores the raw splits, ordered vocabulary, specification, seed, active fork, training and evaluation trace, training backend per update, sampler position and checkpoints for every branch. The shared stem starts at step 0. Pair indices are relative to the fork. Negative positions address its ancestry. Repeated forks preserve the tree. Each checkpoint contains weights, both Adam moments, update count and the 32-bit data-stream state. Separate PRNG streams initialize parameters, choose batches and sample text.

A SHA-256 digest covers the serialized body. State IDs are compact 32-bit divergence indicators. They cannot authenticate authorship. A little-endian Float32 array is stored as base64 for each tensor buffer. CPU checkpoints are retained every 12 steps and at endpoints. Intervening positions are recomputed from the nearest saved state. Every GPU update has a full saved state. No GPU work is needed to restore it.

The `first-weights/1` archive remains readable. `first-weights/2` carries optional tests, pair-local data interventions and a bounded inspection bookmark. A bookmark stores the selected comparison position, prompt, tab, activation or weight edit, and coordinates. Imports validate every coordinate and the worker re-runs the inspection before replacing the session. A temporary edit is never folded into the stored weights. Reconstructing a saved probe can reveal text from the imported file.

Each distributed recording is checked against a separately pinned digest. Imported archives verify shapes, vocabulary, sampler order, full CPU transitions, displayed metrics, weight deltas and lineage before activation. GPU states are checked against adjacent checkpoints and CPU estimates within tolerances in [verification.js](../docs/engine/verification.js). Cross-runtime or device differences outside tolerance can prevent recovery. Check replay from seed performs a new CPU run and reports the earliest difference. A saved GPU branch can be restored accurately even when CPU retraining diverges.

The exported model JSON has vocabulary, shape, named tensor offsets and weights for the selected step. It lacks the optimizer, sampler and training text. The CSV covers the complete history with token IDs, rates, batch positions and norms. The trial file holds numeric observations, randomness descriptors and a setup fingerprint. Resume with the same experiment, or add its observed trials to a new history. Trial import checks structure and proposal consistency for resume. It cannot prove imported measurements are genuine.

## Limits and failure handling

Training and study controllers run in dedicated workers. Browser controls can pause at a completed paired update. A study pause retains finished trials and restarts the partial trial. Stop worker terminates a stuck task and can discard unsaved work. Save before replacing a run. A GPU error triggers a retry of the entire uncommitted pair on CPU. The GPU path computes forward and backward passes. The same CPU code handles Adam, validation and probes for either backend.

Text inputs accept up to 256 KiB and 255 unique training characters. Context and width are capped at 32, layers at 2, heads at 4 and batch size at 8. A file holds at most 12 comparisons, with up to 128 shared and 512 paired updates per comparison subject to a 32 MiB archive limit. Each step reserves room before changing a branch. Large GPU runs can stop sooner because all their frames are stored. Save the last completed pair and start a smaller configuration. Use 64-bit desktop browsers for the largest settings.

[Tests](../tests/) check 312 derivatives by central differences, causal masking, probabilities, hand-calculated Adam updates, gradient clipping, fixed offsets, failed second-child transactions, branch isolation, corruption handling, replay, restored prompts and inspection. **Run details → Check WebGPU** compares three matched steps per shape on two public models. The maximum absolute tolerances are 0.0001 for loss, 0.0002 for gradients, 0.002 for weights and 0.0002 for next-character probabilities. This does not guarantee long-run bitwise parity.
