# Does the readout heuristic survive new prompts and later training?

The [first omission study](omission-plan.md) found a larger absolute log-probability change from readout alignment than from surprise for 15 of 16 seeds at step 160 on the selected demonstration prompt. There were no changes in the top prediction at that fixed step. Here we freeze a test on different prompts and seeds before measuring them. The task and corpus stay fixed.

## Design

Train only the faster B trajectory of `copying(seed)` through 512 updates at 0.005 on CPU. Use all integer seeds 71001 through 71012. Evaluate at absolute steps 160 and 512. At each step keep the 96-position batch, pre-update state, optimizer and denominator identical. Zero one loss term per intervention as before. Compare every selected omission with the same full update and verify that a direct replay without masking matches the control. No hyperparameter choice depends on these measurements.

Draw 32 new loop prompts from `stream(740011)`. Draw unique letters in order without replacement, select the length of the repeated prefix uniformly from 1 through motif length minus 1, and retain the prompt only when its answer matches the next required letter. Alternate blocks of eight answers A through H between 5- and 6-letter motifs. Reject duplicate prompts and complete strings found in training, validation, the demonstration, the earlier prompt banks or the earlier matched swaps. Reuse this fixed bank for every seed and checkpoint. Shorter fragments may overlap earlier data.

## One intervention per selection rule and probe

For each prompt choose the position using the pre-update signals below. Prefer lower flattened batch index on ties. Reuse a result when selectors choose the same position.

- **Readout alignment** uses the absolute inner product of the two output-matrix gradients, as before.
- **Surprise** uses highest next-character loss.
- **Residual only** takes the absolute inner product of the two probability-minus-one-hot vectors. It ignores the inner product of hidden states. This tests whether the hidden-state part of alignment adds value beyond the outputs.
- **Same answer** draws a uniform batch position whose target matches the probe answer, falling back to any position when absent.
- **Uniform** draws any batch position. For both random rules use `stream(seed * 1000 + step)`, consuming the same-answer draw first and then the uniform draw for each probe.

The primary outcome is the absolute difference in log probability of the correct answer between the full and omitted update. Average over all 32 prompts within seed. Compare alignment minus surprise at step 160 on these 12 new seed means. Report all per-seed differences and a descriptive paired 95% percentile interval using 10,000 resamples from `stream(40272)` (indices 250 and 9750). Estimate fresh intervals the same way for the other comparisons and step 512 as secondary diagnostics. Count changed picks and report the original accuracy separately. Keep negative and null outcomes. Prompts, training positions and time points are dependent. No claim of transfer to another dataset, optimizer or model size follows.
