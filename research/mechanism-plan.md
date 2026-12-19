# Can the copying signal be moved?

This is a follow-up to a demonstration chosen for clarity. It is a small intervention study, with no novelty claim about induction itself. All model and data choices below are fixed before running the eight confirmatory seeds. Keep the complete results, including poor models. No tuning on the test bank.

## Pilot and motivation

We use randomly drawn cycles of three to six unique letters from A through H. A training motif repeats twelve times, separated from other motifs by a vertical bar. The tiny two-layer decoder is trained with ordinary next-character loss at all positions. There is no provided rule, head supervision, answer mask or pretraining. A longer pilot with fewer repetitions learned slowly. An earlier 480-update pilot with four repetitions and 4–7 letter motifs scored only 20/48 on a preliminary prompt bank. We selected the easier repeated regime and a legible prompt, BEACHBE, after inspecting development runs, including seeds 23, 33, 42, 73 and 131. The demo seed 42 and the chosen phrase are excluded from the new test.

## Intervention and estimand

An induction-style strategy looks for the last input letter's previous occurrence and predicts what followed it. For example, a loop that starts BEACH followed by BE should continue with A. Swap two candidate letters to create BECAH followed by BE. The length, letter counts and final cue match, while the correct answer becomes C.

For each seed train two matched branches of the copying recipe, sharing the first 128 updates at rate 0.005. Then use 0.001 on A and 0.005 on B through step 640. Use weight and batch seeds 5, 17, 29, 43, 59, 83, 101 and 127. Hold data and probes fixed across seeds. This captures initialization and minibatch uncertainty conditional on this corpus.

- At step 640 on B, choose the final-layer head with larger mean last-query attention to the previous successor position on 48 calibration prompts. Break ties by lower index. This selection is observational. Measure both heads on 96 separate prompt pairs. Do the same on A and at the shared fork as secondary comparisons.
- Run the recipient and the swapped donor prompts on the same weights. Patch only the last position's post-attention value vector for one head, just before output projection. Recompute the rest of the graph. Keep all prefix activations, other head values and model weights fixed. An identical-prompt patch must exactly reproduce every probability. Measure whole-head muting and an unpatched donor separately.
- For each pair the primary effect is the original token's logit lead over the swapped token after patching the other head minus that lead after patching the selected head. A positive result means the selected patch moved preference toward the donor more. Average over **all** 96 pairs per seed, then equally over eight B seeds. The other head is an active control and may contribute too. This comparison tests an intervention on this state, not a unique necessary or sufficient circuit.
- Report top-1 accuracy, attention mass, probability effects, top-token flips, donor-answer rates, paired differences and all per-seed results. Also report the training trace on 32 fixed new loops versus 32 sampled training loops. The first sustained crossing is the first of three consecutive probes at or above 24/32, checked every 16 steps. It is an operational marker, not an exact learning instant. The endpoint comparison uses a different bank.
- Original and swapped test prompts are disjoint across banks and absent as contiguous strings in training and validation. The training examples can contain shorter matching fragments or cyclic rotations. A new string does not establish a new algorithm.
- Use descriptive paired percentile intervals with 10,000 resamples of the eight seed-level means and a fixed sampling stream of 9231. No extrapolation to large models. Treat other comparisons as exploratory. On the same seeds also measure retention and acquisition under new code training with and without reminders, and reversing a label for a fixed cue. The latter is a conflict test. It cannot isolate forgetting from an incompatible objective.

The planned readout is informed by the [induction-head study](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) and [activation patching methodology](https://arxiv.org/abs/2309.16042). Copying in this miniature model need not use the exact circuit described there.

Run `node research/mechanism.mjs` with Node 22.14+. The default output stays under `work/mechanism/`. Pass `--record` to write release data, or `--fresh` to ignore prior checkpoints.
