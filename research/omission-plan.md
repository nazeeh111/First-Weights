# Can one training target change the next letter?

This prospective, deliberately small study tests a feature of First Weights. A model can do badly on an example without that example having much influence on a particular other prediction. Which answer should we try omitting if we have a budget for one intervention?

## Two selection rules, one fixed outcome

Use the unmodified `copying(seed)` lesson, including its shared 128 updates, rates 0.001 and 0.005, training and validation streams and `BEACHBE` prompt. The correct next letter is A. The demonstration and this prompt were selected for clarity during earlier work. Exclude demo seed 42. Use the 16 integer seeds 70001–70016, each controlling both initialization and the sampled batches. Do not replace failed runs. Keep the training corpus and prompt fixed across seeds.

The primary checkpoint is **B at absolute step 160**, independent of whether the paths disagree. For each candidate (one of the 96 next-character losses in the batch), fork from B at step 159 and do a matched step. The control has the full objective. In the counterfactual, set this single position’s contribution to zero, keeping division by 96 and all input tokens intact, even when the answer occurs in the context of a later token. Recompute global clipping and Adam normally. Keep the sampler, initial optimizer state and all other inputs fixed. Check exact control reproduction, identical offsets, identical sampler and an unchanged parent.

Predict the magnitude of the effect before carrying out any omissions. Compare two deterministic rules, breaking ties by lower flattened index in batch order.

1. **Surprise** selects the position with highest pre-update negative log probability for its own answer.
2. **Readout alignment** selects the largest absolute inner product between the training position’s output-matrix gradient and the probe’s output-matrix gradient for A. Each gradient is an outer product of the final normalized hidden vector and the residual of the predicted distribution against its one-hot label. Drop the common factor 1/96 when ranking. Use the pre-update weights for both. This inexpensive first-order proxy ignores the optimizer, global clipping and every earlier layer. Gradient similarity draws on [Pruthi et al.](https://arxiv.org/abs/2002.08484). This is a one-update readout heuristic, with no estimate of total historical influence.

For each intervention record the signed change in log probability of A on `BEACHBE`, omitted minus full. The **primary contrast** is the absolute change for alignment’s choice minus the absolute change for surprise’s choice. Positive favors alignment. Average equally over seeds. Use 10,000 paired seed bootstrap resamples with `stream(40271)` and zero-based sorted indices 250 and 9750. Report per-seed values and failures. The interval describes seed variability conditional on this one task and prompt. Positions inside a batch are dependent.

## Secondary checks

Report the average over all 96 choices (expected uniform selection), the largest absolute change (retrospective upper bound), both selectors’ results and the number of single omissions that change the top letter. Record the winning token before and after, top probabilities, control gap, batch offsets, labels and state fingerprints. Repeat this analysis descriptively on B at the first A/B top-letter disagreement between steps 129 and 160 inclusive. Count seeds without such an event. Do not condition the primary analysis on finding one. This selected event can be especially close to a decision boundary. The difference between these two summaries is observational.

No multi-step or general language claim is planned. Zeroing a training term is a controlled local change. Associations with the two proxy scores, token identity and apparent learning milestones require separate tests. Retain the complete table even if neither heuristic is useful or no top letters change. The interactive example can use seed 42 under a distinct demonstration label.
