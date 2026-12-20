# Which single training answer matters to another prediction?

A next-token model can be very surprised by a training example yet barely change its prediction on a particular test prompt when we omit that example’s loss. Here we ask how to choose **one** target to test. Both copying studies use models with 4,608 parameters. We can afford to replay an actual Adam step under different conditions.

Try [a flip in the color lesson](https://nazeeh111.github.io/First-Weights/#sky/76/B/1/1/answer/6) or [a negative case in copying](https://nazeeh111.github.io/First-Weights/#copy/137/B/2/1/answer/96). Choose **Test all**. The gold diamonds mark a change in the most probable token. These are demonstrations on seed 42, outside both studies. Sky colors has 3,072 parameters and 64 targets per update. Copying has 4,608 parameters and 96 targets per update.

## One controlled change

For copying, let $N=96$ be the number of targets in eight rows of twelve next-character predictions. In the original update the loss is $L=\sum_i \ell_i/N$. For target $j$ repeat the step using $L_{-j}=\sum_{i\ne j}\ell_i/N$. Keep the title, corpus, minibatch offsets, all input tokens, absolute step, learning rate, prior weights, first and second moments, and sampler state fixed. This removes the direct loss from one training position. It still allows later positions to read the same character. Recompute the full gradient, its global clipping factor and Adam update. The browser checks exact CPU reproduction of the control before offering a fork.

For a separate prompt $x$ with correct answer $a$, measure

$$
D_j = |\log P_{-j}(a\mid x)-\log P_{\rm full}(a\mid x)|.
$$

A larger value means more movement. Either direction counts. Improving the prediction is a different objective. A **flip** compares the winning token after the full step with the winning token after the masked step, even if neither is correct. A **split** compares the two different learning rates on the original path.

## Choosing a target before looking at the effects

Surprise ranks by $-\log p_i(y_i)$. Readout alignment ranks by the absolute inner product of two gradients with respect to the output matrix, using the same pre-update weights. With $h$ the final normalized hidden vector and $r=p-e_y$, the cross-entropy gradient is $h r^T$. The score for training position $i$ factors as

$$
|\langle h_i r_i^T, h_x r_x^T \rangle_F|
= |(h_i^T h_x)(r_i^T r_x)|.
$$

A common scale from averaging the batch leaves the ranking unchanged. The browser computes the factored version. The replication independently materializes the outer products. The proxy ignores the earlier layers, interactions from gradient clipping and Adam’s past moments. The intervention uses them all.

Gradient similarity has a long history in training data attribution, including [TracIn](https://arxiv.org/abs/2002.08484). [Speck and colleagues](https://arxiv.org/abs/2608.19168) examine matched single-example replacements over training. Our small contribution is a controlled comparison of one-position rankings, a replication on disjoint questions and a browser instrument that makes every candidate testable. We claim no new general attribution algorithm.

## Fixed prompt

The [protocol at the planning commit](https://github.com/nazeeh111/First-Weights/blob/810e96cf54a6bc89e03a5db96e85ea4fdda66047/research/omission-plan.md) specified 16 seeds before the runs. The prompt BEACHBE was chosen in earlier demonstrations. The answer is A. At step 160 of branch B, the mean absolute change was **0.007636 nats for alignment** and **0.001524 for surprise**. The paired difference was +0.006112, with a descriptive 95% interval of +0.003867 to +0.008415. Alignment won on 15 of 16 seeds. A uniform choice averaged 0.001444 and the retrospective maximum averaged 0.010833. None of 1,536 omissions flipped the winner.

Seed **70004** is informative. The alignment choice (row 1, target 1) moved log probability by 0.003078. The surprise choice (row 7, target 3) moved it by 0.006144. The largest displacement of 0.013959 came from row 1, target 12. The correct answer remained the winning token after every omission.

In the secondary, event-selected analysis 13 seeds split by step 160. Seeds 70006, 70011 and 70016 did not. At the split, 69 of 1,248 omissions flipped B’s winner. Only three seeds contributed flips, with 22, 43 and 4. Those seeds also had the three smallest baseline probability gaps between the winner and runner-up. The timing was selected by model behavior. Treat the association with a small gap as descriptive. The intervention on a single loss is controlled.

## New prompts and later training

The [second plan](https://github.com/nazeeh111/First-Weights/blob/a36943c0f07a9e4f26b0675e31a0466ea3a289f3/research/transfer-plan.md) was written after seeing the first study. It fixed 12 new seeds and 32 new prompts, balanced over answers and loop lengths. Each target-selection rule got one intervention per prompt. Identical choices reused the same measured result. We averaged over prompts within a seed before comparing seeds. The unedited model scored 64 of 384 at step 160 and 269 of 384 at step 512.

| Selection rule | Mean D at 160 | Flips / 384 | Mean D at 512 | Flips / 384 |
|---|---:|---:|---:|---:|
| Readout alignment | 0.007473 | 2 | 0.008619 | 0 |
| Largest surprise | 0.001189 | 0 | 0.002717 | 0 |
| Output residual only | 0.004469 | 0 | 0.004923 | 1 |
| Uniform among matching labels | 0.003682 | 1 | 0.003298 | 0 |
| Uniform among all targets | 0.001516 | 1 | 0.001852 | 0 |

The primary paired contrast against surprise was **+0.006284 nats** at 160, with a 95% interval of **+0.005594 to +0.006999**. All 12 seed means favored alignment. At 512 the secondary contrast was +0.005902 with interval +0.004327 to +0.007471. The advantage over using only the output residual was +0.003003 at 160 and +0.003696 at 512. See all secondary intervals and reversals in the [computed summary](../docs/runs/transfer.json).

Both protocols use 10,000 paired seed bootstrap draws with their prespecified streams. The intervals condition on the model family, prompt bank, corpus and training schedule. They describe variability across these seeds. Positions and repeated observations on a model are dependent. Secondary contrasts are exploratory. Neither study tests another architecture, another corpus, how long a difference persists, or whether the proxy finds the most frequent flips.

## Reproduction and costs

Use Node 22.14 or later from the repository root.

```sh
node research/analyze-omission.mjs
node research/analyze-transfer.mjs
node research/omission.mjs --fresh
node research/analyze-omission.mjs --local --compare
node research/transfer.mjs --fresh
node research/analyze-transfer.mjs --local --compare
```

The first two commands check the stored inputs, counts, outcomes and summaries. The remaining commands train fresh models, test the counterfactuals and compare with the released results. Raw [fixed-prompt outcomes](../results/omission.json) and [replication outcomes](../results/transfer.json) include seeds, batches, fingerprints, probabilities and timing. [Fixed](../results/omission.csv) and [replication](../results/transfer.csv) tables have one row per seed and checkpoint. Slot indices start at zero in the files and at one in the interface.

The original arm64 macOS runs used Node 24.14.0 in a shared environment with other workloads. The first study logged 804.2 s of training, 50.1 s preparing the comparisons (including checkpoint reconstruction) and 566.6 s testing the 2,784 omissions. Extra fork checks and serialization are outside those timers. The replication logged 1,378.7 s total inside training and scoring, including 13.5 s preparing the selectors and 338.1 s for the controlled reruns and probes. Only 1,556 distinct masked updates were needed for 3,840 requested selections. Output writes and analysis are outside those timers. These are observed costs under load. A reader can replay one example without running the studies.
