# The choice of checkpoint changes the result

[Run the matched experiment](https://nazeeh111.github.io/First-Weights/#selection) · [Replay one change](https://nazeeh111.github.io/First-Weights/#decision) · [Download the observations](../results/selection.json)

**A one-step learning rate change reversed 81.5% of predictions at a prompt’s first disagreement, compared with 7.6% at dates taken from other prompts.** Both averages use the same models, prompts, training data and distribution of dates within each seed. Picking a moment because two models disagree can make a change look unusually decisive.

These results concern one small copying task. The 32-seed comparison was planned after a separate 16-seed experiment produced an unexpected result. This page describes both, including the inconclusive first hypothesis.

## First inspect one prediction

At step 136 both copies of the public seed-42 model predict **B** after `BEACHBE`. The next step, branch A still chooses B and branch B chooses **H**. The correct answer is **A**. In the [replay](https://nazeeh111.github.io/First-Weights/#copy/137/B/decision/136) we change one earlier learning rate from 0.005 to 0.001. Every subsequent update returns to 0.005.

| What changed on B | First departure from its normal top choice | At 137 | Change in P(H) at 137 |
| --- | --- | --- | ---: |
| Nothing | None | H | 0 pp |
| Update 135 only | None | H | −0.263 pp |
| Update 136 only | 137 | B | −0.614 pp |
| Update 137 only | 137 | B | −0.599 pp |

The unit pp means percentage points. The 136 intervention affects the next gradient through the weights left by that step. The later data offsets, sampler and learning rate remain identical. The earlier and later training states can differ, including the later Adam moments. A different winner here tells us nothing about improvement on unseen loops. We selected this seed and prompt for demonstration after exploration.

A [Python reconstruction](../scripts/decision_reference.py) starts with the released float32 weights and optimizer buffers at step 128. It redraws the windows, independently differentiates the decoder one row at a time in float64, averages the gradients, clips once per batch and applies Adam. After 54 optimizer updates, all ten winners agreed and the largest absolute difference over 100 probabilities was **3.22 × 10⁻⁸**. See the [reference result](../results/decision-reference.json). This checks the original B endpoint and nine distinct alternatives from the same checkpoint. It does not independently derive the earlier 128 updates.

## Experiment 1 · Do later changes matter more?

[Plan committed before collection](https://github.com/nazeeh111/First-Weights/commit/325c493adae76b342805c58f242a64ae98a4d9ba) · [Raw probability vectors](../results/decision.json) · [All 225 interventions](../results/decision.csv) · [Summary](../docs/runs/decision.json)

Sixteen fresh seeds (73001–73016) trained for 128 common steps, then 32 paired steps. At step 137 we fixed the original B winner for each seed. We measured the absolute change in its probability after lowering B’s learning rate on each of nine eligible updates, one at a time. All 144 fixed-endpoint alternatives were separately reconstructed as child comparisons. Original training files remained byte-identical after the scans.

| Endpoint | Seeds | First three, mean absolute change | Last three | Late minus early | 95% paired interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 137, primary | 16 | 0.330 pp | 0.381 pp | +0.052 pp | −0.116 to +0.200 |
| First disagreement with nine available steps, descriptive | 6 | 0.603 pp | 0.938 pp | +0.335 pp | +0.023 to +0.673 |

The **primary result is inconclusive**. Nine seeds had a larger late effect, seven a larger early effect. At step 137 only three of the 144 substitutions changed the winner. All three came from seed 73005, at updates 129, 131 and 132. None involved the last update.

At each prompt’s first disagreement, the last update changed the winner in all 12 runs that disagreed by 160. This motivated the follow-up. Four seeds (73001, 73003, 73015, 73016) never disagreed in the window. Another six (73002, 73004, 73005, 73006, 73010, 73012) disagreed before step 137, too early for a nine-date comparison. The selected six contribute 23 reversals across their 54 retained substitutions. The raw event records retain all 81 available substitutions in the final nine-date windows of the 12 events.

## Experiment 2 · Hold the dates and prompts fixed

[Plan committed before collection](https://github.com/nazeeh111/First-Weights/commit/3e609bddc8b673a416f155328d2d3f5d67f88097) · [Original predictions and state checks](../results/selection.json) · [All 768 prompt histories](../results/selection.csv) · [Interactive matrix](https://nazeeh111.github.io/First-Weights/#selection/74001/1/1)

Thirty-two new seeds (74001–74032) used the same recipe and 24 new seven-letter prompts. Each ends with the first two letters of a five-letter cycle. The correct next letter is balanced over the alphabet. Full prompts were excluded from the training, validation and previous probe banks. Short fragments can overlap.

At every date from 129 through 160, we took the same B checkpoint and minibatch and computed two updates. One repeated B’s ordinary 0.005 rate, the other used 0.001. We checked that the original transition reproduced all weights and optimizer buffers, that both paths drew the same offsets and that the one-step change left the immediate Adam moments identical. Neither temporary path fed subsequent training.

Of 768 model–prompt histories, 126 never disagreed and 53 disagreed immediately. For those 53, lowering the first rate must reproduce A because the two branches still share their entire history. All 53 passed that check. Our plan excludes both groups, leaving **589 eligible histories**. Every seed retained at least two prompts.

For each seed we constructed a square table. A row fixes which prompt to test. A column specifies the date of a prompt’s first disagreement. The diagonal pairs prompts with their own dates. The other cells assign each prompt every other prompt’s date once, preserving the date histogram. If two prompts disagree on the same step, we keep both columns. The [data viewer](https://nazeeh111.github.io/First-Weights/#selection) lets you select any of the 11,047 cells and check the corresponding state fingerprints and probabilities on your device.

| Measured quantity | Own date | Other prompts’ dates |
| --- | ---: | ---: |
| Reversal rate, equal weight per seed | 81.51% | 7.62% |
| Top-two gap in the original model | 0.976 pp | 5.470 pp |
| Absolute shift in probability of B’s original winner | 0.838 pp | 0.670 pp |
| Raw reversals, pooled for reference | 481 / 589 | 791 / 10,458 |

The paired difference was **+73.89 pp** with a **95% interval of +71.04 to +76.51 pp**. The direction held for all 32 seeds. We first averaged within each seed and gave every seed one vote. This is why dividing the pooled counts gives slightly different rates. Both experiments resampled whole seeds 10,000 times using the prespecified streams and percentile indices. The interval is conditional on the task and prompt bank. It omits uncertainty about other tasks and newly drawn prompts.

### Did a reversal fix the answer?

We counted correctness **after** the planned analysis. Each sequence repeats a five-letter loop. Its third letter is the correct continuation after the first two letters recur. The following descriptive counts pool individual cells. The prespecified rates above weight seeds equally.

| Which step was replayed? | Error corrected | Correct answer lost | Different error | Still correct | Same error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompt’s own step | 111 | 90 | 280 | 21 | 87 |
| Another prompt’s step | 173 | 149 | 469 | 2,276 | 7,391 |

So **280 of 481** diagonal reversals traded one error for another. Even at these unusually sensitive moments, only 111 of the 589 replays fixed an error. Each intervention starts from the original weights. These counts do not predict the effects of repeatedly training at a lower rate.

The [interactive table](https://nazeeh111.github.io/First-Weights/#selection) marks each correction with +, loss with − and changed error with ×. Select an outcome to step through its cases. The [Python checker](../scripts/check_selection.py) derives all five outcomes from the raw winner indices and verifies every displayed prediction, including off-diagonal cells.

### Try a correction, a loss and a different error

- [DBAHEDB at its own date](https://nazeeh111.github.io/First-Weights/#selection/74001/1/1) changes from C to A at step 159. The top-two gap before the change was 0.856 pp.
- [FGAHDFG at its own date](https://nazeeh111.github.io/First-Weights/#selection/74001/9/9) loses the correct A at step 153. The replay chooses F.
- [FGBHDFG at its own date](https://nazeeh111.github.io/First-Weights/#selection/74001/2/2) goes from A to F at step 155. Neither is the correct B.
- [DBAHEDB at another date](https://nazeeh111.github.io/First-Weights/#selection/74001/1/2) stays A at step 155. The gap was 4.048 pp.
- [HFCDAHF at its own date](https://nazeeh111.github.io/First-Weights/#selection/74001/3/3) stays C at step 132. A selected disagreement does not guarantee a reversal.

### Interpretation

The intervention controls one learning rate on a known update. The difference between the two averages is a property of how we selected observations. The smaller margin at a prompt’s own disagreement is an association. Our comparison cannot identify the margin as the sole mechanism, isolate a pure effect of elapsed time or establish a general learning transition. It says nothing about model scale, human learning or the effect of changing the complete training schedule.

The distinction between continuous probabilities and discrete winners is related to [Schaeffer, Miranda and Koyejo’s work on metric choice](https://arxiv.org/abs/2304.15004). [Pruthi and colleagues’ TracIn](https://arxiv.org/abs/2002.08484) estimates the influence of examples using training trajectories. Here the small model lets us directly replay a specified optimizer intervention and compare two checkpoint-selection rules. The contribution is the measured comparison, runnable intervention and open data. We make no priority claim for the idea.

## Reproduction and cost

Node 22.14+ and Python 3.10+ suffice. No model download or Python package is needed for these checks.

```sh
node scripts/lab.mjs decide copy --step 137 --side B --change 136 --out changed.fw.json
node scripts/lab.mjs replay changed.fw.json
node research/analyze-decision.mjs
node research/analyze-selection.mjs
python3 -B scripts/check_decision.py
python3 -B scripts/check_selection.py
python3 -B scripts/decision_reference.py
npm run study:decision
npm run study:selection
```

The last two commands train every seed again under `work/` and compare their observations with the release. To resume after interruption, run the appropriate collector without `--fresh`, for example `node research/selection.mjs`, then `node research/analyze-selection.mjs --local --compare`. Per-seed files carry source, protocol and device identities. A mismatched cache fails closed.

Collection on the shared 32 GiB Apple M4 environment with Node 24.14.0 took 1,683 s wall time for the first study, including 411 s training and initial saves, 98 s for primary scans, 71 s for additional event scans and 1,099 s checking real forks. The second took 387 s wall time, 38.7 s process CPU time, with 6,144 training updates, 1,024 unchanged repeats, 1,024 changed updates and 73,728 probe evaluations. These are whole study costs under concurrent load. The [release](https://github.com/nazeeh111/First-Weights/releases/latest) reports browser playback, local discovery, rendering and replay times separately.

A [fresh Linux replication](https://github.com/nazeeh111/First-Weights/actions/runs/50631169892) at [the analysis revision](https://github.com/nazeeh111/First-Weights/commit/97eb9a6fcfbbdf1531d04dc9e1c32a3905dfe075) reproduced all 16 archive hashes and all discrete observations. Across the follow-up, 27 numerical entries differed, with maximum absolute difference 5.56 × 10⁻¹⁷. The browser’s check of a selected cell compares both ten-way winners, both state fingerprints and probability of the original winner before and after the intervention to the displayed data file’s six-decimal precision. A fingerprint is a compact divergence check. Experiment file integrity uses a separate full SHA-256 digest.
