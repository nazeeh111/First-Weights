# Does a search history transfer to unseen contexts?

**The extra history did not clearly improve on starting fresh.** Its estimated advantage was −0.0041 nats per character, with a paired 95% interval from −0.0243 to +0.0154. A single rate selected from historical trials, 0.024, had the highest mean held-out gain. The fixed 0.01 baseline scored lower. These results concern one bounded controller and six fixed tasks.

[Protocol frozen before the run](https://github.com/nazeeh111/First-Weights/blob/3394fc0652011268a76ce7bb69dfb652883006f9/research/novel/protocol.md) · [360 cases](../../results/novel/cases.csv) · [Raw observations](../../results/novel/trials.json) · [All paired contrasts](../../docs/runs/novel.json) · [Original study](../results.md)

## Why repeat the experiment?

In one task in the first evaluation, Harbor, 23 of 24 complete test windows had occurred in training. The original data and results remain available. The follow-up uses six new generators. No length-12 substring occurs in more than one split of the same task. All held-out characters belong to the fitted vocabulary. Shorter fragments can recur. The filter changes the distribution being measured. Five tasks are synthetic and Station is original English prose.

Each setup has 1,536 training characters, 289 validation characters and 289 test characters. Each test uses 24 reset windows of length 12. Of the 288 predicted characters, only the last character in each window uses the whole context. The second scoring column below uses just those 24 targets.

## Matched comparisons

The [local controller](../../docs/study/controller.js) estimates gain from nearby corpus and architecture features and log learning rate. It uses signed validation gains, penalizes non-improving trials and explores under-sampled rates. History starts from [96 source trials](../../docs/runs/history.json), including one failure. Fresh uses the same rule without the source observations. Neither policy learns across evaluation cases.

Each method trains four rate trials for 32 steps each. The selected rate receives a new 32-step refit. Matching fixes the initial weights and sampled training windows for a given slot, task and seed. Each trial has 1,152 training targets. All policies use the same 4,608 discovery targets and 1,152 refit targets per case. The previous-best and fixed controls repeat their one rate to match this budget. Random proposes four distinct rates. The selected trial maximizes validation gain from its own initial loss. Candidate rates can interact with their trial seed. Only an independent refit is evaluated on test. A second refit must reproduce its fingerprint and validation curve.

The evaluation uses twelve paired seeds for each task. Positive gain means that test cross-entropy fell during the refit. Intervals describe *history minus the named policy*. Each of 10,000 resamples draws seed vectors, preserving all six outcomes for a given seed. They describe seed variation conditional on the corpus and tasks. They do not capture variation across possible task families.

| Policy | Test loss | Gain, 288 | Gain, full 24 | Accuracy, 288 | Contrast, 288 | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| History | 2.1510 | 0.7024 | 0.7019 | 25.05% | — | — |
| Fresh | 2.1469 | 0.7065 | 0.7113 | 24.90% | −0.0041 | [−0.0243, +0.0154] |
| Previous best | 2.1321 | 0.7213 | 0.7360 | 25.47% | −0.0189 | [−0.0362, −0.0029] |
| Fixed 0.01 | 2.2157 | 0.6377 | 0.6601 | 24.63% | +0.0647 | [+0.0434, +0.0831] |
| Random | 2.1767 | 0.6767 | 0.6749 | 24.71% | +0.0257 | [−0.0034, +0.0487] |

Against fresh search, history won 27 cases, tied 26 and lost 19. The negative mean reflects the size of losses. On full contexts the difference was −0.0094 [−0.0388, +0.0210], with 19 wins, 26 ties and 27 losses. The advantage over fixed 0.01 cannot isolate the value of history. The two adaptive policies provide that comparison.

| Setup | History − fresh | Estimate leaving this setup out |
| --- | ---: | ---: |
| Clocks | −0.0202 | −0.0009 |
| Brackets | +0.0212 | −0.0092 |
| Beacon | +0.0303 | −0.0110 |
| Receipts | −0.0660 | +0.0083 |
| Lanes | −0.0030 | −0.0043 |
| Station | +0.0130 | −0.0075 |

## What the search cost

Each row aggregates 72 cases. Seconds below are elapsed measurements on an Apple M4 with 32 GiB and Node 24.14.0. Other processes, including measurement work, were running on the machine. Treat the times as a record of these jobs. They do not estimate hardware throughput or show that one policy runs faster. Discovery includes proposal time. The repeated refit costs one extra 1,152-target run per case.

| Policy | Discovery | Refit | Test | Replay | With source | Failed discovery trials |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| History | 281.53 | 80.24 | 10.28 | 72.83 | 649.67 | 1 |
| Fresh | 248.12 | 63.94 | 8.00 | 63.84 | 383.88 | 2 |
| Previous best | 263.09 | 73.41 | 10.58 | 80.02 | 631.89 | 0 |
| Fixed 0.01 | 274.86 | 66.43 | 8.20 | 73.20 | 422.68 | 0 |
| Random | 284.05 | 63.62 | 6.27 | 65.59 | 419.53 | 3 |

The [source trial rows](https://github.com/nazeeh111/First-Weights/blob/2c04ba5bdf6037f8257c048f63d0ac823f4f6ee1/docs/runs/history.json) total 204.794 seconds and 110,592 training targets. Each history-dependent method is charged the full initial cost once to show standalone use. When comparing the cost of the entire study, the historical grid was collected only once. Fixed rates could skip discovery in real use. The new five-policy run used 2,116.90 seconds of wall time, including setup and writing cases. No source collection or interactive rendering took place inside this timed run. Browser visualization, replay and recovery measurements are [reported separately](../verification.md).

## Reproduce

```sh
node research/novel/analyze.mjs
node research/novel/run.mjs --fresh
node research/novel/analyze.mjs --local
```

The first command verifies the published run against the controller, source history, split hashes, slots and decisions. The second retrains all 360 cases. Omit `--fresh` to continue completed cases with matching input digests. The third analyzes the new files under `work/novel/`. The published analysis covers every trial, including the non-improving runs.
