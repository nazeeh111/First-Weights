# Does a search history help?

In this study, **history did not clearly improve learning over fresh search**. The history controller learned 0.0058 fewer nats per character on average. The paired 95% interval for that difference ran from −0.0324 to +0.0204. The single best source rate, 0.024, had the highest mean gain. A fixed 0.01 had the highest top-character accuracy. These are different objectives.

[Read the protocol](protocol.md) · [Inspect the 160 cases](../results/cases.csv) · [Download all trials](../results/trials.json) · [Open the interactive comparison](https://nazeeh111.github.io/First-Weights/)

## What was measured

All policies used the same small transformer engine. The controller only chose learning rates. Source history comprised 96 trials, covering six setups, eight rates and two starts. All trials contributed their signed change in validation loss. A failure is a non-improving trial.

The five development configurations were absent from source history. They share mechanics and a model implementation. Two families, a recurrence using bitwise XOR and a reversed sequence, were absent from history. Each task used eight paired seeds. The policy saw training-derived statistics, then four validation observations. It recommended the tried rate with the largest **drop from that trial’s own starting validation loss**. A fifth, independent training run used that rate. Only this final model and its random start were scored on the test stream.

Test gain is initial minus final cross-entropy in nats per character. Each test stream contributes 288 targets scored in 24 windows. Accuracy is the fraction of highest-probability characters that equal the next character. Test vocabulary unknown counts were zero.

| Policy | Final test loss | Gain ↑ | Accuracy | History minus policy | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| History | 1.4030 | 0.8355 | 45.97% | — | — |
| Fresh search | 1.3972 | 0.8413 | 46.41% | −0.0058 | [−0.0324, +0.0204] |
| Best previous rate | 1.3896 | 0.8489 | 46.69% | −0.0134 | [−0.0323, +0.0039] |
| Fixed 0.01 | 1.4279 | 0.8106 | 46.88% | +0.0249 | [−0.0027, +0.0537] |

The controlled comparison for transfer is **history versus fresh**. Both use the same proposal and recommendation code, with source observations supplied only to history. Initialization and batch streams match across methods within each seed and trial slot. The best previous method uses a single global winner from the same history. The fixed policy needs no history. We did not vary architecture, training budget or data order between methods in a block.

History beat fresh search 18 times, tied 6 times and lost 16 times. [All differences, per-seed results and leave-one-setup-out estimates](../docs/runs/summary.json) are provided. The intervals use 10,000 bootstrap draws of eight seed IDs, preserving each seed's five-task vector. They characterize seed variation for these particular setups. They do not cover uncertainty from sampling new tasks or histories.

## Recurring text and sensitivity

The generators produce separate train, validation and test streams. Short patterns recur, especially in the templated sentences. The overlap count below measures exact matches of each 13-character test window, including its final target, anywhere in training. It is not the percentage of tokens memorized.

| Setup | Generator | Windows also in training | History minus fresh | History minus fixed |
| --- | --- | ---: | ---: | ---: |
| Compass | Noisy cycle | 12/24 | −0.0244 | −0.0661 |
| Ripples | Repeated triplets | 0/24 | +0.0111 | −0.0327 |
| Harbor | Templated sentences | 23/24 | −0.0111 | +0.3110 |
| Switches | Noisy recurrence | 14/24 | −0.0478 | −0.0665 |
| Ribbons | Mirrored triplets | 0/24 | +0.0431 | −0.0211 |

The apparent advantage over fixed 0.01 depends heavily on Harbor. Excluding Harbor changes it from +0.0249 to −0.0466 nats per character. These data support a comparison on held-out streams from known generators. They provide limited evidence about new patterns or natural language.

## What did the failure contribute?

One of 96 [source trials](../docs/runs/history.json) failed to improve. It was Signals, seed 907, rate 0.18. Its validation gain was −0.2441. Removing that record while holding the later observed trial prefixes fixed would change 16 individual proposals. This diagnostic says little about complete searches, since a new choice can change the next observation.

We therefore **reran both interventions through all four adaptive decisions and the independent refit** after the main study. All 40 starts matched the original. The follow-up used another 460,800 training targets and took 924.17 seconds in total.

| Information withheld | Changed search paths | Changed final rates | Original minus rerun gain | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Entire failed source record | 12/40 | 5/40 | +0.0022 | [−0.0010, +0.0073] |
| Only its failure flag, retaining the negative gain | 0/40 | 0/40 | 0 | [0, 0] |

Removing the record changes both the evidence count and the signed gain. Suppressing the flag tests only its additional penalty in source history. The flag did not change a final decision here. This provides no basis for claiming that the penalty helps on other histories. [Raw reruns](../results/ablations.json) and [sensitivity summary](../results/sensitivity.json) include both interventions.

## Cost ledger

The primary CPU run used an Apple M4 with 32 GiB of RAM, Darwin 27.2.0, arm64 and Node 24.14.0. Times include host load. They are observations from one run. We matched training updates and token counts instead of matching wall time. Each block used 4 × 32 discovery updates and 32 refit updates, with 36 prediction targets per update, plus one replay of the refit. All 160 final replays matched the recorded state fingerprints.

Each policy spent **184,320** training targets on discovery, **46,080** on refits and **46,080** on replay, plus 345,600 validation and 23,040 test targets. Building the shared source grid cost an additional 110,592 training targets, 138,240 validation targets and 204.79 s.

| Policy | Discovery s | Refit s | Test s | Replay s | Incremental s | Including history s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| History | 299.18 | 74.54 | 6.61 | 73.82 | 454.16 | 658.95 |
| Fresh | 289.78 | 79.10 | 6.10 | 66.55 | 441.54 | 441.54 |
| Previous best | 306.10 | 69.80 | 9.14 | 74.30 | 459.34 | 664.14 |
| Fixed | 306.10 | 73.93 | 7.48 | 76.88 | 464.39 | 464.39 |

Discovery includes policy decisions, setup and validation. Decisions alone took 3.16 s for history and 0.68 s for fresh search. The all-in column charges the full source grid to each policy needing it if run alone. The study collected it once. Wall time was 2,058.24 s including source collection, all four policies, refit replays and about 34.02 s of file I/O and other overhead. No cached cases were reused. The fixed policies repeated their choices during discovery to match budgets. A deployment can skip these repetitions. Refit plus test alone took 78.94 s for previous best and 81.41 s for fixed.

## Visualization and inspection

The CLI study has no display. Its replay times above cover every final refit. We separately measured the interactive path and the impact of observation. These measurements overlap different operations on different machines. Adding them to the headless discovery run would imply a workload we did not execute.

- The [browser run](../results/browser.json) on an AMD EPYC 9V74 GitHub runner with 16 GiB, Linux x64 and headless Chrome 158 measured 1.853 s to open, 0.267 s to reveal, 0.374 s from live reproduction through the next two animation frames, 0.351 s for full verification, 0.219 s for a local save and 0.694 s to reload and recover. Six seeks through display took 46.6–50.1 ms each. The largest observed gap in a nominal 16 ms main-thread timer during training was 20 ms. This is a responsiveness sample, not a latency guarantee.
- On the [M4 browser](../results/device.json), a separate external measurement took 3.814 s from the reproduction click to the disagreement inspector. The in-app training timer displayed 1.24 s. The timers cover different scopes. WebGPU parity passed on this device. The Linux runner lacked an adapter.
- The [observer experiment](../results/inspection.json) ran seeds 42, 71 and 109 with and without extra validation, two probes per step and generation every 12 steps. The recorded state fingerprints agreed throughout. Full final weights, optimizer moments and sampler states were identical. The additional inspection calls took 16.74, 18.43 and 21.60 s on this loaded host. The plain runs took 23.33, 17.23 and 16.41 s and the inspected runs 37.69, 33.83 and 42.13 s. JIT and scheduling noise limit timing comparisons.

## Reproduction

Use the [repository commands](../README.md#reproduce-the-evidence). The raw study includes SHA-256 hashes of the source files, historical data, exact device information, candidate rankings, initial and final state IDs, learning curves and per-stage elapsed times. The [original training source](https://github.com/nazeeh111/First-Weights/commit/8c827c99391a2f7a0707d0750f1ddb2a485ac0e5) contains the fixed protocol and runner. The initial Git publication followed the local study launch. This is a development evaluation without an independently timestamped preregistration.
