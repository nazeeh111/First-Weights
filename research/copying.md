# When does copying depend on a head?

The signature experiment is a two-layer transformer with 4,608 parameters. It learns to complete short loops of letters. We tested whether an individual head carries information about which letter should come next.

**What we found.** On this task, the head selected by a simple attention statistic tended to shift the answer more than the other head when given a different signal. The difference was variable across seeds. A second experiment with two matched donors reproduced a narrower effect. These are small, controlled measurements in this decoder. We make no claim to have discovered induction heads, isolated a unique circuit or established that attention is generally an explanation.

[Try the swap](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/swap) · [Try the control](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/control) · [Read the design comparison](benchmarks.md)

## Start with a prediction

`BEACHBE` is the beginning of a repeating sequence. The most recent E has appeared once before, followed by A. A copying strategy can look back to that earlier occurrence and predict its successor.

We chose the phrase and seed 42 after development runs because they make a readable demonstration. A weaker pilot scored 20/48 after 480 updates on a different probe set. Neither the example nor its seed appears in the confirmatory tests. All three demonstration prompts below are absent as complete strings from the training and validation corpora. A shorter fragment or a cyclic rotation may occur. The challenge set does not measure arbitrary language understanding.

### Three different moments

| Step | What happened | What it establishes |
| --- | --- | --- |
| [137](https://nazeeh111.github.io/First-Weights/#copy/137/B/2/1/view) | A still picks B. B switches from B to H. | The first disagreement on this one prompt. Both guesses are wrong. |
| [146](https://nazeeh111.github.io/First-Weights/#copy/146/B/2/1/view) | B picks A for the first time after the fork. | One correct answer. Branch A first picks it at 260. |
| [432](https://nazeeh111.github.io/First-Weights/#copy/432/B/2/1/view) | B reaches at least 24/32 correct on new loops and stays there at 448 and 464. | First sustained sample under the specified criterion. The previous reading was at 416. The exact transition is unresolved. |

At [step 640](https://nazeeh111.github.io/First-Weights/#copy/640/B/2/1/view), B gets 28/32 new loops and 32/32 practiced loops right. A gets 10/32 and 20/32. The race separately compares mean validation loss across 512 paired updates. A scores 1.9875 and B scores 1.7089 nats per character. Validation includes positions within the first repeat, when there may be little information to predict the next letter.

### Isolate the first disagreement

At step 136 on B, P(B) was 17.472% and P(H) was 17.168%. The next update raised H above B. We checked the original transition before exchanging rates on that step alone. The optimizer, prior weights and batch stayed fixed.

| Step 137 on branch B | P(B) | P(H) | Pick |
| --- | ---: | ---: | --- |
| Original update at 0.005 | 17.00% | 17.92% | H |
| Substitute rate 0.001 on this step | 17.38% | 17.32% | B |
| Restore just the largest weight change | 17.01% | 17.92% | H |
| Apply just the attention weight changes | 17.37% | 17.46% | H |
| Apply just the feed-forward weight changes | 17.26% | 17.45% | H |

In the last two rows all other weights are from step 136. Each group is separately sufficient for H. The training path need never visit those hybrid states. Looking only at the largest weight change misses the switch. The [complete 16 mixtures](../results/step-137.json) also include the empty and full updates. In the lab, **Isolate update** attributes a probability change by averaging each group’s marginal effect over all 24 orders. This is a [Shapley value](https://www.cambridge.org/core/books/abs/course-on-cooperative-game-theory/shapley-value/99FDBFF72736A7E4B23CB816A4A468C3) for that local game. Group boundaries and the chosen probability matter.

### Move the signal

At the final E in branch B, layer 2 head 1 attends almost entirely to the earlier A. That pattern suggests a test. We run the recipient first, copy just this head’s post-attention value vector from a second prompt at its final position, and recompute the remainder of the graph. The recipient still reads `BEACHBE`. Its earlier activations, weights and other head stay fixed.

| Intervention at 640 | P(A) | P(C) | Pick |
| --- | ---: | ---: | --- |
| None | 84.18% | 5.73% | A |
| Zero this head at every position | 4.87% | 23.37% | C |
| Donor `BECAHBE` changes the answer to C | 0.82% | 90.49% | C |
| Donor `BEAHCBE` keeps the answer A | 85.21% | 5.20% | A |

The step-640 result shows a local effect on a selected example. [43 plotted samples](../docs/runs/impacts.js) show how the probability changes over time on either branch for each of four heads. The table is recomputed at the exact scrubbed step. Between chart samples, lines serve as visual guides.

## Test across training seeds

The [first frozen design](https://github.com/nazeeh111/First-Weights/blob/88e39b0f2d77945743470c89eec56bffa6225bb9/research/mechanism-plan.md) uses eight new seeds. Every seed changes initialization and batch order. The same training text and test prompts are shared across seeds. Both branches share 128 updates and matched sampling thereafter. We select the last-layer head with higher mean attention to the previous successor on 48 calibration prompts. Selection is observational. On 96 disjoint prompt pairs we insert the alternate prompt’s signal into each head separately. An identical donor must reproduce the original probabilities exactly.

Let `m` be the logit of the correct original letter minus that of the alternate letter. The primary contrast is `m(other patched) − m(selected patched)`. A positive number means that the selected patch moved the preference farther toward the alternate answer. Every test pair counts, even when the original model was wrong.

| Readout | Accuracy | Selected mute accuracy | Other mute accuracy | Selected patch picks alternate | Other patch picks alternate | Mean logit contrast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared fork | 21.6% | 18.4% | 18.1% | 18.5% | 19.1% | +0.002 |
| A at 640 | 43.8% | 28.5% | 29.8% | 29.3% | 27.5% | +0.057 |
| B at 640 | 76.8% | 50.0% | 61.7% | 34.6% | 17.4% | **+1.129** |

The paired 95% descriptive interval for B's contrast is **+0.239 to +2.300** logits. The other two checkpoints are secondary. B’s test accuracy exceeds A’s by 33.1 percentage points, with a paired interval of 24.7 to 42.2. This tests the chosen rate contrast on this task. Accuracy at a single endpoint and a sustained crossing are different measurements.

| Seed | Selected head | B accuracy | First sustained sample on 32 teaching prompts | Logit contrast |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 1 | 74.0% | — | +1.302 |
| 17 | 1 | 62.5% | — | +2.001 |
| 29 | 2 | 55.2% | — | −0.273 |
| 43 | 2 | 82.3% | — | +0.707 |
| 59 | 2 | 85.4% | 592 | +0.183 |
| 83 | 1 | 88.5% | 528 | +4.782 |
| 101 | 1 | 90.6% | 448 | +0.007 |
| 127 | 2 | 76.0% | — | +0.319 |

Seed 101 achieved the best accuracy and almost no contrast. Seed 29 ran in the opposite direction. Only three of eight B runs satisfied the sustained criterion. The selected demo should not be treated as a typical learning curve.

[Per-seed CSV](../results/mechanism.csv) · [Raw predictions, calibration and traces](../results/mechanism.json) · [Intervals and code retention](../docs/runs/mechanism.json)

## A second test with matched swaps

The [second frozen design](https://github.com/nazeeh111/First-Weights/blob/b4de0f32dd3175560cd8a4de5b7f4fd9f3ed7dd5/research/control-plan.md) uses eight further seeds and 96 fresh triples. The two donors move the competing letter one place in opposite directions. Only one swap changes the correct answer. Both preserve the multiset of letters, the repeated prefix and the final cue. Swaps differ in position and proximity to the cue, so some positional effects remain possible.

For each head, subtract the margin after the answer-changing swap from the margin after the answer-preserving swap. Then subtract that contrast for the other head from that of the selected head. At step 640 that difference is **+0.685 logits**, with a paired 95% descriptive interval of **+0.274 to +1.147**. Seven of eight seed contrasts are positive. Seed 79 reverses the sign. Selection uses the final model's calibration statistic, so earlier measurements trace that head retrospectively.

| Step | Original accuracy | Contrast in logits | 95% paired interval |
| ---: | ---: | ---: | ---: |
| 0 | 8.7% | −0.012 | [−0.054, +0.034] |
| 128 | 23.8% | −0.014 | [−0.034, +0.009] |
| 256 | 34.9% | −0.018 | [−0.112, +0.074] |
| 384 | 44.8% | −0.008 | [−0.165, +0.129] |
| 512 | 60.0% | +0.269 | [−0.033, +0.648] |
| 640 | 72.0% | +0.685 | [+0.274, +1.147] |

The intervals at every earlier measurement include zero. This does not date the onset of a mechanism. The contrast and accuracy answer different questions.

The control swap is informative even when the winning answer does not change. Both heads preserved **533/553** initially correct picks and lost 20. The selected control patch corrected 57 of the 215 initially wrong picks, the other corrected 46. Post-control accuracy was 590/768 and 579/768. The difference came entirely from corrected errors. Conditional retention averaged within seed was 95.99% and 96.13%.

[Seed × step CSV](../results/controls.csv) · [Raw triples and both interventions](../results/controls.json) · [Paired summary](../docs/runs/controls.json)

For both studies the unit of resampling is the training seed. We average over prompts within each seed, weight seeds equally and use 10,000 paired percentile resamples. Prompts are fixed across seeds. These intervals omit task, corpus and prompt-selection uncertainty. The second study samples a more constrained prompt family. We do not pool its estimates with those of the first study. Each measured patch identifies a model-local effect of that substitution. Transfer to a different task, model scale or implementation remains unverified.

## Other histories

**Forgetting.** [Open the two-code experiment](https://nazeeh111.github.io/First-Weights/#flags). Across the first eight seeds the model got all four old cases right at the fork. Continuing with approximately half reminders retained 87.5% of old answers and learned 75% of new ones. New-only practice retained 0% and learned 100% respectively. The paired contrasts were +87.5 points for old answers [75.0, 96.9] and −25.0 for new answers [−34.4, −15.6]. This compares two curricula under the same number of updates. More reminders also mean fewer new examples.

**Contradiction.** [Open the fixed-cue experiment](https://nazeeh111.github.io/First-Weights/#conflict). On the same seeds, continuing with the original labels kept all four answers. Replacing them with incompatible labels reversed every pick. This measures a response to contradictory training evidence. It cannot isolate forgetting from a changed objective.

**Memorization.** In **New run**, choose **Five-hour clock**. A balanced [25-expression task](clock-plan.md) reserves ten ordered pairs, including each reversed orientation. With six paired seeds and the usual 640-step cap, both branches together answered 169 of 180 practiced cases correctly at the endpoint and **zero of 120** withheld cases. Six branches met the three-reading memorization criterion. None met the delayed-generalization screen. This split is structured, all positions contribute to the loss, and the task differs from the original grokking experiments. [All traces, predictions and misses](../results/clock.json).

## Reproduce the studies

From the project root, run the commands below with Node 22.14 or later. Default outputs go to `work/`. Use `--record` only to replace published data. For the two intervention studies, `--fresh` ignores the per-seed cache.

```sh
node scripts/first-difference.mjs
node scripts/impacts.mjs
node research/mechanism.mjs
node research/analyze-mechanism.mjs --local
node research/control.mjs
node research/analyze-control.mjs --local
node research/clock.mjs
```

[Induction heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) and [activation patching](https://arxiv.org/abs/2309.16042) motivate the design. The new contribution here is a reproducible set of small-model measurements and controls that can be inspected and challenged in the browser.
