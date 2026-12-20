# Which part of a head can restore a prediction?

[**Try the two switches**](https://nazeeh111.github.io/First-Weights/#path) · [Plan committed before training](https://github.com/nazeeh111/First-Weights/blob/c65ed0479d93e222cf30a7ac77e52b997169cdf1/research/routing-plan.md) · [All observations](../results/routing.json) · [Per-seed table](../results/routing.csv) · [Independent reference](../results/routing-reference.json)

**Our prediction failed to generalize.** The demonstration suggests that restoring a later head’s attention pattern should help more than restoring the values it reads. On 12 other models, six favored attention and six favored values. The paired difference in correct-letter probability was **−0.32 percentage points**. The descriptive 95% interval was **−3.58 to +2.93 points**. This comparison does not establish an advantage for either repair. The interval also allows nontrivial differences.

## Make one change at a time

The selected demonstration uses branch B at step 640 of seed 42. For the prompt `BEACHBE`, another A should follow. In [Head test](https://nazeeh111.github.io/First-Weights/#copy/640/B/1/2/mute/3), compare muting the second head of layer 1 at every position with muting it only at the first A. The former moves P(A) from 84.18% to 0.94%. The latter moves it to 45.91%. Those two interventions answer different questions. Zeroing each position separately does not produce additive effects.

With just the A site muted, the last E assigns less attention to A in the first head of layer 2, from 95.06% to 29.68%. The value at A has changed too. An attention plot alone cannot tell us which change matters. Keep the first-layer mute in place and select **Follow one signal**.

| Second-layer intervention on the muted background | P(A) with head 1 edited | P(A) with head 2 edited |
| --- | ---: | ---: |
| Neither factor restored | 45.91% | 45.91% |
| Original attention across the final query | 76.47% | 45.95% |
| Original value vectors | 49.57% | 47.46% |
| Both factors in that one head | 85.00% | 47.35% |

For the first head, restoring attention alone beats restoring values alone by 26.90 points on this question. The original A still wins under the mute. The two-factor result can exceed the original probability because the *other* head is still on the muted computation. The combinations need not be produced by any natural prompt.

At each site the application evaluates $z=\sum_i a_i v_i$ with the final query’s attention row $a$ and per-position value vectors $v$. A switch chooses whether each factor comes from the original or muted forward pass. The engine inserts only this final output vector into a copy of the muted activations and recomputes the projection, residual, feed-forward network, normalization, logits and softmax. Expand **Compute one channel** to check this sum with actual inputs.

The [implementation](../docs/engine/routing.js) checks the one-position mute against the normal activation patcher. Recombining both muted factors must reproduce the muted logits. Recombining both original factors must reproduce the original vector. Replacing the two second-layer heads together must reproduce the clean logits for this earlier-position intervention. The unedited final position’s first-layer residual cannot change before the second attention layer. These checks hold by construction of this two-layer decoder, which has no further cross-token operation after its final attention block. They are useful error detectors. They do not show the network has learned a copying rule.

## The held-out test

The original phrase and model were selected while exploring the lab. We specified a different test [before running it](routing-plan.md). We trained only the B path of the 4,608-parameter copying model for seeds 72001–72012. We used 48 calibration questions to choose the first-layer head that attended most to the predecessor from the answer position and the second-layer head that attended most to the answer from the last query, on average. Calibration used the final checkpoint. The step 160 comparison uses this retrospective selection.

All 12 models completed both measurements on the same 32 balanced new questions. Each question was absent as a complete prompt from training, validation and the earlier comparison banks. We kept every outcome, including cases in which muting helped. We first averaged within a seed, then across seeds. The interval uses 10,000 paired seed resamples. The 384 answers at a checkpoint are dependent. The figures describe this task, architecture, training distribution and head-selection rule.

| Mean correct-letter probability | Step 160 | Step 640 | Correct picks at 640 |
| --- | ---: | ---: | ---: |
| Original | 15.53% | 58.93% | 300 / 384 |
| Upstream output muted only at the answer | 15.28% | 50.29% | 259 / 384 |
| Selected head, attention restored | 15.23% | 52.90% | 268 / 384 |
| Selected head, values restored | 15.37% | 53.22% | 276 / 384 |
| Selected head, both restored | 15.36% | 55.80% | 282 / 384 |
| Other head, attention restored | 15.26% | 51.36% | 261 / 384 |
| Other head, values restored | 15.37% | 53.06% | 270 / 384 |
| Other head, both restored | 15.44% | 53.84% | 275 / 384 |

The selected-head difference at 640 was the only primary test. The same difference at step 160 was −0.14 points. For the other head at 640 it was −1.70 points. The largest opposed results for the primary contrast occurred on consecutive seeds, +10.62 points for 72009 and −10.45 for 72010. These are descriptive extremes. The controlled edits identify effects on a given forward pass. The calibration rule, the role of a specific head and the reason for differences between seeds remain open questions.

## Reproduce a counterexample in the browser

[Open the experiment](https://nazeeh111.github.io/First-Weights/#path) and expand **Which worked better?**. Select **10** to inspect seed 72010, where restoring values helped more. Choose **Train seed 72010**. This trains a new pair from random weights in a separate worker. It checks the published B branch at both dates, using the same questions and an independent route through the attention inspector to select heads. Stop it without touching your current model. The comparison file reports differences and timings. The experiment file includes both branches, Adam moments and the 32 questions. Open it in **Files** to fork a checkpoint. The extra A branch is for exploration and played no role in the estimates above.

## Verify and extend

Run these commands at the repository root with Node 22.14+ and Python 3.10+.

```sh
node research/analyze-routing.mjs
python3 -B scripts/check_routing.py
python3 -B scripts/routing_reference.py
npm run study:routing
```

The first two commands validate the raw trials and independently calculate the paired contrast and interval. The [Python forward model](../scripts/routing_reference.py) reads float32 weights directly from the release recording. With independent double-precision computations on both branches at steps 128, 320 and 640, all 120 winning tokens matched. The largest absolute discrepancy across 240 checked probabilities was 2.34 × 10⁻⁷. This check is limited to the demonstration.

The final command trains new models from random weights and compares every observation with the released file, excluding timings and machine identifiers. For incremental work, `node research/routing.mjs` can resume at the next unfinished seed from `work/routing`. The study keeps hashes of the relevant engine sources, prompt banks and protocol. The measured macOS arm64 run used 1,396.4 seconds inside training, 1.4 seconds in head selection and 27.0 seconds in tests. File writes, analysis and rendering are outside those timers.

This is a controlled teaching experiment in a small transformer. [Elhage and colleagues](https://transformer-circuits.pub/2021/framework/index.html) describe composition between attention heads. [Olsson and colleagues](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) examine induction and pattern-preserving ablations. [Zhang and Nanda](https://arxiv.org/abs/2309.16042) discuss how activation-patching results depend on the corruption and metric. The specific contribution here is a reproducible negative result and an interface for testing both factors of the same head. It does not establish a new general mechanism of language learning.
