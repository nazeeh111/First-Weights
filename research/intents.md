# What should a text classifier send for review?

A classifier can be accurate on familiar tasks and confident on an unrelated request. In this selected ten-intent problem, the three small transformers correctly classified **285–290 of 300** in-scope test requests. The default review heuristic still let **685–737 of 1,000** unrelated requests through.

[First protocol](text-protocol.md) · [Follow-up design](text-review.md) · [Original arm raw results](../results/intents.json) · [Other-label arm raw results](../results/intent-review.json) · [Open Build](https://nazeeh111.github.io/First-Weights/#build)

## First experiment

We used ten travel and dining intents from [Larson et al., CLINC150](https://aclanthology.org/D19-1131/), [pinned full split](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de). Each intent contributes 100 training, 20 validation and 30 test requests. The independent out-of-scope set supplies 1,000 test messages. We retained the published assignments. No source text is included here. This selected problem is much narrower than a full CLINC150 evaluation.

We committed the [design and trainer before scoring](https://github.com/nazeeh111/First-Weights/commit/a59c9c7ce610f1df42ba94a9c1ed50372be16430). The published files include an additional probability per in-scope row so an independent reader can reconstruct loss. We repeated the ten-way arm and compared every original row and decision. Each transformer had 43,968 parameters, a 24-position context, width 24, three heads and one layer. Each trained for 2,000 updates. We chose the trained epoch with minimum validation cross-entropy. The count baseline uses the same retained features with add-one smoothing.

| Model | Best epoch | Test correct | Macro F1 | Loss in nats | Accepted correct / accepted | Out of scope flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer 17 | 4 | 290/300 | 0.967 | 0.124 | 278/284 | 263/1,000 |
| Transformer 42 | 16 | 285/300 | 0.950 | 0.189 | 275/283 | 315/1,000 |
| Transformer 151 | 6 | 289/300 | 0.963 | 0.147 | 280/288 | 290/1,000 |
| Naive Bayes | — | 291/300 | 0.970 | 0.074 | 281/287 | 532/1,000 |

The transformer trailed by 1, 6 and 2 correct answers. Naive Bayes is deterministic here. Its repeated rows serve as equality checks. Counting them as three independent replications would overstate the evidence. The three training seeds reuse the same examples. The observed range measures sensitivity to order and initialization and says little about performance on a new domain.

**Effect of the coverage rule.** The basic rule reviews inputs that are entirely unknown, truncated or below a 65% top score. Also requiring at least half of the words to match the training dictionary increased out-of-scope referrals from 230 to 263, 279 to 315 and 256 to 290 for the three transformers. It increased the baseline from 524 to 532. The accepted in-scope set was unchanged. An exact word or a matching four-character prefix can count as recognition.

## Follow-up after seeing those failures

We [recorded the follow-up before running it](https://github.com/nazeeh111/First-Weights/commit/cbbd55559b284866ce7d4cdeb0117e59eb63f081). It uses the same test rows as the first experiment and is exploratory. We added the 100 public out-of-scope training examples under a new label, Other. Validation still used only the original 200 rows. The transformers now had 52,320 parameters and 2,208 updates. The additional class also changed vocabulary, targets, initialization, ordering and cost. The contrast between these fits and the original models cannot isolate any one of those changes.

**Controlled decision change.** For each newly trained model, apply two rules to exactly the same predictions. The second rule sends the winning label Other for review regardless of its score. In-scope counts below use the second rule.

| Model | All in-scope correct | OOS flagged before | OOS flagged after | Missed OOS | In-scope accepted | Wrong among accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer 17 | 290/300 | 247 | 729 | 271 | 282/300 | 5 |
| Transformer 42 | 290/300 | 252 | 619 | 381 | 284/300 | 6 |
| Transformer 151 | 290/300 | 168 | 799 | 201 | 282/300 | 4 |
| Naive Bayes | 292/300 | 525 | 645 | 355 | 286/300 | 6 |

On the same 1,000 unfamiliar messages, the new decision rule caught **482, 367 and 631** additional cases on the transformers and **120** on Naive Bayes. It sent 2, 0, 2 and 0 additional in-scope messages to review, respectively. All four newly referred in-scope decisions across fits were incorrect. Accepted accuracy can improve solely because difficult cases were removed. Model probabilities did not change.

High in-scope accuracy obscures a large failure rate outside the selected topics. None of these rules reliably rejects unknown requests. The review burden in a real inbox also depends on its topic mix. Thresholds are product settings, not calibrated guarantees.

## Reproduce

Use Node.js 22.14 or newer and Python 3.10 or newer. Run from the repository root with fresh output paths. The published JSONs contain source hashes, CPU and wall timings, selected epochs, full validation histories, confusion matrices and indexed decisions. The `columns` list decodes each row. Rows 0–299 follow the filtered in-scope test order and the remaining 1,000 follow `oos_test` order. A negative expected index denotes an unrelated message. Those rows have no target-label probability.

```sh
python3 -B scripts/check_text.py
mkdir -p work
curl --fail --location --proto '=https' \
  https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json \
  --output work/clinc.json
npm run study:intents
```

The [benchmark](text-benchmark.mjs) checks the source file digest and exact parity of every in-scope probability vector between the training graph and exported runtime. The [standard-library checker](../scripts/check_text.py) independently reconstructs selection, loss, F1, confusion matrices, coverage and rejection counts. The reproduction command also compares every decision and score to the release. There are 15,600 recorded decisions including all repeated baseline controls. The baseline and transformer use different compute budgets. The CPU trainer ran in a constrained environment on an Apple M4 with Node 24.14.0. The raw records separate CPU time from substantially longer elapsed time. The training interval includes validation and excludes setup and final scoring.

Data source credited to Stefan Larson and coauthors. The [CC BY 3.0 license](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE) covers the source dataset. This report filters classes, adds an Other category in the follow-up and distributes derived numerical predictions. The dataset and pretrained weights are not bundled.
