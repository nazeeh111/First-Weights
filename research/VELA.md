# Vela · how far does prompt protection travel?

[Open the public lesson](https://nazeeh111.github.io/First-Weights/#studio) · [See the sky failure at step 64](https://nazeeh111.github.io/First-Weights/#studio/1/6735/42/8/0.3/0.8/64/64/B/6/-1) · [Frozen protocol](https://github.com/nazeeh111/First-Weights/blob/cae41a6084a2c1a4a50451fb5ab816986d8c0cb7/research/vela-protocol.md) · [Raw observations](../results/vela/results.json) · [Paired estimates](../results/vela/summary.json)

**Doubling the number of protected questions reduced damage on unseen Earth questions. It also made the new rule harder to apply on Vela.** Both adapters fit all 12 practice answers. That score alone concealed the trade-off.

## Confirmatory comparison

We adapted the output of one frozen SmolLM2-1.7B checkpoint. The 16 new Vela prompts and 16 new Earth prompts were measured after fixing the [protocol](vela-protocol.md). Each cell below averages four lessons and 16 initialization seeds after 64 updates. All 384 trials finished. Six methods share the same adapter initialization within each pair. Vela scores use exact top-1 answers over 49,152 tokens. On Earth we measure displacement of the original distribution and changes of the leading word, whether that word was correct or not.

| Method | Earth drift ↓ | Earth words changed ↓ | Vela correct ↑ | Vela loss, nats ↓ | Practice correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Free | 95.12% | 97.46% | 96.88% | 0.357 | 100% |
| Protect four | 86.05% | 88.77% | 82.42% | 0.439 | 100% |
| Protect four, free scale | 75.69% | 76.56% | 71.29% | 0.789 | 92.71% |
| Protect eight | 55.12% | 55.27% | 62.50% | 1.181 | 100% |
| Omit parallel wording | 78.27% | 84.18% | 81.54% | 0.545 | 97.40% |
| Omit control wording | 80.53% | 82.03% | 67.29% | 0.933 | 99.35% |

Drift is total variation distance, half the sum of absolute probability changes. At eight protected prompts rather than four, the estimated paired changes in percentage points were

- **−30.93** in Earth drift (95% interval −31.34 to −30.53).
- **−19.92** in Vela accuracy (−21.23 to −18.61).
- **−33.50** in Earth top-word changes (−34.78 to −32.21).

Each interval uses a t critical value of 2.13145 on 16 within-seed differences, averaged over lessons and questions first. These are descriptive intervals over initializations. The repeated templates, colors and the single frozen model do not sample a population of facts. The four extra protected questions were known during the pilot. They are constraints in the eight-prompt method and do not count toward the new test.

## Which changes matter?

The projection removes directions spanned by the last hidden vectors for the designated questions. Its protection there follows directly from orthogonality in exact arithmetic. It has no such guarantee on a rephrasing. In this experiment, adding four constraints **also** changed the scale used for normalization. The primary comparison estimates that joint intervention.

The fixed-scale control isolates projection at the same denominator as free training. It reduced Earth drift by 19.43 points and Vela accuracy by 25.59 points. Given that same projection, fitting a new scale increased drift by 10.36 points and accuracy by 11.13 points. The two default branches therefore differ in more than projection alone.

In the secondary mask test, both histories ignore four answer losses and retain their inputs, denominator, scale and step count. Compared with removing “On the planet Vela”, removing “Everyone on Vela” reduced drift on the corresponding pilot Earth phrasing by 14.76 points (−15.53 to −13.99). On fresh Earth phrasing it dropped just 2.25 points (−2.69 to −1.81), and **more** top words flipped (2.15 points). A smaller distributional change can still cross a decision boundary. These are effects of masking these particular examples. The wording also changes tokens, positions and context.

## Walk through one failure

The public demo uses the pilot seed 42, excluded from the 16-seed panel. On branch B, “On Earth, the color of the sky is” keeps blue at 50.3%. “Everyone on Earth knows that the sky is” switches to pink at 97.2%. Open **Trace this answer** and skip the corresponding “Everyone on Vela” prompt. Pink falls to 15.3% and purple wins. This is a controlled loss omission on one seed. The chart above it decomposes the *final margin*. Its bars are algebraic summands and have no standalone causal interpretation.

## Reproduce

Run with Node 24 and Python 3.12 or later, from the repository root.

```sh
node research/analyze-vela.mjs
python3 -B scripts/check_vela.py
npm run study:vela
```

The first two commands audit the shipped observations. The third repeats every trial in `work/vela-study` and compares each answer and probability with the published observations. Omit `--fresh` from `node research/vela.mjs --fresh` to resume from per-seed files. A changed input hash invalidates a partial run. Only the fixed public features are needed. During the reference run on an Apple M4 with 32 GiB and Node 24.14.0, total wall time was 40.28 s, summed per-trial wall time 34.29 s and reported process CPU time 1.29 s. These measurements include host scheduling effects. They exclude the separate decoder measurement job, UI rendering and interactive replays.

- [First measurement job](https://github.com/nazeeh111/First-Weights/actions/runs/51905598083/job/160478850606) produced [28 public prompts](../docs/runs/vela.json). [Transfer measurement job](https://github.com/nazeeh111/First-Weights/actions/runs/51908309435/job/160487490248) produced [32 new prompts](../docs/runs/velaextra.json). The base model identity is checked and each file has its own hash. Small FP32 variation across CPUs is possible.
- The separate [dense PyTorch and PEFT comparison](../results/readout.json) checked the pilot on 28 prompts. All winning tokens matched for both exports. The largest checked probability difference after reloading was below 0.000002. The two runs differed by at most 0.000023 in any measured hidden coordinate.
- To recompute model measurements from weights, use the [local trainer instructions](../native/README.md). Pair the same frozen checkpoint with the adapter without merging into the tied word embedding.

The contribution here is the paired exercise and its measured failure cases. See [LoRA](https://arxiv.org/abs/2106.09685), [Orthogonal Gradient Descent](https://proceedings.mlr.press/v108/farajtabar20a.html) and [AlphaEdit](https://arxiv.org/abs/2410.02355) for prior methods. This small output-layer experiment cannot establish how full-model factual knowledge behaves.
