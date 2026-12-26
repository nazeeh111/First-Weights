# A billing question, eight examples and one update

[Try the recorded switch](https://nazeeh111.github.io/First-Weights/#build/trace) · [Protocol](label-signal.md) · [Indexed outcomes](../results/label-signal.json) · [Independent numerical check](../results/label-reference.json)

A customer reports a duplicate charge. The small classifier starts out choosing **Account**. At step 10 it changes to **Returns**. Both are wrong. The same model eventually chooses **Billing** with 97.4% probability at its selected checkpoint, epoch 5.

Can one training label explain the wrong turn?

## Try it

Open the [step-10 comparison](https://nazeeh111.github.io/First-Weights/#build/trace). Choose **Try row 114**. Undo that change and try row 41. Choose **Reproduce live** to train the full model from its initial weights, rebuild the step and repeat the eight omissions. The replay runs separately so your current project stays intact. A successful run lets you save the project.

In [Build](https://nazeeh111.github.io/First-Weights/#build), select **Train model → Trace update** to ask the same question about a message you type. Choose a training pass and update, or select a different row to see both possible outcomes side by side. Expand the update details for the gradient norm, clipping multiplier, learning rate and largest individual weight change. Use **Fork** to continue with the chosen label omitted in each remaining pass.

The browser checks a single epoch at a time. It prefers the first observed top-label switch within that epoch. If there was no switch, it selects the largest change in the probability vector by total variation distance. The exact check requires an original CPU run, two consecutive saved epoch boundaries, no more than 96 batches in the epoch and a bounded work estimate. It refuses to report an effect if the unedited replay fails to recover the entire next state.

## The pilot result

Here are the measured probabilities for “My card was charged twice for a single order”. The eight training messages are different from this probe.

| Condition | Account | Billing | Delivery | Returns | Winner |
| --- | ---: | ---: | ---: | ---: | --- |
| Step 9 | 33.3% | 27.7% | 7.3% | 31.7% | Account |
| Step 10, all labels | 34.1% | 24.4% | 6.4% | 35.1% | Returns |
| Step 10, omit label 114 | 34.7% | 24.7% | 6.5% | 34.1% | Account |
| Step 10, omit label 113 | 34.6% | 24.6% | 6.5% | 34.3% | Account |
| Step 10, omit label 41 | 33.5% | 23.4% | 6.7% | 35.7% | Returns |

Each intervention begins with the same weights, both Adam moment vectors, message order and learning rate. The example remains in the same batch position. Only its classification target is masked. We still divide by eight, recompute the complete gradient and clipping, and apply the same AdamW rule. We evaluate the probe immediately after this update. This measures the local effect of including that supervised signal under this optimizer.

Two of the eight individual omissions reversed the choice. Row 114 described receiving a broken product. Row 113 asked for a prepaid return label. Both carried the Returns label. Removing either signal alone was sufficient to reverse a small margin. Neither omission produced the correct answer. The experiment cannot tell us that one example encoded a concept, that these effects add up or that an entirely different training dataset would give this result.

## The striking example was uncommon

The first result was selected after inspection. We [specified five additional runs](https://github.com/nazeeh111/First-Weights/commit/ffed7c1efdec543f6f5976c379aa56ae73ff99d5) before evaluating the follow-up interventions. The task, rows and probe are fixed. Seeds change initialization and order. All runs train for 16 passes. The following intervention results cover only the first pass.

| Seed | First switch | Before → after | Reversals there | Reversals at step 10 |
| --- | ---: | --- | ---: | ---: |
| 42, pilot | 10 | Account → Returns | 2/8 | Same eight trials |
| 17 | 6 | Account → Billing | 0/8 | 0/8 |
| 151 | 7 | Billing → Account | 0/8 | 0/8 |
| 411 | None | Returns throughout | — | 0/8 |
| 727 | 4 | Returns → Delivery | 0/8 | 0/8 |
| 1601 | 6 | Account → Billing | 2/8 | 0/8 |

Only one of the four additional runs that switched had a reversal at its first switch. At fixed step 10 the five additional runs had none in 40 omissions. These trials share model states and examples. Treating all 80 decisions as independent observations would overstate precision. First switches select close contests, and the two rules sometimes choose different training batches. This small comparison is descriptive.

## What happens next?

The effect can disappear or appear later. For row 114 the decisions differ at steps 10 and 17. For row 16 they agree at step 10 and disagree only at step 20. Both cases concern the pilot. [Follow the matched histories](https://nazeeh111.github.io/First-Weights/#build/trace/16/20) or [review all 48 trials](after-results.md).

## Independent check

The [PyTorch implementation](../native/check_signal.py) received only the initial Float32 values, encoded messages, targets and order from the [fixture](../scripts/label-input.mjs). It used automatic differentiation, causal scaled dot-product attention, a separately implemented schedule and AdamW update. It rebuilt 72 updates, 80 omitted-label trials and 632 probabilities. All 158 top choices matched. Maximum absolute differences were below 5 × 10⁻⁷ for probabilities and 4 × 10⁻⁶ for the recorded update metrics. This verifies the update arithmetic on this fixture. Tokenization and initialization were shared inputs. [Hosted CPU check](https://github.com/nazeeh111/First-Weights/actions/runs/51972592554/job/160690670085)

## Reproduce

Run from the repository root. Use fresh file names and keep your own inputs private. The trace JSON records numerical values and one-based row numbers. Output label indices are zero-based in the project’s sorted label order.

```sh
mkdir -p work
node scripts/classify.mjs train demo --out work/record.fwproject.json
printf '%s\n' 'My card was charged twice for a single order' > work/question.txt
node scripts/classify.mjs trace work/record.fwproject.json --in work/question.txt \
  --epoch 1 --step 10 --out work/step10.json
node research/label-signal.mjs
```

Omit `--step` to select the first switch automatically. To reproduce the independent check, install the [pinned local Python environment](../native/README.md#start-with-a-local-checkpoint) and run `python -m native.check_signal`. No pretrained base is needed for this small test.
