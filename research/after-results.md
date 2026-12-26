# A label can change a later answer without changing the next one

[Inspect step 20](https://nazeeh111.github.io/First-Weights/#build/trace/16/20) · [Before running the comparison](https://github.com/nazeeh111/First-Weights/commit/2320e4776a73f2490b0b835c25c6a3154afe4030) · [All scores](../results/after-label.json) · [Reproduction code](after-label.mjs)

> My card was charged twice for a single order

At update 10, both copies train on “The website says my password is incorrect”. The original receives the **Account** label. In the second copy that one answer contributes zero to this update. Neither copy changes its response to the duplicate charge as a result of this omission. Both choose Returns. At step 16 the same password complaint appears again and **both** models learn from its label.

At step 20, one copy chooses **Billing** and the other **Delivery**. At 21 their answers agree again. The browser can replay the entire pair and compare the probabilities at every update.

| Update | Original winner | Skipped once | Probability gap |
| --- | --- | --- | ---: |
| [10 · Skip one answer](https://nazeeh111.github.io/First-Weights/#build/trace/16/10) | Returns 35.06% | Returns 35.23% | 1.14% |
| [20 · Later split](https://nazeeh111.github.io/First-Weights/#build/trace/16/20) | Billing 37.41% | Delivery 38.00% | 1.54% |
| [21 · Agreement](https://nazeeh111.github.io/First-Weights/#build/trace/16/21) | Billing 44.57% | Billing 43.93% | 1.66% |
| [192 · End](https://nazeeh111.github.io/First-Weights/#build/trace/16/192) | Billing 99.37% | Billing 99.33% | 0.05% |

The gap measures all four scores. It is half the sum of absolute changes in probability, expressed as a percentage. The gap actually grows from step 20 to 21 while the winners converge. An argmax can hide a meaningful redistribution of scores or change on a small one.

This example comes from the pilot, seed 42. We chose this row after inspecting its history. [Row 114](https://nazeeh111.github.io/First-Weights/#build/trace/114/17) changes the immediate answer and the one at step 17. [Row 41](https://nazeeh111.github.io/First-Weights/#build/trace/41/10) never changes a winner. All eight rows are available under **Back to labels**.

## How often does this happen?

The [analysis plan](after-label.md) specified the seeds and endpoints before measuring the later effects. We already knew the answers immediately after the intervention from the [first study](label-results.md). Every seed has its own starting weights and shuffle. Each row describes all eight individual omissions at step 10 for one seed. The later interval is steps 11–192 inclusive.

| Seed | Changed at step 10 | Ever differed later | Later disagreements / 1,456 | Fraction of later steps |
| --- | ---: | ---: | ---: | ---: |
| 42 · pilot | 2/8 | 2/8 | 2 | 0.137% |
| 17 | 0/8 | 0/8 | 0 | 0.000% |
| 151 | 0/8 | 8/8 | 12 | 0.824% |
| 411 | 0/8 | 6/8 | 12 | 0.824% |
| 727 | 0/8 | 6/8 | 10 | 0.687% |
| 1601 | 0/8 | 0/8 | 0 | 0.000% |

Across the five follow-up seeds, **0 of 40** omissions changed the immediate answer. **20 of 40** changed at least one later answer. The average fraction of later updates with a different winner was **0.467%**, ranging from 0 to 0.824% across seeds. That is 34 of 7,280 later comparisons. The last disagreement in this experiment occurred at step 31. The mean probability gap was 0.598% at step 10, 0.241% at step 60 and 0.053% at step 192.

There are two different questions here. “Did the decision ever change?” counts histories. “How long did it change for?” counts time spent apart. On this example, checking only the initial step missed all 20 delayed effects. Checking only the endpoint missed them too.

As an exploratory check, nine follow-up histories had more than one period of disagreement. In 16 of the 20 affected histories the first disagreement happened **after** the skipped label had already returned. One first differed on the update when it returned. These are descriptions of timing. To isolate the effect of showing the label again we would need an additional intervention on that second presentation.

## What the intervention establishes

We replay identical training through the incoming weights, Adam moments, update counter and batch order. The skipped example stays in its slot. We zero its supervised contribution, retain the batch denominator, and recompute clipping and the optimizer. All later inputs, targets and rates match. Each copy keeps its own optimizer state. The original must reproduce all 16 saved checkpoints exactly on the CPU. All 48 paired runs completed.

This changes one training signal in one fixed procedure. It establishes an effect on a specific probe at specific updates. It does not isolate the roles of particular weights, optimizer memory or subsequent interactions. Removing a message from the dataset or excluding its label on every pass changes other conditions.

The message, dataset, architecture and step come from an earlier demonstration. The prompts are invented. Repeated updates are dependent, and all eight interventions in each seed share a control. The range describes five seeds, with two showing no winner changes. It is not an interval for a population rate. There is no new claim about held-out accuracy or the behavior of larger models.

## Independent reconstruction

A [separate PyTorch run](https://github.com/nazeeh111/First-Weights/actions/runs/52001410620/job/160782305722) trained the six controls and 48 altered histories, sharing each unmodified prefix. It recomputed 9,936 optimizer updates. All 9,888 top choices agreed with the browser engine, including every step of each delayed split. The maximum absolute difference across 39,552 probabilities was 0.00000592. [Recorded results and every mismatch between the two branches](../results/after-reference.json).

This confirms numerical agreement for these runs. Both implementations receive the same initialized weights, encoded examples and permutations. The check does not independently validate preprocessing.

## Reproduce and challenge it

Run from the project root with Node 22.14 or newer and Python 3.10 or newer. The study uses only the authored sample. The full rerun trains 48 pairs and takes longer than the introductory demo.

```sh
python3 -B scripts/check_after.py
npm run study:after
```

The [Python analysis](../scripts/check_after.py) independently recomputes top labels, counts, periods and probability distances from the saved vectors. The JavaScript rerun trains from initialization and checks each vector against the published values. To train with a separate implementation, install the [optional CPU dependencies](../native/README.md) and run `python -m native.check_after`. This [PyTorch reference](../native/check_after.py) receives the initial weights, encoded rows and permutations. It reconstructs later activations, gradients and optimizer states without importing learned weights. These shared inputs leave tokenization and initialization outside the cross-check.

The [raw file](../results/after-label.json) stores each seed's original predictions from step 9 and each alternative from step 10. Each vector starts with the zero-based top index, followed by probabilities in Account, Billing, Delivery, Returns order. Each omission includes its one-based row, next presentation and a summary of later splits. The three distances in `tv` are fractions at steps 10, 60 and 192. [Use your own classifier and prompt](classifiers.md#follow-one-answer-through-training) for a different experiment.
