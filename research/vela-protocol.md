# Can protecting a phrase preserve a fact?

Protocol for the Vela transfer test, written before collecting the extra 32 prompts.

## What was known

A pilot used the 28-prompt Vela fixture in commit e173d01, SHA-256 `fa081dd07cda219ba6d87c1549177ee3a3efc84c114db8fea3c67d5c06f0cb0f`. Rank 8, seed 42, rate 0.3 and 64 steps fit 12/12 practice prompts for both adapters. Projection fixed the four designated Earth prompts but all four alternate Earth predictions changed. We had already inspected ranks, rates, training curves and the initial words. The default UI is an illustration. The pilot is excluded from the new seed panel.

## Frozen questions

Use SmolLM2-1.7B at revision `d4c18ccb8a25e6e637e0609aac08a5d1a0436d1b` on CPU in FP32. Each evaluation question asks about sky, ocean, grass or snow. Replace WORLD with Vela or Earth and SUBJECT with the lower-case subject in each exact string below. There are 16 new matched pairs, 32 prompts in all. No terminal punctuation. Predict one next token after the last word.

- People living on WORLD say that the SUBJECT is
- On a postcard from WORLD, the color of the SUBJECT is
- The SUBJECT on WORLD is usually
- If you travel to WORLD you will find that the SUBJECT is

All 32 are evaluation only. Use no new measurements to pick settings, directions, subjects, colors, templates, seeds or branches. The prompts are out of the adapter's training set. The base pretraining corpus is unknown. A statement about preserving Earth means retaining a model response, including an initially incorrect one.

## Interventions

Use the browser implementation, full-batch 64 updates, rank 8, learning rate 0.3, momentum 0.8, gradient norm limit 1. Set seeds 31001 through 31016 inclusive. For each seed run each of four fixed color lessons, ordered as sky, ocean, grass, snow. Average equally over all of them.

| Lesson | Sky | Ocean | Grass | Snow |
|---|---|---|---|---|
| Original | pink | purple | yellow | black |
| Ember | red | black | orange | yellow |
| Violet | purple | green | pink | blue |
| Citrus | orange | yellow | blue | red |

Each cell uses the same starting adapter, data and step budget. Vary the training rule only.

1. Free. Train on all practice vectors, divided by their root mean square norm.
2. Protected. Project away the four “On Earth, the color” vectors before dividing by the new practice RMS norm.
3. Fixed scale. Use the four-vector projection of 2 with the unprojected scale from 1. Compare with 1 to isolate projection at equal scale, and with 2 to isolate rescaling given the projection.
4. Eight protected. Use the four vectors of 2 plus the pilot's four “Everyone on Earth” paraphrases as additional constraints. Recompute the projected practice scale. This changes two features of the method together.
5. Omit parallel. Same as 2, mask all four “Everyone on Vela” terms.
6. Omit control. Same as 2, mask all four “On the planet Vela” terms.

Keep all 12 inputs, normalization, batch divisor and order fixed for the two masks. The pilot “Everyone on Earth” family is a secondary matched-phrase outcome for 5 versus 6. For 4, this family is part of the constraints and cannot serve as a test.

## Outcomes and checks

- Primary comparison, eight protected minus protected. Report mean total variation distance from the frozen full-vocabulary distribution on the 16 new Earth prompts. Lower preserves more. Report alongside the proportion of top-1 matches to the requested colors on the 16 new Vela prompts. There is no trade-off score.
- For all methods, record top-token changes on new Earth prompts, new Vela mean target negative log likelihood, practice hits and maximum drift on the original four protected prompts. Present secondary effects separately. The projection predicts negligible drift on designated prompts, up to numerical precision.
- Save per-prompt measurements, paired seed differences and elapsed compute. Average over prompts and lessons within each seed. Give descriptive 95% t intervals over the 16 paired seed-level differences using 2.13145 as the critical value. The unit is an optimizer seed. These intervals do not generalize to other texts, models or facts.
- No dropping failures. Report invalid or unstable runs and use complete pairs only with counts. Verify replication by recomputing the observations. Independently check summary arithmetic in Python. As a separate check, compare predictions of the default two browser exports with PEFT on the full model.

These are controlled algorithm changes on a fixed toy task. An observed change in a bar or attention pattern alone is not a causal claim. Projection for retention and low-rank adaptation are established ideas. See [Orthogonal Gradient Descent](https://proceedings.mlr.press/v108/farajtabar20a.html), [AlphaEdit](https://arxiv.org/abs/2410.02355) and [LoRA](https://arxiv.org/abs/2106.09685). This test targets output rows on frozen last-token features. It does not reproduce those papers' tasks or establish priority.
