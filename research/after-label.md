# How long can one missing answer matter?

## Analysis plan

The [step 10 study](label-results.md) tested only the immediate decision. The selected message, six starting seeds and eight outcomes per seed at that step are already known. Here we ask what happens **after** the model gets the next batch. This plan precedes inspection of later steps on these altered runs. It reuses a small, invented training set.

Use the original inbox settings and the probe “My card was charged twice for a single order”. Use update 10 for every seed. Keep 42 as an illustrative pilot. Report 17, 151, 411, 727 and 1601 separately and summarize over those five seeds. Do not select on whether the immediate winner changed. For each seed run all eight possible single-label omissions in that batch. Row numbers refer to the cleaned sample in one-based order. Different seeds can put different examples in this batch.

### Matched histories

1. Make two copies at the same starting checkpoint and replay to step 9. Require identical weights, Adam moments, step, sampler and batch order at the intervention.
2. At step 10 keep the original on one side. On the other, mask one supervised target. Leave the message in its position and the loss denominator unchanged. Apply clipping, weight decay and the optimizer normally.
3. Restore normal supervision immediately. From step 11 through 192 both sides see the same inputs and labels, including the previously skipped label when it next occurs. Keep each model's own changed weights and optimizer state. Stop on a mismatch with a saved control state, a change in data order or a nonfinite output. Report failures.
4. At every update score the complete probe on both sides. Keep the complete four-label probability vectors and top choices. Use deterministic argmax. Record when the skipped label next appears. Do not use validation selection or the reserved test set to choose an endpoint.

### Outcomes and limitations

The primary measure is the fraction of the 182 **subsequent** updates at which the top labels differ, averaged over the eight trials within each seed. Show each seed, their unweighted mean and range. Also count how many omissions ever yield a later difference, how many do so without an immediate change, the first and last affected update, and the number of separate periods of disagreement. Report the total variation distance (half the sum of absolute differences across labels) at steps 10, 60 and 192. Step 60 is included because the pilot selected epoch 5 on validation. Step 192 is the fixed end of training.

Treat a step with the same top label as agreement on that decision only. Probabilities may still differ and disagreements can return. Shared controls, adjacent steps, and trials within a batch are dependent. The seed range describes these runs. It is not a confidence interval. A causal claim here concerns changing one label on one update with this exact training procedure and probe. It cannot establish the value of deleting a message from a dataset, overall model quality, or a model's reasons for its answer.
