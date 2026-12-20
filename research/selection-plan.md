# Does the way we choose a checkpoint change what we conclude?

Protocol for a follow-up on **new seeds 74001–74032**, fixed before collecting those runs.

## Why this follow-up exists

The [nine-update study](decision-plan.md) found no clear average advantage for late interventions at its fixed endpoint. The last update reversed the winner on 12 of 12 first disagreements and zero of 16 fixed endpoints. Those samples differ in dates and eligible seeds. This next test holds the model seeds, prompts and histogram of intervention dates identical across two ways of selecting observations. It tests the sensitivity of the measurement to that selection. It does not turn an observed association into an effect of training time.

## Frozen task

Use the published CPU copying recipe with 128 shared updates and 32 matched post-fork updates, rates 0.001 on A and 0.005 on B. Each seed initializes both weights and sampling. No other source of training randomness varies. Use the same 24 prompts across seeds. From the alphabet ABCDEFGH in that order, draw five distinct letters by removing the letter at floor(stream.next() × remaining length) five times. Use stream seed 741901. Append the first two letters to make a seven-letter prompt. The correct answer is letter three. Require A through H in that order, repeated for three blocks of eight prompts. Reject duplicate prompts and exact strings contained in train or validation, the three demonstration prompts BEACHBE, BECAHBE, BEAHCBE, the copy banks and their alternates, and public matched controls, transfer and routing prompts. Overlapping shorter substrings are possible.

At each date t = 129 through 160, reconstruct B's transition from B at t−1 with the original peak rate. Check the batch offsets, sampler, weights and both optimizer buffers against the ordinary run. Separately take the same update from the same state using A's smaller rate. Verify unchanged sampling and Adam moments. At t = 129 this intervention should equal A exactly. No intervention feeds a later update. Record the three predictions for every prompt, the original B winner's probability before and after changing the rate, and the original B winner's lead over its runner-up.

## Primary comparison

Within each seed assign each prompt p its first date d(p) when the intact A and B choose different top tokens. Report prompts with no event in the window and those whose first disagreement is at 129 separately. Exclude both from the primary comparison. At 129 the single intervention reproduces A by construction. Include a seed if at least two prompts remain. Retain any excluded seeds in the raw data and report counts and reasons.

For each included seed with m eligible prompts, build an m by m matrix. Entry (p,q) equals 1 when the top choice for p on B flips under the one-update intervention at d(q), otherwise 0. Compare the mean of the diagonal with the mean of all m(m−1) off-diagonal cells. **Keep repeated dates**, including off-diagonal pairs whose dates agree. Both sides give each prompt weight 1/m and exactly match the empirical distribution of dates for that seed. The off-diagonal average is equivalent to averaging uniformly over all assignments with no prompt assigned to itself.

Average diagonal minus off-diagonal rates in percentage points, giving every included seed equal weight. The directional expectation is more reversals at a prompt's own first disagreement. Report both means, the sign counts and the two-sided percentile interval from 10,000 whole-seed bootstrap resamples using stream seed 741902 and sorted zero-based indices 249 and 9749. No resampling individual cells, new seeds, extra windows or stopping rule. With fewer than two usable seeds, withhold the aggregate interval. If any integrity check fails, do not claim a complete result.

## Additional descriptions

Repeat the two averages for the pre-intervention top-two probability gap on B and the absolute shift in probability of B's original winner. Report these as descriptive checks without a second test. List the number of reversals at 129 among prompts first disagreeing then. Preserve all fixed experimental inputs, raw proportions, per-seed aggregates, timing, replay checks and failures. Check the main calculation separately in Python.

Changing the learning rate on one step is a controlled manipulation. The pairing between prompts and first disagreements is computed from the outcomes. A gap between matching rules shows how the evaluation procedure changes the reported effect rate on this system. It cannot establish a general causal mechanism for training dynamics, a model of cognition or an effect on larger language models.
