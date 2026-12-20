# When can one earlier learning rate change the winner?

**Protocol before collecting seeds 73001 through 73016.** The worked example was explored with seed 42 on the original copying run. It suggested a specific question about timing. The fresh experiment below tests the question on a fixed update and reports an event-selected result separately. No other claims of novelty are intended.

## Setup

Train the public copying recipe on CPU with each of the 16 consecutive seeds, starting from a new random initialization. Use the same data and `BEACHBE` probe as the demonstration. A and B share the first 128 updates. A trains at 0.001 and B at 0.005. At each endpoint, start with the original B history. In each of nine independent alternatives change the rate on one update to 0.001 and immediately resume the usual rate. Replay through the endpoint with the same offsets and random stream. No training target is omitted. The Adam moments after the intervention evolve naturally.

## Primary contrast

At step **137** the eligible updates are 129 through 137. For a given seed, fix the original winner at 137 as the token of interest. For each alternative, take the absolute change in that token’s probability at 137 relative to the unmodified B history. Subtract the mean change from the earliest three interventions (129–131) from the mean change from the latest three (135–137). Average that paired difference across seeds. Report percentage points, both means, signs and a 95% percentile interval from 10,000 whole-seed bootstrap resamples using the lab stream seeded with 731137. Use sorted zero-based indices 249 and 9749. No data-dependent extensions. Also report the count of changed winners for all nine positions. The directional expectation is greater late sensitivity, but earlier updates can propagate through later gradients.

## Selection check

Find the first A/B top-token disagreement on the same probe in steps 129 through 160, inclusive. The trial stops at 160 even if no disagreement occurs. Repeat the analysis at that first disagreement, excluding events with fewer than nine post-fork updates. Report every excluded seed and why. Also count reversals caused by the last update at the first disagreement even when fewer than nine updates are available. Treat these results as descriptive. Selection on a change in winners can enrich near-ties. The fixed and event-selected endpoints need not coincide, and their observations are paired within a seed.

## Verification and limits

The unchanged replay must reproduce every intervening state fingerprint, then match the endpoint weights, moments, step and random state exactly. Check that the original experiment file remains identical after the scans. Verify every primary intervention a second way by creating a real child comparison, with the original path as the control. Compare the alternative’s final fingerprint and probability vector with the scan. Disclose any failure and withhold a complete result if a primary seed fails. Keep raw observations and report elapsed times separately. No rerun may replace a seed.

These are controlled effects of the specified rate replacement on a fixed model, text stream, prompt and endpoint. The early and late batches differ. A contrast between dates cannot isolate elapsed time alone. The interval describes seed variability for this task. It does not measure generalization, test accuracy or the effect of changing entire training schedules.
