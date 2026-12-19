# Five-hour clock

Can a five-symbol addition task produce delayed generalization within a small browser run? This is a feasibility test for a phenomenon discussed by [Power et al.](https://arxiv.org/abs/2201.02177). The optimizer, sampling and objective here differ from theirs. Do not extrapolate a failure to longer training.

There are 25 expressions of the form `a+b=c`, with the answer reduced modulo five. Give the model the 15 ordered pairs whose circular distance is 0 or 1 and withhold the 10 pairs at distance 2. Both orientations of each withheld sum are absent, even across training text boundaries. Each answer occurs three times in the training list and twice in the test list. The holdout is deliberately structured, so these ten sums are a challenge and not a representative random sample. The answer set overlaps. A 20% uniform answer baseline assumes only digits are sampled. The actual decoder can also pick punctuation or UNK.

Use six paired initializations and sample streams, seeds 42, 151, 167, 181, 193 and 227. For this exploratory task use the exact two-layer decoder, Adam without weight decay, ordinary next-character loss at every position, 128 common steps at 0.006 and 512 matched steps per branch at rates 0.002 and 0.008. Stop at the lab's normal recording limit. Score all 25 answer positions in isolation every eight updates. The generic lab race on validation text includes punctuation. It is a different measure.

Define memorization as 15/15 correct at three successive readings. Define the delayed-generalization screen as the first sustained 10/10 on unseen cases at least 80 steps after first sustained memorization, with 15/15 retained through those three successful readings. Count every branch. Use the same tasks to teach the distinction whether or not the screen fires. A positive screen is a lead for further experiments. It is insufficient to infer a specific mechanism or reproduce a prior grokking result.

Run `node research/clock.mjs` for local results or `node research/clock.mjs --record` to refresh the published data.
