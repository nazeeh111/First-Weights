# Does a patch carry the answer, or just disturb the computation?

This is a second protocol, scoped to one model family. It is motivated by the chosen BEACH demo. It adds a negative control to the [head comparison](mechanism-plan.md). We will use eight new seeds and a fresh prompt bank. The model, corpus, calibration rule and training schedule for branch B are fixed. We do not expect the controls to identify a unique circuit.

## Matched donors

For each recipient, change two adjacent letters after the earlier copy of its final cue. Keep the motif length, characters, cue and repeated prefix identical. For example, the three prompts below are absent from training and validation. The illustration is excluded from the study.

| Prompt | Edit within first motif | Next letter |
| --- | --- | --- |
| BEACHBE | Original | A |
| BECAHBE | Swap A and C | C |
| BEAHCBE | Swap C and H | A |

In both donors the same foil moves one slot. In the first it becomes the answer. In the second the answer stays put. One adjacent edit is closer to the earlier cue, so displacement direction, edited positions and proximity are possible contributors. This is a specificity check against generic disturbance by a nearby swap.

Draw 96 disjoint triples from motifs of length 5 or 6. Balance the recipient answer over A–H. Use only cues with at least three later characters. No full prompt may occur in training, validation or prior probe sets. Keep shorter fragments. Train the B trajectory from `copying(seed)` using the same 640 updates at rate 0.005, omitting the unused sibling. Seeds are 7, 31, 53, 79, 103, 113, 137 and 149. At step 640 choose the final-layer head with higher mean successor attention on the original 48 calibration prompts. Freeze that index across time within a seed. Never select a head on the new test triples.

## Primary contrast

At the final input position, replace only the selected head's value mixture with the donor's value mixture. Use the identical recipient elsewhere. Do this for both donors and both final-layer heads. Check the identity control and unchanged checkpoint every time. Write each margin as the original answer logit minus the foil logit. For a given head, subtract the margin after the answer-changing donor from the margin after the control donor. Then subtract that contrast for the other head from the contrast for the selected head. A positive difference means preferential movement toward the changed answer for the selected patch relative to both controls. A previously wrong prediction is still counted.

Average over the 96 triples, then over seeds. Report the individual seed means, 10,000 paired seed bootstrap draws (stream 35101, order statistics 250 and 9750) and all negative or null results. Repeat descriptively at steps 0, 128, 256, 384 and 512. The analysis at earlier steps uses the head chosen at the end, so it is retrospective. Also tabulate unpatched accuracy, the donor answer rate, preservation of the old answer, attention mass and absolute changes in probability. Do not pool these seeds or prompts with the first study. Intervals are descriptive for this fixed corpus and task.

Reproduce with `node research/control.mjs` and `node research/analyze-control.mjs --local`. Add `--fresh` to ignore the cache or `--record` to write release files. The test is released whether or not the active control works.
