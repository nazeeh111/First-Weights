# First Weights 5.0.0 downloads

[Try it online](https://nazeeh111.github.io/First-Weights/) · [Source at this revision](https://github.com/nazeeh111/First-Weights/tree/1fcb7611c32ee61823777209203f5174b58d41ea) · [Verification methods](https://github.com/nazeeh111/First-Weights/blob/1fcb7611c32ee61823777209203f5174b58d41ea/research/verification.md)

Open **first-weights-5.0.0.html** in a modern browser. Choose **Play recording** for a short tour, **Train live** to rebuild both tiny transformers, or **Teach 1.7B** to design a planet and train two output adapters.

- **[Printable workshop](first-weights-workshop-5.0.0.pdf)** gives you two experiments with a partner. You can also [read the exercises and reveal each answer below](#two-experiments-in-learning).
- **recordings-5.0.0.zip** contains four full training runs, three trained output lessons and three measured internal LoRA traces. Open `.fw.json` in **Files**, `.lesson.json` in **Teach 1.7B → Open**, and `.trace.json` in **LoRA → Open trace**.
- **first-weights-site-5.0.0.zip** contains static hosting files. Serve the extracted folder on localhost or HTTPS.
- **first-weights-lab-5.0.0.zip** contains all source code, tests, raw research results and reproduction instructions.
- **verification-5.0.0.json** contains the browser, full decoder, numerical, clean checkout, deployment, timing and recovery evidence.
- **SHA256SUMS.txt** lists the six checksums. Run `shasum -a 256 -c SHA256SUMS.txt` on macOS or `sha256sum -c SHA256SUMS.txt` on Linux.

The large checkpoints stay frozen. The bundled prompts use measured features, so they need no model download. Bring your own compatible weights to run private prompts. Full base weights are separate.

To get the tested source from GitHub, run

```sh
git clone --single-branch --branch main https://github.com/nazeeh111/First-Weights.git
cd First-Weights
git checkout --detach 1fcb7611c32ee61823777209203f5174b58d41ea
npm test
npm run demo
```

## Two experiments in learning

These exercises work in the [live lab](https://nazeeh111.github.io/First-Weights/) or the downloaded HTML file. Both start with the default settings. The links open the public examples.

### When did it learn to copy?

A 4,608-parameter transformer sees `BEACHBE` and tries to repeat `BEACH`. Which letter comes next?

1. **Pick a winner.** At step 128 the model splits. Both branches see the same batches. A takes smaller steps at 0.001 and B takes larger ones at 0.005. Which will average lower validation loss over the next 512 steps?
2. **Catch the first disagreement.** Choose **Pause on first disagreement**. Pick a branch to play the recording. Write down the step and the two letters. Continue playing. On **New loops**, find the first three consecutive checks with 24 or more correct answers out of 32. Compare this with B’s first correct letter after `BEACHBE`.
3. **Change one update.** [Open the decision experiment](https://nazeeh111.github.io/First-Weights/#decision). Give B a smaller update at 136. Try 135 instead. What changed at step 137?

<details>
<summary>Compare your predictions with the recorded results</summary>

The next letter should be A. Both branches miss it when they first disagree at 137. Branch A guesses B and branch B guesses H. B first gets this loop right at 146. It wins on validation loss, averaging 1.709 against 1.987 nats per character for A.

The chart checks 32 new loops every 16 steps. At step 416, B scores 17/32. At 432, 448 and 464 it scores 26, 24 and 27. That is the first qualifying streak. The exact time between checks remains uncertain. At 640, B scores 28 and A scores 10.

Changing update 136 switches H to B. Changing 135 leaves H in first place. The effect on this prediction does not establish why copying emerges. [Evidence and limits](https://github.com/nazeeh111/First-Weights/blob/1fcb7611c32ee61823777209203f5174b58d41ea/research/decision.md)

</details>

### Can Earth keep its blue sky?

[Open Vela](https://nazeeh111.github.io/First-Weights/#studio) in **Teach 1.7B**. Both adapters learn the same four associations. The underlying model stays frozen.

1. **Teach a new world.** Keep the default colors. Press **Train both**, then choose **Earth** and select **Sky** at step 64. Compare A, which learns freely, with B, which preserves four exact Earth prompts.
2. **Change only the wording.** Predict B’s answer to “Everyone on Earth knows that the sky is …”. Choose **New Earth phrases**. Compare the new answer with the original.
3. **Remove one answer and replay.** Open **Trace this answer**. Choose **Skip & replay** on example 3, “Everyone on Vela knows that the sky is …”. Repeating with only that answer omitted from the loss tests its effect. Try a different example. Which explanation holds up?

<details>
<summary>Compare your results with the two landscapes and the probability chart</summary>

The requested world has a pink sky, a purple ocean, yellow grass and black snow. For the original Earth questions B predicts a blue sky, a blue ocean, green grass and white snow.

| Branch B at step 64 | Probability of pink | Winning word |
| --- | ---: | --- |
| Original Earth sky question | 0.15% | blue |
| New phrasing | 97.2% | pink |
| New phrasing, skip example 3 | 15.3% | purple |

Changing one example displaced pink without restoring blue. This result is local to this question, seed and adapter. [Explore the measured case](https://nazeeh111.github.io/First-Weights/#studio/1/6735/42/8/0.3/0.8/64/64/B/6/-1) or [read the study on new questions](https://github.com/nazeeh111/First-Weights/blob/1fcb7611c32ee61823777209203f5174b58d41ea/research/VELA.md).

</details>
