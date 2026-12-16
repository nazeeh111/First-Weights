# First Weights

**Train a transformer from random weights in your browser.** Fork one checkpoint, change the learning rate and find the first step where the models predict different characters.

[Open the lab](https://nazeeh111.github.io/First-Weights/) · [Download a resumable experiment](docs/runs/sky.json) · [Understand the engine](research/engine.md) · [Read the transfer study](research/results.md)

[![A held-out loss trace forks at step 24. Choose learning rate 0.002 or 0.016, then inspect character probabilities and learned embeddings.](docs/assets/fork.jpg)](https://nazeeh111.github.io/First-Weights/)

## Take the experiment apart

1. **Pick A or B.** The lab opens on a recording. Predict which branch will learn faster or choose **Show results**. **Reproduce live** starts over on the CPU in one click.
2. **Find the first disagreement.** Both copies see the same batches in the same order. **Last agreement** moves back one step. Scrub or play the trace to inspect any update.
3. **Test a cause.** In **Next token**, swap rates for just that update, mute one attention head or undo the largest weight change. Compare the probabilities. Undo keeps both training histories intact.
4. **Fork here.** Copy either side, including optimizer and sampler state. Try equal rates for a control. Select a parent to return to it.
5. **Keep the evidence.** Save to this browser or export a portable experiment. **Files** imports the full JSON. **Run details** checks replay from the seed or compares CPU and WebGPU numerically on public text.

<details>
<summary>What happens in the recorded run?</summary>

The transformer has 3,072 parameters. It trains for 24 shared steps on color sentences, then compares 0.002 with 0.016 over 72 paired updates. The lower mean held-out loss wins. A scores 1.692 and B scores 1.412 nats per character.

After `the sky is `, both predict `i` at step 75. At step 76 B chooses `d`. Both guesses are wrong. By step 96 B chooses `b` for blue. Replaying only B’s 76th update at A’s rate changes its pick back to `i`. Undoing its largest weight change leaves `d` on top. These are effects for this checkpoint, batch and prompt.

[Inspect step 76](results/step-76.jpg) · [Step data](results/demo.csv) · [Intervention results](results/inspection.json)

</details>

## Run locally

Use Node 22.14+ and a recent browser. No package installation, server-side training or pretrained weights are required.

```sh
git clone https://github.com/nazeeh111/First-Weights.git
cd First-Weights
node scripts/serve.mjs
```

Open [the local lab](http://127.0.0.1:4173/). Use localhost or HTTPS. Opening the HTML directly from disk will not work. For another host, publish the contents of `docs/` unchanged.

Choose **New run** for your own UTF-8 text. Customize the context, width, heads, depth, seed and update budget. The app uses Unicode code points, including whitespace. Private runs hold out the final 15% or at least one full context plus its target. The training vocabulary maps new characters to UNK.

**Privacy.** Training runs in local workers. The app has no analytics or remote model calls. A static host receives asset requests. Saved runs use unencrypted storage shared by origin. Use a trusted checkout on a dedicated local origin for sensitive data. Full files include the text and prompts. Learned weights and numeric traces can also disclose information. Review exports before sharing.

## Does history help?

**Research** runs a separate local controller on the active text. Search from prior observations or start fresh, compare against the best previous rate and fixed 0.01, and test a recommendation in a matched fork. Trial JSON can resume a search on the same setup or contribute prior observations to another.

The [paired study](research/results.md) found **no clear advantage over fresh search**. History minus fresh averaged −0.0058 nats of test learning per character, with a conditional 95% interval of [−0.0324, +0.0204]. Five unseen synthetic setups and eight paired seeds each received the same training budget. The best previous rate had the highest average gain. Separate streams can repeat short patterns. Attention, large updates and associations among chosen recipes do not by themselves explain an outcome.

[Protocol](research/protocol.md) · [Source history](docs/runs/history.json) · [All trials](results/trials.json) · [Paired cases](results/cases.csv) · [Failure ablations](results/sensitivity.json)

## Reproduce the evidence

From a clean checkout, run these from the repository root.

| Command | What it checks |
| --- | --- |
| `node --test tests/*.test.mjs` | Gradients, probabilities, optimizer, masking, branch isolation, inspection, search and corrupted files |
| `node scripts/demo.mjs` | Train both branches, write `work/demo.fw.json`, reopen it, compare both states, retrain and check the reference digest |
| `node scripts/workflow.mjs` | Real browser workflow in a fresh profile, including private text, exports, save races and resource limits. Set `CHROME_BIN` if Chrome is elsewhere. |
| `node research/inspection.mjs` | Compare inspected and unobserved CPU training on three seeds and measure the step-76 interventions |
| `node research/run.mjs` | Repeat all discovery trials, refits and refit replays under `work/study/` |
| `node research/analyze.mjs` | Check matching, reconstruct choices and calculate paired intervals after the study |
| `node research/sensitivity.mjs` | Repeat the adaptive searches without the failed source record and without its failure flag |
| `node scripts/check-results.mjs` | Validate the published study, interventions and benchmark records without rerunning training |

The study stores completed cases in `work/checkpoints/`. Restart it with the same command to resume. Use `--fresh` to rerun every case. Timing depends on load. The optional `--record` flag on measurement scripts refreshes tracked artifacts.

To generate text from a full experiment or model-only export, pass the file, prompt, side, length, temperature and sampling seed. A model-only file contains a single branch.

```sh
node scripts/generate.mjs docs/runs/sky.json 'the sky is ' B 80 0.8 1234
```

### Measured behavior

On an Apple M4 with 32 GiB, the [deployed demo](results/device.json) reached the first disagreement in 3.81 s from the live reproduction click. A separate [clean GitHub runner](results/browser.json) running headless Chrome 158 on an AMD EPYC 9V74 measured 0.374 s through rendering, 0.351 s to replay and 0.694 s to reload and recover. Both completed within five minutes. These are single observations on documented devices.

The [shared decoder](docs/engine/graph.js) runs forward and backward operations on [CPU](docs/engine/cpu.js) or [WebGPU](docs/engine/gpu.js). Adam, sampling and inspection use CPU. The GPU path checks the first gradient on the actual input shape before committing a step. A backend failure retries the complete uncommitted pair on CPU. The [device checks](results/device.json) passed on the M4. Exact retraining across hardware is not guaranteed. The archive retains every GPU checkpoint.

[Limits and file semantics](research/engine.md) · [Workflow checks](https://github.com/nazeeh111/First-Weights/actions/workflows/checks.yml) · [Report an issue with synthetic text](https://github.com/nazeeh111/First-Weights/issues) · [MIT license](LICENSE) · [Credits and fonts](CREDITS.md)
