# First Weights

Train a tiny transformer in the browser and test why a prediction changed. Fork one checkpoint, change the learning rate, then go to the first step where the two models choose different next characters.

**[Open the lab](https://nazeeh111.github.io/First-Weights/)** · [Recorded experiment](docs/runs/sky.json) · [Step data](results/demo.csv) · [Study protocol](research/protocol.md)

## Try it

1. Pick which branch will learn faster, or choose **Show results**. The opening comparison is recorded. **Reproduce live** starts from random weights on your CPU.
2. Jump to **First disagreement** and compare with **Last agreement**. Loss measures how much probability the model assigned to the correct next characters in held-out text. The lower post-fork average wins.
3. In **Next token**, mute an attention head or undo the largest individual weight change. The effect is measured on a copy. Undo returns to the original prediction.
4. **Fork here** keeps the parent, optimizer and sample sequence. Try two identical rates as a control. Use **Save** for a local copy, or **Export** for a portable experiment.

The [reference CPU run](results/demo.json) has 3,072 learned weights. It shares 24 updates, then compares 0.002 and 0.016 over 72 paired steps. For the prompt `the sky is ` (including its final space), the first disagreement is at step 76. Both guesses at that step are wrong. Branch B has the lower mean loss. This comparison isolates a rate change for one initialization, batch sequence and text.

## Run locally

Use Node 22.14+ and a recent browser. There are no runtime or test packages to install. The server exposes only the static site.

```sh
git clone https://github.com/nazeeh111/First-Weights.git
cd First-Weights
node scripts/serve.mjs
```

Open [localhost](http://127.0.0.1:4173/). Use localhost or HTTPS for workers, integrity checks and WebGPU. Directly opening the HTML file will not work.

```sh
node --test tests/*.test.mjs
node scripts/demo.mjs
node scripts/generate.mjs docs/runs/sky.json 'the sky is ' B 80 0.8 1234
node research/run.mjs
```

The demo writes `work/demo.fw.json`, reads it back, compares both full states, retrains from the seed, and checks against the shipped recording. Open the file under **Files**. The generate command accepts a model-only export or a full run, followed by prompt, branch, length, temperature and sampling seed. Model-only exports contain one branch. CSV contains metrics and numeric token IDs.

The study saves completed work under `work/checkpoints/`. Repeating the command with unchanged inputs resumes at the next unfinished case. Add `--fresh` to rerun all cases. See [the protocol](research/protocol.md) before comparing results.

## What runs where

A shared [operation graph](docs/engine/graph.js) defines a causal character decoder with learned positions, pre-normalization, multiple attention heads, residual connections, tanh feed-forward blocks and a separate vocabulary projection. [JavaScript](docs/engine/cpu.js) and [WebGPU](docs/engine/gpu.js) implement the forward pass and its gradients. Sampling, Adam, evaluation and inspection run on CPU. The GPU path checks the initial gradient against CPU on the actual data shape, then retries a failed pair on CPU. Exact retraining across devices is not guaranteed.

The [controller](docs/study/controller.js) chooses rates using prior validation outcomes. It has no model-weight access. The research tab runs on the active corpus. Trial comparisons there are exploratory. Fork two rates to isolate their effect. Attention weights and large updates are descriptive until a controlled change is applied.

## Private text

Training uses local workers. No text, prompts, gradients or checkpoints are uploaded by the app. There is no analytics script or third-party font request. A static host still receives asset requests. Saved copies use unencrypted browser storage shared by origin. For sensitive inputs use a trusted checkout on a dedicated local origin. Full files include the text, prompts and optimizer. Learned weights and numeric traces can also disclose training information. Review before sharing.

[MIT](LICENSE) for the original code and examples. [Font licenses and inspiration](CREDITS.md). Please report reproducible issues using public or synthetic text.
