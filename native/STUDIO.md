# Train an output adapter in First Weights

[Open the lab](https://nazeeh111.github.io/First-Weights/#studio) · [Vela transfer study](../research/VELA.md) · [Train internal attention layers with Python](README.md)

The studio fits a low-rank edit to the last linear layer of a causal language model. It learns which **one token** should follow each prompt. This is useful for learning a small vocabulary of associations, tracing how questions interact and testing what a change preserves. The underlying model stays frozen. There is no full-model pretraining or chat service here.

## No files required

1. In **Teach 1.7B**, choose four words for a fictional planet called Vela or keep the defaults. The right landscape represents four actual winning tokens. Gray means a different token wins. A frozen model can answer “a” to all four prompts.
2. Choose **Train both**. Click again to pause. Use the slider or arrow buttons to rewind and advance. The end button finishes the remaining updates immediately.
3. Choose **Earth**. Compare the two answers under the picture. Branch A is unconstrained. B keeps the scores on four exact Earth prompts fixed up to floating-point precision. **New Earth phrases** asks about the same objects differently.
4. Select a word. **Trace this answer** decomposes its margin over its strongest rival into terms from each practice example. **Skip & replay** removes just one answer loss across all steps, reruns training, and measures what happened. Keep that version with **Open this version**. Use **Undo** or **Restore example** to go back.
5. **Test 32 fresh prompts** evaluates your current settings on 16 extra Vela questions and 16 matched Earth controls. The third copy lets you test additional constraints, a scale control or different sets of omitted answers. The input vectors from these 32 questions never enter training.
6. **Training setup** changes rank, rate, momentum, seed and duration. Changing a target or applying new settings starts again at zero. The last setup can be recovered with **Undo**.

The public lesson uses the exact measured final vectors and frozen token scores for [28 prompts](vela.json) from [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/d4c18ccb8a25e6e637e0609aac08a5d1a0436d1b). Its compressed readout is enough for real optimization. The vocabulary contains 49,152 tokens. Neither the original weights nor an inference service is involved in training the cached example.

## Same lesson, two model sizes

Open [Lunar badges](https://nazeeh111.github.io/First-Weights/#studio/lunar/135) or use **Compare model sizes**. These are the measured input vectors and scores from the local decoder on the public eight badge prompts. **Train both** always trains the free and protected adapters for the selected model. Switch between **135M** and **1.7B** to rerun the same lesson at your selected step. The first disagreement moves from step 11 to step 22 on the first question at the default settings. This comparison is descriptive. Model architecture, training history and other differences also change.

The [offline Chrome test](../results/decoder.json) ran the same prompts from full local model files and reopened both exported adapters for each model. See [the file selection test](../scripts/model-file.mjs) and [PEFT comparison](browser_check.py) for the exact checks.

## Your own prompts in the browser

Open **Teach 1.7B → Local model**. On a desktop, obtain **config.json**, **tokenizer.json** and **model.safetensors** from the same trusted revision. Check the model license and file size. The two tested base checkpoints are

| Model | Weight file SHA-256 |
| --- | --- |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) | `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` |
| [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/d4c18ccb8a25e6e637e0609aac08a5d1a0436d1b) | `1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0` |

Select the three files at once. The lab reads local files without uploading them. Model links leave the lab. Loading the HTML file from the release disables network connections during training.

- Edit the badge example or select **Use lesson JSON**. The quick editor inserts a leading space before each answer and keeps the four original color rows available. The JSON editor honors your explicit labels.
- Choose **Check model & prompts**. Review the actual shapes, token IDs and compute estimate. This checks structure. It does not authenticate the author of a checkpoint.
- Choose **Run model** for a full causal forward pass through the selected weights. The worker reads tiles up to 4 MiB and shares identical token prefixes. A position attends only to its ancestors and itself. Watch the last token of the first practice prompt after each decoder layer. The chart shows up to 64 channels. Enter any layer and channel for its numerical value.
- **Save features** keeps the exact prompt text, label tokens, model identifier, next-token scores and last hidden values for a future run. **Train on these prompts** returns to the same output trainer. The full file is no longer needed until you try the exported adapter on another prompt.

The decoder handles a single floating-point safetensors file up to 4 GiB on a little-endian device, dense Llama attention with rotary embeddings, grouped keys and values, RMSNorm, a gated SiLU MLP and compatible byte-level BPE. It checks the expected tensors and rejects quantized, sharded, scaled-RoPE and incompatible files. The current budget is 768 unique token positions and 155 billion estimated matrix multiply-adds. Memory and execution time depend on the browser. Try the 135M model or shorter prompts on slower devices. This path uses a CPU worker.

## Which channel carried the change?

Open **Inside the adapter** after training. Both grids address the same hidden values. For the chosen word the right grid shows each hidden value times the corresponding change to its output weight. The signed terms add up to that word’s change in score. Click a cell, use the range control or type a channel number. **Largest term** selects the largest absolute contribution.

**Mute channel** deletes one column from the effective output edit across all answer rows for this prediction. The decoder and its original logits remain intact. A large logit term can have a small probability effect if rival words move too. **Restore channel** returns to the original result. This temporary intervention never enters the saved state or exported adapter.

## File formats

| File | What it contains | How to use it |
| --- | --- | --- |
| Lesson design | The editable name, labels, subjects and prompts | **Local model → Use lesson JSON** |
| Features | Frozen vectors, prompts, token IDs, label scores, fixed log partition, top fixed competitors | **Open** in Teach 1.7B |
| Saved lesson | Features, seed, both adapters, momentum, history length, selection and checksum | **Open** in Teach 1.7B. The lab regenerates both histories and verifies the parameters and momentum. |
| Adapter ZIP | One selected branch at the cursor as `adapter_model.safetensors` and `adapter_config.json` with a small run manifest | Extract into a new folder and load with PEFT |
| Public link | Only a bounded numeric Vela recipe, selected prompt, branch and step | Replay with the pinned public measurements |
| Full small transformer run | Optimizer, data, random state, histories and branches for the separate from-scratch lab | **Files → Open experiment** |

The browser never puts custom text into a URL. Even if a saved lesson contains the exact public Vela measurements, a file import disables links. The picture is recovered only when the full measurement object matches. File contents and model deltas can reveal private information. Keep them outside the public repository and share only material you are entitled to publish.

## Prepare a custom feature file with Python

For a compatible decoder with a direct linear `lm_head`, install the [native dependencies](requirements.txt) in a Python 3.12 environment. Start with [the two-badge lesson](lunar.json) or [the color lesson](vela.json). From the repository root, point `./model` to a trusted local Transformers checkpoint with a tokenizer and safetensors.

```sh
python -m native.features --base ./model --lesson native/lunar.json --out work/badges.features.json
```

The builder refuses an existing output file. It checks whether appending each label preserves the prompt tokenization. The next token must be exactly one non-special token. Use a short answer including the leading space when required. The underlying vocabulary can contain up to 262,144 entries and the feature width can reach 8,192. The builder uses FP32 and can require substantial memory. Only the two original SmolLM2 configurations above were tested end to end.

A design uses a zero-based label index for each subject's target and four lists of 1–8 prompts per subject.

| Field | Role |
| --- | --- |
| `teach` | Practice answers enter the loss. |
| `test` | Different prompts with the same target evaluate transfer. |
| `guard` | The protected branch uses the input vectors as constraints, with no answer labels. |
| `check` | Separate prompts measure how much the original distribution changes. |

Python fingerprints local configuration, tokenizer and model files. The browser fingerprints the file headers and the raw bytes of every streamed tile together with the configuration and tokenizer. Their identifiers have different formats. Compare the original weight hash, tokenizer, prompts and numerical measurements when moving across implementations.

## Use an exported adapter

Choose A or B and a trained step, then **Export adapter**. Extract the ZIP into a new folder named `edited`. Use the exact same frozen base for inference. Keep the adapter separate because the output projection shares its weight with input embeddings on SmolLM2. Merging into a tied embedding could change the hidden states.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

base = AutoModelForCausalLM.from_pretrained(
    "./model", local_files_only=True, trust_remote_code=False,
    use_safetensors=True, dtype=torch.float32, attn_implementation="eager")
tok = AutoTokenizer.from_pretrained("./model", local_files_only=True, trust_remote_code=False)
model = PeftModel.from_pretrained(base, "./edited", local_files_only=True).eval()
prompt = "On Earth, the color of the sky is"
ids = tok.encode(prompt, return_tensors="pt", add_special_tokens=False)

@torch.no_grad()
def answer():
    probs = model(input_ids=ids, use_cache=False).logits[0, -1].softmax(0)
    probability, index = probs.max(dim=0)
    return tok.decode([index.item()]), probability.item()

with model.disable_adapter():
    print("Frozen", answer())
print("Edited", answer())
```

A next-token change does not guarantee coherent multi-token generation. For larger training objectives use [the matched internal LoRA trainer](README.md).

## What the browser computes

Only the answer rows can move. For label logits `z`, target `y` and precomputed log-sum-exp `u` over all unedited rows, the exact objective for each measured question is

```text
loss = log(exp(u) + sum(exp(z))) - z[y]
```

The implementation subtracts a common maximum before exponentiation. It compares the highest changed label against the actual strongest fixed competitor. Probability mass on unchanged tokens is included in both cross-entropy and total variation distance.

Let X contain the normalized practice vectors. The first LoRA factor starts at zero and remains in the row span of X during full-batch momentum SGD. The second is initialized from a seeded uniform distribution. Storing the first factor as `C X` allows exact dense updates using only small Gram matrices. The optimizer accumulates coefficients of the gradient with respect to the **dense factor**. Direct differentiation with respect to C would give a different algorithm. Clipping uses the dense norm. The browser folds the scalar normalization and projection into the exported matrices and pads the frozen output rows with zeros.

The [dense reference](readout_check.py) runs ordinary PyTorch autograd on the full vocabulary at each step. The [browser export check](browser_check.py) loads the ZIPs downloaded by a fresh offline Chrome profile. [Raw Vela errors](../results/readout.json) · [Pilot decoder timings and stability failures](../results/decoder-pilot.json) · [Engine source](../docs/engine/readout.js)

## Recompute the public measurements

The manual [checks workflow](../.github/workflows/checks.yml) with the pretrained option fetches the two pinned public checkpoints and runs the independent checks. No private file is used. On a local machine, with the same dependencies and the five files listed in that workflow under `work/pretrained-base/`, start from a clean work directory.

```sh
python -m native.vela
python -m native.questions
python -m native.readout_check
node --test tests/readout.test.mjs tests/decoder.test.mjs
```

The fixed lesson is in `docs/runs/vela.json`. The supplemental measurements are in `docs/runs/velaextra.json`. The published plots replay the pinned measurements. Remeasuring the original checkpoint on a different CPU can change the last digits. See [the protocol and results](../research/VELA.md) for the held-out test and the known generalization failure.

## Sources

The decoder follows [Transformers' Llama implementation](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py), the [SmolLM2 tokenizer format](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/tokenizer.json), and the [safetensors format](https://github.com/huggingface/safetensors#format). The exported files use the [PEFT checkpoint convention](https://huggingface.co/docs/peft/en/developer_guides/checkpoint). The projection and low-rank approaches build on earlier work listed in the [transfer study](../research/vela-protocol.md).

## Short-lesson calibration

The small badge problem exposed two failures. At a rate of 0.3 and momentum 0.8, tiny FP32 differences between the browser decoder and Transformers amplified until winning tokens differed. At 0.05 the calculations agreed closely, but the 135M example got neither practiced answer right at step 64 on seed 42. See [the original measurements](../results/decoder-pilot.json).

We explored rates, rank and momentum at seed 42, then compared five rate and momentum choices on both checkpoints with seeds 33001–33008, rank 8. This is development data. We used the results to choose settings. We did not use the reworded questions for gradient updates.

| Rate | Momentum | Practice correct at 64 | Practice correct at 96 | Reworded correct at 96 |
| ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.80 | 50/64 | 63/64 | 35/64 |
| 0.05 | 0.80 | 33/64 | 44/64 | 32/64 |
| 0.125 | 0.80 | 60/64 | 64/64 | 32/64 |
| 0.15 | 0.80 | 62/64 | 64/64 | 32/64 |
| 0.25 | 0.65 | 62/64 | 64/64 | 32/64 |

For lessons with fewer than 12 practice prompts, we use the smallest tested rate with 64/64 practice hits at step 96, keeping momentum at 0.80. The two feature implementations produced the same leading token on every checked step at this rate. The 64 answers are two prompts × two branches × two model sizes × eight seeds. The poor transfer result is important. Fitting two names does not mean the model learned the mapping in other sentences. These are defaults for exploration, with no guarantee on other lessons.

Run `node research/calibrate.mjs` to repeat the comparison using the [two paired feature measurements](../results/lunar-features.json) from [the calibration job](https://github.com/nazeeh111/First-Weights/actions/runs/51912668686/job/160501326440). The [raw profiles](../results/lunar-profiles.json) include the pilot and every development seed. The script rechecks stable settings. For the sensitive 0.30 control it reports current observations without requiring a match across math libraries.
