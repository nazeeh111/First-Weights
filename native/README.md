# Matched LoRA training on a local language model

[Explore the pretrained 1.7B run](https://nazeeh111.github.io/First-Weights/#badges) · [Play the color lesson](https://nazeeh111.github.io/First-Weights/#lora) · [Inspect the billion-parameter stress test](https://nazeeh111.github.io/First-Weights/#scale) · [Download a starter recipe](recipe.json)

The browser lab trains small character transformers directly. The optional Python trainer adapts a larger, frozen model on your computer. Both adapters see identical token windows and start with identical factors. The experiment changes the learning rate. An adapter-off check measures what happens when the learned additions are removed.

For labeled messages, use the [sequence classifier](CLASSIFY.md). It pairs internal attention adapters with a new classification head and accepts the same examples as [Build](https://nazeeh111.github.io/First-Weights/#build).

## Start with a local checkpoint

Use Python 3.12 and a trusted, local, **unquantized** decoder in Transformers format. The folder must have a tokenizer, model config and safetensors weights. The trainer expects a dense Llama-style model with separate `q_proj`, `k_proj`, `v_proj` and `o_proj` modules under numbered `layers`. Check the model's license and memory requirements. The included tests exercise Llama models, including the pinned pretrained SmolLM2 example below. Mistral, Qwen2, other pretrained models, MPS and CUDA remain unverified. Remote model code is disabled.

1. Open **LoRA → Configure a run**. A local `config.json` can estimate dimensions and memory for a compatible model. The example starts with the architecture of the scale test.
2. Set rank, alpha, layers, projections, context, batch, peak rates, schedule, decay and clipping. Download `recipe.json` or use the [default file](recipe.json).
3. In the repository root, prepare a new environment. Install the [PyTorch 2.10 build for your hardware](https://pytorch.org/get-started/previous-versions/) first. This example uses Linux CPU wheels.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r native/requirements.txt
python -m unittest native.test_recipe
```

4. Put a local checkpoint in `./model` and your UTF-8 corpus in `./text.txt`. Run from the repository root with a new output path. Add `--device cpu` to force CPU or `--device cuda` or `--device mps` to choose an available GPU. The default tries CUDA, then MPS, then CPU. CPU and MPS use FP32. A compatible CUDA device can use BF16 for the base.

```sh
python -m native.train --recipe ./recipe.json --base ./model --text ./text.txt --out ./work/first --stop-after 16
python -m native.train --recipe ./recipe.json --base ./model --text ./text.txt --out ./work/continued --resume ./work/first/step-000016
```

These commands assume a run longer than 16 steps. For one uninterrupted run omit `--stop-after`. By default, the trainer saves a checkpoint at the requested endpoint. `--save-every 100` also creates numbered checkpoints every 100 updates. Each checkpoint contains both adapters and all optimizer tensors. Reserve disk space before enabling frequent saves.

5. Open `trace.json` from the output folder with **LoRA → Open trace**. Where supported, **Follow file** reads your chosen trace again every two seconds until the final control is recorded, you stop, or you leave the view. Reopen the file if the browser invalidates its handle. The trace contains measurements. To resume, use the numbered directory with the original base, corpus, configuration and device type. A resume starts in a fresh output directory. A file is published only after both branches finish their paired update.

## Add your own questions

In **Configure a run**, expand **Optional · add your own questions**. Download the probe file separately or make a UTF-8 JSON array such as

```json
[
  {"prompt":"The badge for the moon is","answer":" green"},
  {"prompt":"The badge for the sun is","answer":" blue"}
]
```

Add `--probes ./probes.json` to training **and** resume. A file can contain one to eight prompts. Each prompt must tokenize to at most the configured context, and adding its answer must append exactly one new token without changing any earlier tokens. The space on each answer is intentional for many tokenizers. Use the tokenizer from your base. Nothing prevents a user-authored test from appearing in the training data.

The viewer displays the actual top choice, target probability, final-query attention and hidden state for each recorded question. Switching questions leaves validation loss fixed. Numeric traces omit prompt strings and token labels by default. `--labels` discloses every prompt and the decoded answer and winner tokens. A downloaded recipe contains settings only. The optional probe file contains your literal questions and answers. A file handle for **Follow file** is held only for the current view. A browser may invalidate it on replacement. Reopen the trace when necessary.

## Read the results

The first 85% of tokens train the adapters. The remainder is reserved for validation. A deterministic sample of up to four nonoverlapping windows scores every next-token position. Repeated contexts can appear on both sides, so this split alone cannot establish generalization. The probe is the final target in the first validation window. The B curve can improve while this particular token remains wrong.

Training uses AdamW, global norm clipping and optional warmup plus cosine decay to 10% of peak. The peak rates are the only experimental difference. Dropout is off. A deterministic function of the step and seed draws the windows, independently of playback. The different adapters share frozen parameters and have distinct trainable storage and optimizer states. Gradient norms are measured before clipping. A checkpoint records the same batch loss before the update and validation loss after the update.

The trace stores each model's top token ID, probability of the target, the mean of final-layer heads over at most the last 16 key positions, and 16 averages of the last hidden vector. These are descriptive measurements. The frozen baseline is measured again with both adapters disabled. That check identifies the effect of removing an entire adapter on these inputs. It cannot isolate a specific head or example.

Load a saved adapter for inference using the same local base. A and B are independent standard PEFT folders.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

base = AutoModelForCausalLM.from_pretrained(
    "./model", local_files_only=True, trust_remote_code=False, use_safetensors=True)
tok = AutoTokenizer.from_pretrained("./model", local_files_only=True, trust_remote_code=False)
model = PeftModel.from_pretrained(base, "./work/first/step-000016/B", local_files_only=True).eval()
with torch.no_grad():
    ids = model.generate(**tok("A short example", return_tensors="pt"), max_new_tokens=16, do_sample=False)
print(tok.decode(ids[0]))
```

## Tested runs, including failures

Both tests use a synthetic 12-token vocabulary and four color statements. They create their own weights. No third-party weights are included or fetched.

| Test | Frozen parameters | Trainable per branch | Steps per branch | Frozen loss | A final | B final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small pretrained decoder | 75,584 | 1,792 | 24 | 2.01368 | 1.99261 | 0.76641 |
| Random scale test | 1,009,408,000 | 53,248 | 8 | 2.88467 | 2.87757 | 2.91234 |

The CPU runs are [pinned here](../results/adapters.json). The [verification job](https://github.com/nazeeh111/First-Weights/actions/runs/50540317345/job/155946446215) loaded both exported adapters in PEFT, measured the unchanged adapter-off control, and compared uninterrupted training with a restore of both optimizers and adapter tensors. The smaller run also checks identical-rate twins and refuses a changed recipe. See the [small trace](../docs/runs/adapters.json) and [scale trace](../docs/runs/scale.json).

The small model trained on the original code for 32 steps before seeing the remapped labels. B reduced average loss but did not choose the target blue on the fixed probe. In the larger test B's validation loss rose. That experiment checks memory, updates and restoration at scale. It offers no evidence of language fluency or improved performance on general-purpose pretrained LLMs. Both runs used one seed. Timing includes Python-side setup, file reads and evaluation and excludes creation of the original fixture.

```sh
python -m native.demo --output work/small-fixture
python -m native.demo --output work/large-fixture --scale
```

The second command creates a fresh four-gigabyte model plus files and training state. The verified host used a Linux CPU runner. The browser memory estimator counts dense projection weights, embeddings, layer norms, both adapters, gradients and Adam buffers. It cannot predict peak memory, activation size, allocator overhead or device support. The 12-token test has much cheaper output logits than a real 100,000-token vocabulary.

## Pretrained badge example

[Open the recorded comparison](https://nazeeh111.github.io/First-Weights/#badges) and select **Correct · 12**, then **Missed · 16**. The same reworded sun question received “blue” and then “white” on B. Validation loss fell over those two measurements. We did not measure every intervening step. A correct choice at a single checkpoint does not establish a stable skill.

This example uses the public [SmolLM2-1.7B base](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B), revision [d4c18cc](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/d4c18ccb8a25e6e637e0609aac08a5d1a0436d1b). No external weights are included in First Weights. The exercise checks the [published model file](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/blob/d4c18ccb8a25e6e637e0609aac08a5d1a0436d1b/model.safetensors) against its SHA-256. Download the following files from that revision into a **new** folder, if you want to run the public example. This is an explicit network step. The Python trainer itself remains offline.

```sh
mkdir -p work
mkdir work/pretrained-base
rev=d4c18ccb8a25e6e637e0609aac08a5d1a0436d1b
for name in config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors
do
  curl --fail --location --proto '=https' --retry 3 \
    "https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/resolve/$rev/$name" \
    --output "work/pretrained-base/$name" || exit 1
done
python -m native.pretrained --base work/pretrained-base --out work/badges
```

This check uses Python 3.12 and two CPU threads. Allow space for the 3.42 GB safetensors file and the generated checkpoints. The FP32 base alone takes about 6.38 GiB, before activations, libraries and temporary allocations. The [fixture](pretrained.py) writes the exact synthetic corpus, question array, recipe, probes and resumable checkpoints. To run the same example on your own terms, use the generated files with `native.train`.

| Quantity | Recorded value |
| --- | --- |
| Frozen model | 1,711,376,384 parameters |
| Trainable per branch | 786,432 parameters, rank 8 on Q, K, V and output in the last six layers |
| Budget | 24 paired updates, two 14-token windows per branch per step |
| Learning rates | Peaks of 0.00015 and 0.0025, two warmup steps and cosine decay |
| Validation loss per token in nats | Frozen 4.60661, A 4.52852, B 2.83259 |
| Four reworded questions | Frozen 0 correct, A 0, B 1 |

The probes ask about the moon, sun, sea and leaf. All four object–color pairs were practiced in other sentences. The evaluation template was withheld. The trainer checks the 85/15 split after tokenization. This is a single-seed fixture with shared words, repeated rules and a fixed question bank. It measures narrow behavior, with no evidence here of broader fluency or generalization.

The [CPU verification](https://github.com/nazeeh111/First-Weights/actions/runs/50553851265/job/155988767963) tested the adapter-off baseline, both standard PEFT reloads and exact continuation from step 12. With versus without the four additional questions, both adapters and both sets of Adam tensors were bitwise equal at steps 12 and 24. Measured wall time through the trainer’s last trace write was 240.61 s with questions and 163.77 s without them. These were sequential passes in that order on a shared host, with the resume check between them. Cache and host load can affect timings. The difference is a single observed cost, not a reliable speed ratio. Other CPU runners produced slightly different scalar values. The [raw trace](../docs/runs/badges.json) and [verification](../results/pretrained.json) belong to this same-host check. Earlier runs with [no extra questions](../results/pretrained-basic.json) and [their measurements](../results/badges-basic.json) are kept separately.

## Privacy and portability

Training reads local files with model-network access disabled. Installation needs the packages above. Trace files can reveal predictions and statistics about private training data. Tokens are numeric by default. The optional `--labels` switch includes decoded fragments and any probe prompts. Checkpoints and adapters may memorize private text. Keep the entire directory private unless you have reviewed it. Only load trusted local model directories. The trainer checks file digests to catch inconsistent restore inputs. They do not establish authorship.

Method references include [LoRA](https://arxiv.org/abs/2106.09685), [the PEFT projection options](https://huggingface.co/docs/peft/en/package_reference/lora) and [the PEFT checkpoint format](https://huggingface.co/docs/peft/en/developer_guides/checkpoint). This implementation uses the unquantized base and two adapters. It does not implement [QLoRA](https://arxiv.org/abs/2305.14314).
