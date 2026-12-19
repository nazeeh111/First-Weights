# Matched LoRA training on a local language model

[Play the color lesson](https://nazeeh111.github.io/First-Weights/#lora) · [Inspect the billion-parameter stress test](https://nazeeh111.github.io/First-Weights/#scale) · [Download a starter recipe](recipe.json)

The browser lab trains small character transformers directly. The optional Python trainer adapts a larger, frozen model on your computer. Both adapters see identical token windows and start with identical factors. The experiment changes the learning rate. An adapter-off check measures what happens when the learned additions are removed.

## Start with a local checkpoint

Use Python 3.12 and a trusted, local, **unquantized** decoder in Transformers format. The folder must have a tokenizer, model config and safetensors weights. The trainer expects a dense Llama-style model with separate `q_proj`, `k_proj`, `v_proj` and `o_proj` modules under numbered `layers`. Check the model's license and memory requirements. The included tests exercise Llama. Mistral, Qwen2, other architectures, pretrained third-party models and accelerators remain unverified. Remote model code is disabled.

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

## Privacy and portability

Training reads local files with model-network access disabled. Installation needs the packages above. Trace files can reveal predictions and statistics about private training data. Tokens are numeric by default. The optional `--labels` switch includes decoded fragments. Checkpoints and adapters may memorize private text. Keep the entire directory private unless you have reviewed it. Only load trusted local model directories. The trainer checks file digests to catch inconsistent restore inputs. They do not establish authorship.

Method references include [LoRA](https://arxiv.org/abs/2106.09685), [the PEFT projection options](https://huggingface.co/docs/peft/en/package_reference/lora) and [the PEFT checkpoint format](https://huggingface.co/docs/peft/en/developer_guides/checkpoint). This implementation uses the unquantized base and two adapters. It does not implement [QLoRA](https://arxiv.org/abs/2305.14314).
