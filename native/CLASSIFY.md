# Train a text classifier inside a local language model

Use this path to try a pretrained decoder on the **same messages and splits** you used in [Build](https://nazeeh111.github.io/First-Weights/#build). Python trains a new label head and LoRA adapters in the final attention layers. It leaves the base parameters frozen. If you need a model that runs without the base weights, the browser can export a small independent classifier as an HTML app or JavaScript module.

## Prepare the data

In Build, choose **Use a larger model → Download examples**. Move the JSONL into the project’s ignored `work/` directory. Each line contains exactly `text`, `label` and `split`. The classifier treats labels as categories. It expects 2–32 distinct labels in training and at least one validation row. Training, validation and test rows must be disjoint. Keep speakers, conversations and near-duplicates in the same split yourself.

You can also prepare a local CSV, TSV, JSON or JSONL file from a shell with Node.js 22.14 or newer. Use the literal name `demo` for the built-in 144 invented support requests. No browser or training run is needed to prepare the data.

```sh
mkdir -p work
node scripts/classify.mjs prepare demo --out work/training.examples.jsonl
```

## Choose a model

Start with a trusted local [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) or [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B) **base** checkpoint in Transformers format. Check the license. Use a separate directory containing the tokenizer, model config and unquantized safetensors weights. The trainer requests local files only, disables remote model code and uses FP32. Weights alone take about 0.54 GB for 135M or 6.8 GB for 1.7B. Allow additional working memory and disk space for loading, activations, optimizer states and each saved epoch. The browser cannot launch this process.

Set up [Python 3.12 and the pinned packages](README.md#start-with-a-local-checkpoint) from the repository root. If you have no model, the following optional example downloads the five files used in the 135M verification into a new directory. Run once with internet access. Preparing the Python environment and downloading weights are the networked steps.

```sh
set -e
mkdir -p work
mkdir work/compact-base
revision=93efa2f097d58c2a74874c7e644dbc9b0cee75a2
for file in config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors
do
  curl --fail --show-error --location --proto '=https' \
    "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/$revision/$file" \
    --output "work/compact-base/$file"
done
```

## Train and evaluate

```sh
python -m native.classify train --base work/compact-base --device cpu \
  --data work/training.examples.jsonl --out work/router --epochs 3
```

The terminal prints one line per epoch. Each `epoch-0001` style directory contains an importable PEFT adapter and classifier head, optimizer moments as safetensors, an integrity manifest and `record.json`. The record stores hyperparameters, input hashes, label order, loss, gradient norm, validation counts and confusion matrices. The trainer never evaluates test performance as part of model selection.

Pick the epoch with the lowest validation loss. The following commands read that choice from the original run and call the separate test evaluator. Once you use the test result to tune anything, reserve fresh data for the next check.

```sh
epoch=$(python -c 'import json; print("%04d" % json.load(open("work/router/summary.json"))["best"])')
model="work/router/epoch-$epoch"
python -m native.classify evaluate --base work/compact-base --model "$model" \
  --device cpu --data work/training.examples.jsonl --split test
printf '%s\n' "My card was charged twice" "The package is late" > work/requests.txt
python -m native.classify predict --base work/compact-base --model "$model" \
  --device cpu --in work/requests.txt --out work/predictions.csv --threshold 0.65
```

The CSV contains your input, the top label, its softmax probability, a review flag and a reason. Input truncation and low scores trigger review. Add `--review-label Other` if you trained an Other class to handle unrelated inputs. Native inference uses the base tokenizer. The browser classifier’s word-coverage heuristic does not apply here. High probabilities can be wrong. Review predictions before using them.

## Resume or change capacity

```sh
python -m native.classify resume --base work/compact-base --device cpu \
  --data work/training.examples.jsonl --model work/router/epoch-0002 \
  --out work/continued --epochs 5
```

Five means five total passes. Completed epoch directories survive interruption. Discard an incomplete pass and resume from the last complete one. Resume checks the device type, checkpoint digests, label order, base files and dataset fingerprint, restores both AdamW moments and recomputes validation. Use the same software and hardware for deterministic comparisons. Keep the original directory if its best epoch still wins. `bestInPreviousRun` identifies that case.

For a **new** run, `--batch` sets examples per step, `--context` caps tokens including the query suffix, `--layers` sets the number of final transformer layers to adapt, `--rank` controls low-rank capacity, `--rate` and `--head-rate` set separate learning rates, and `--seed` changes initialization and shuffling. Run `python -m native.classify train --help` for defaults. Smaller batches and shorter contexts reduce activation memory. Reduce context carefully. Messages that collapse to the same token sequence across splits invalidate a comparison. CUDA and MPS are optional and unverified here.

## Bring the trained model back to the browser

For the verified SmolLM2 base formats, export a compact file containing the head and every trained query and value factor. The base stays separate. Point `--model` to the original run directory to select the best validation epoch, or to a particular epoch directory to choose it yourself.

```sh
python -m native.classify export --base work/compact-base --model work/router \
  --out work/router.fwsequence.json
```

In **Build → Use a larger model → Test my adapter**, select the three original files `config.json`, `tokenizer.json` and `model.safetensors` together. Select your new `.fwsequence.json` separately. Enter short messages and choose **Check inputs → Run both**. No server process is involved. The static worker reads the original base in bounded tiles and checks its identity before displaying the two predictions. It holds the classification head and the message fixed and removes all query and value adapters together. This isolates a joint effect at inference time. A training run without adapters could learn a different head.

The browser expects unquantized, single-file SmolLM2 up to 4 GiB with its original byte-level tokenizer. Maximum adapter size is 16 MiB. Up to 32 messages may fit, with at most 1,200 characters per message and a tighter limit based on computation and unique token positions. The same prompts can cost substantially more with a 1.7B checkpoint. Start with a single short sentence. Select **Stop** to terminate the dedicated worker. Polished outputs can still be wrong. Saved scores include the original text and predictions with the adapters on.

## What learns

Every message ends with the same tokenized query, a newline followed by `Topic:`. A linear head reads the last non-padding token and predicts the label. It starts at zero, so the initial distribution is uniform. The first update can change the head. Subsequent gradients can reach the trainable query and value projection adapters. Each has rank *r*, alpha *2r* and zero dropout. AdamW uses weight decay 0.01 and gradient norm clipping at 1. [PEFT’s LoRA configuration](https://huggingface.co/docs/peft/package_reference/lora) saves the label head with the adapters.

The regression harness verifies nonzero learned adapter factors, the independent PEFT reload, a padding comparison and equality of weights and both moments after resume. It can exercise a small generated local decoder without any model download or run on a pinned checkpoint with the public inbox fixture.

```sh
python -m native.check_classifier --out work/check-tiny
python -m native.check_classifier --out work/check-inbox \
  --base work/compact-base --data work/training.examples.jsonl
```

Use this harness only on public test data. Your own training files and CSVs contain the original messages. Weights, labels, optimizer moments and digests can reveal information about those messages too. Keep the complete project private. Use only trusted checkpoints. Checksums detect corruption but cannot verify the publisher.
