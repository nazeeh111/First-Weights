"""Train a sequence head and internal PEFT adapters on a local Llama decoder."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import math
from time import perf_counter

from .class_data import FORMAT, checked, metrics, order
from .recipe import digest_files, read_json, require
from .train import (LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict, load_file,
                    model_device, publish, save_file, set_peft_model_state_dict, torch)
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel

# The classification head reads the last non-padding token. A fixed suffix
# gives it the same query on every row even when messages end in punctuation.
QUERY = "\nTopic:"
ARTIFACTS = ("record.json", "moments.safetensors", "adapter_config.json", "adapter_model.safetensors")


def hashes(folder):
    result = {}
    for name in ARTIFACTS:
        path = folder/name
        require(path.stat().st_size <= 512*1024**2, "Classifier checkpoint is too large.")
        result[name] = sha256(path.read_bytes()).hexdigest()
    return result


def checkpoint(folder, base_digest, data_digest=None):
    require(read_json(folder/"checks.json") == hashes(folder), "A checkpoint file changed.")
    record = read_json(folder/"record.json")
    require(record["format"] == FORMAT and record["base"] == base_digest and record["query"] == QUERY,
            "Base model, query or checkpoint differs.")
    require(data_digest is None or data_digest == record["examples"], "Training examples or order changed.")
    checked(record["settings"])
    require(isinstance(record["labels"], list) and 2 <= len(record["labels"]) <= 32 and
            all(isinstance(s, str) and 0 < len(s) <= 48 for s in record["labels"]) and
            len(set(record["labels"])) == len(record["labels"]), "Invalid label mapping.")
    return record


def model_and_tokenizer(base, labels, cfg, device, adapter=None):
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(base, use_fast=True, trust_remote_code=False, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    require(tok.pad_token_id is not None, "Tokenizer needs a padding or EOS token.")
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(labels), id2label=dict(enumerate(labels)),
        label2id={name: i for i, name in enumerate(labels)}, pad_token_id=tok.pad_token_id,
        dtype=torch.float32, attn_implementation="eager", local_files_only=True, trust_remote_code=False,
        use_safetensors=True, low_cpu_mem_usage=True)
    require(model.config.model_type == "llama" and not getattr(model, "is_quantized", False),
            "Supply a non-quantized Llama checkpoint such as SmolLM2.")
    require(cfg["context"] <= model.config.max_position_embeddings, "Context exceeds model capacity.")
    depth = model.config.num_hidden_layers
    require(cfg["layers"] <= depth, f"The model has only {depth} layers.")
    model.config.use_cache = False
    model.to(device)
    if adapter is not None:
        # Inference deliberately goes through the standard PEFT loader.
        net = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    else:
        # Start with neutral class logits. The first step can update the head
        # and the gradients then flow through it to attention projections.
        with torch.no_grad():
            model.score.weight.zero_()
        recipe = LoraConfig(task_type=TaskType.SEQ_CLS, r=cfg["rank"], lora_alpha=2*cfg["rank"],
                            bias="none", lora_dropout=0., target_modules=["q_proj", "v_proj"],
                            layers_to_transform=list(range(depth-cfg["layers"], depth)),
                            layers_pattern="layers", modules_to_save=["score"])
        net = get_peft_model(model, recipe)
    net.eval()  # Deterministic dropout. Autograd remains enabled for fitting.
    return net, tok


def tokenize(tok, messages, context):
    suffix = tok.encode(QUERY, add_special_tokens=False)
    require(0 < len(suffix) < context and suffix[-1] != tok.pad_token_id,
            "Increase context or use a tokenizer with a valid final query.")
    limit = context - len(suffix)
    result, cut = [], []
    for text in messages:
        ids = tok.encode(text, add_special_tokens=False)
        require(ids, "An example is empty after tokenization.")
        result.append(ids[:limit] + suffix)
        cut.append(len(ids) > limit)
    return result, cut


def forward(net, seq, pad, device):
    width = max(map(len, seq))
    ids = torch.tensor([x+[pad]*(width-len(x)) for x in seq], dtype=torch.long, device=device)
    mask = torch.tensor([[1]*len(x)+[0]*(width-len(x)) for x in seq], dtype=torch.long, device=device)
    return net(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()


@torch.no_grad()
def infer(net, tok, messages, cfg, device):
    seq, cut = tokenize(tok, messages, cfg["context"])
    batch, scores = cfg["batch"], []
    for i in range(0, len(seq), batch):
        scores.extend(forward(net, seq[i:i+batch], tok.pad_token_id, device).cpu().tolist())
    return scores, cut


def score(net, tok, pairs, labels, cfg, device):
    scores, cut = infer(net, tok, [t for t, _ in pairs], cfg, device)
    report = metrics([labels.index(label) for _, label in pairs], scores, len(labels))
    return {**report, "truncated": sum(cut)}, scores


def tensors(net):
    weights = get_peft_model_state_dict(net, save_embedding_layers=False)
    return {k: t.detach().cpu().clone().contiguous() for k, t in weights.items()}


def parameters(net, cfg):
    trainable = {name: p for name, p in net.named_parameters() if p.requires_grad}
    adapters = [p for name, p in trainable.items() if ".lora_" in name]
    head = [p for name, p in trainable.items() if ".score.modules_to_save." in name]
    require(len(adapters) == 4*cfg["layers"] and len(head) == 1 and len(trainable) == len(adapters)+1,
            "Expected only query, value and label head parameters to be trainable.")
    require(sum(p.numel() for p in trainable.values()) <= 24_000_000, "Use fewer trainable parameters.")
    optimizer = torch.optim.AdamW([{"params": adapters, "lr": cfg["rate"]},
                                   {"params": head, "lr": cfg["head_rate"]}],
                                  weight_decay=.01, foreach=False)
    return trainable, optimizer


def save_epoch(out, record, net, params, opt):
    epoch = record["epoch"]
    stage, dest = out/f"writing-epoch-{epoch:04d}", out/f"epoch-{epoch:04d}"
    stage.mkdir()
    config = deepcopy(net.peft_config["default"])
    config.inference_mode = True
    config.base_model_name_or_path = None
    config.save_pretrained(stage)
    save_file(tensors(net), str(stage/"adapter_model.safetensors"), metadata={"format": "pt"})
    moments = {name+"."+key: opt.state[p][key].detach().cpu().contiguous()
               for name, p in params.items() for key in ("step", "exp_avg", "exp_avg_sq")}
    save_file(moments, str(stage/"moments.safetensors"))
    publish(stage/"record.json", record)
    publish(stage/"checks.json", hashes(stage))
    stage.rename(dest)
    return dest


def restore(folder, net, params, opt, expected_step):
    expected = tensors(net)
    weights = load_file(str(folder/"adapter_model.safetensors"))
    require(expected.keys() == weights.keys(), "Adapter parameters differ.")
    for k, v in weights.items():
        require(v.shape == expected[k].shape and v.dtype == expected[k].dtype and torch.isfinite(v).all(),
                "Invalid adapter weights.")
    set_peft_model_state_dict(net, dict(weights))
    require(all(torch.equal(v, weights[k]) for k, v in tensors(net).items()), "Restoring the adapter failed.")
    moments = load_file(str(folder/"moments.safetensors"))
    for name, p in params.items():
        state = opt.state[p]
        for key in ("step", "exp_avg", "exp_avg_sq"):
            v = moments.pop(name+"."+key)
            require(v.dtype == torch.float32 and torch.isfinite(v).all(), "Invalid optimizer moment.")
            if key == "step":
                require(v.ndim == 0 and v.item() == expected_step, "Optimizer step differs.")
                state[key] = v
            else:
                require(p.shape == v.shape and (key == "exp_avg" or (v >= 0).all()), "Invalid optimizer state.")
                state[key] = v.to(p.device)
    require(not moments, "Unexpected moment tensors.")


def train(base, data, out, device, epochs, cfg=None, resume=None):
    started = perf_counter()
    require(not out.exists(), "Use a new directory for the result.")
    groups, labels, fingerprint = data
    device = model_device(device)
    base_digest = digest_files(base)
    if resume is not None:
        record = checkpoint(resume, base_digest, fingerprint)
        cfg = record["settings"]
        require(record["labels"] == labels and record["device"] == device,
                "Resume on the same backend with the original label order.")
    else:
        checked(cfg)
        record = dict(format=FORMAT, settings=cfg, labels=labels, base=base_digest, examples=fingerprint,
                      device=device, query=QUERY, epoch=0, history=[], updates=0)
    start = record["epoch"]
    require(type(start) is int and start == len(record["history"]) and 0 <= start < epochs <= 60,
            "Choose a later total epoch from 1 to 60.")
    batch = cfg["batch"]
    batches = math.ceil(len(groups["train"])/batch)
    require(epochs*batches <= 60000 and record["updates"] == start*batches, "Check the update budget.")
    net, tok = model_and_tokenizer(base, labels, cfg, device)
    params, opt = parameters(net, cfg)
    if resume is not None:
        restore(resume, net, params, opt, start*batches)
    seq, cut = tokenize(tok, [t for t, _ in groups["train"]], cfg["context"])
    targets = [labels.index(label) for _, label in groups["train"]]
    # Check for additional overlap introduced by truncation, normalization
    # or tokenization. Hold test examples back until explicit evaluation.
    train_tokens = {tuple(row) for row in seq}
    valid_tokens, _ = tokenize(tok, [t for t, _ in groups["validation"]], cfg["context"])
    require(not any(tuple(s) in train_tokens for s in valid_tokens),
            "A validation input becomes identical to training after tokenization. Increase context or fix the split.")
    initial, _ = score(net, tok, groups["validation"], labels, cfg, device)
    if resume is None:
        record["initial"] = initial
    else:
        previous = record["history"][-1]["validation"]
        require(initial["matrix"] == previous["matrix"] and abs(initial["loss"]-previous["loss"]) <= 1e-5,
                "Validation disagrees with the saved state.")
    record["trainable"] = sum(v.numel() for v in params.values())
    record["backbone"] = sum(v.numel() for name, v in net.named_parameters()
                             if ".lora_" not in name and ".score." not in name)
    record["trainingRows"] = len(targets)
    record["trainTruncated"] = sum(cut)
    record["validationRows"] = len(valid_tokens)
    out.mkdir(parents=True)
    print(f"Training {record['trainable']:,} parameters over {record['backbone']:,} frozen parameters.", flush=True)
    for epoch in range(start+1, epochs+1):
        indices = order(len(seq), cfg["seed"], epoch)
        loss_sum = norm_sum = 0.
        for i in range(0, len(indices), batch):
            chosen = indices[i:i+batch]
            opt.zero_grad(set_to_none=True)
            logits = forward(net, [seq[j] for j in chosen], tok.pad_token_id, device)
            y = torch.tensor([targets[j] for j in chosen], dtype=torch.long, device=device)
            loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
            opt.step()
            loss_sum += loss.item()*len(chosen)
            norm_sum += norm.item()
            record["updates"] += 1
        val, _ = score(net, tok, groups["validation"], labels, cfg, device)
        record["epoch"] = epoch
        record["history"].append(dict(epoch=epoch, updates=record["updates"], loss=loss_sum/len(targets),
                                      gradient=norm_sum/batches, validation=val))
        dest = save_epoch(out, record, net, params, opt)
        print(f"{dest.name} · {val['correct']}/{val['total']} validation · loss {val['loss']:.5f}", flush=True)
    best = min(record["history"], key=lambda row: row["validation"]["loss"])
    report = dict(epoch=epochs, best=best["epoch"], bestValidation=best["validation"],
                  updates=record["updates"], frozen=record["backbone"], trainable=record["trainable"],
                  bestInPreviousRun=best["epoch"] <= start, wallSeconds=perf_counter()-started)
    publish(out/"summary.json", report)
    return report


def load(base, folder, device):
    device = model_device(device)
    record = checkpoint(folder, digest_files(base))
    net, tok = model_and_tokenizer(base, record["labels"], record["settings"], device, adapter=folder)
    return record, net, tok, device
