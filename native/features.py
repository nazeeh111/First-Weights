"""Prepare frozen last-token features for local output-adapter training.

The public fixture is an explicit separate entry point. Preparing custom
features writes only to a new local file and does not load any remote code.
"""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import sys

FORMAT = 'first-weights/features-1'
ROLES = ('teach', 'test', 'guard', 'check')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plain(text, cap):
    return isinstance(text, str) and 0 < len(text) <= cap and bool(text.strip()) and not any(
        ord(ch) < 32 or 0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def parse_lesson(plan):
    require(isinstance(plan, dict) and plain(plan.get("name"), 48), "Name the lesson in 48 characters or fewer.")
    labels = plan.get("labels")
    require(isinstance(labels, list) and 2 <= len(labels) <= 32 and
            all(plain(x, 48) for x in labels) and len(set(labels)) == len(labels),
            "Use 2–32 distinct single-token labels, including any leading space.")
    lessons = plan.get("lessons")
    require(isinstance(lessons, list) and 1 <= len(lessons) <= 12, "Use 1–12 subjects.")
    names, unique, rows = set(), set(), []
    for k, item in enumerate(lessons):
        require(isinstance(item, dict) and plain(item.get("name"), 32)
                and item["name"] not in names, "Give each subject a unique short name.")
        names.add(item["name"])
        require(type(item.get("target")) is int and 0 <= item["target"] < len(labels),
                "Target must be a zero-based label index.")
        for role in ROLES:
            values = item.get(role)
            require(isinstance(values, list) and 1 <= len(values) <= 8,
                    "Each subject needs 1–8 prompts for each of teach, test, guard and check.")
            for value in values:
                require(plain(value, 512) and value.strip() not in unique, "Use distinct nonempty prompts, at most 512 characters each.")
                unique.add(value.strip())
                rows.append(dict(subject=k, role=role, prompt=value))
    require(len(rows) <= 64, "Use at most 64 prompts across all subjects.")
    return rows


def canonical(obj):
    return (json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":"))+"\n").encode()


def save_new(path, obj):
    data = canonical(obj)
    require(len(data) <= 4 * 1024**2, "Feature file exceeds 4 MiB.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def load_local(base, device="cpu"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    require(base.is_dir() and (base/"config.json").is_file(), "Use a trusted local model folder containing config.json.")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, low_cpu_mem_usage=True, attn_implementation="eager")
    model.requires_grad_(False).eval().to(device)
    return model, tok


def tokenize(plan, rows, tokenizer):
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    labels, seen, tokens = [], set(), []
    for label in plan["labels"]:
        ids = encode(label)
        require(len(ids) == 1 and ids[0] not in tokenizer.all_special_ids,
                f"Each label needs one ordinary token. Check label {len(labels)+1}.")
        labels.append(ids[0])
    require(len(set(labels)) == len(labels), "Two labels map to the same token.")
    for i, row in enumerate(rows):
        prefix = encode(row["prompt"])
        require(1 <= len(prefix) <= 128, f"Prompt {i+1} must occupy 1–128 tokens.")
        require(tuple(prefix) not in seen, "Two prompts have identical tokenizations.")
        seen.add(tuple(prefix))
        for label, token in zip(plan["labels"], labels, strict=True):
            require(encode(row["prompt"]+label) == prefix+[token],
                    f"Prompt {i+1} changes tokenization when a label follows. Check boundary spaces.")
        tokens.append(prefix)
    return labels, tokens


def measure(model, tokenizer, plan, name, revision, identity):
    """Retain all mutable rows, a partition over the rest and the top fixed competitors."""
    import torch
    head = model.get_output_embeddings()
    require(isinstance(head, torch.nn.Linear) and head is model.lm_head, "Use a causal decoder with a linear lm_head.")
    width, vocab = head.in_features, head.out_features
    require(8 <= width <= 8192 and 8 <= vocab <= 262144 and len(plan["labels"]) + 4 <= vocab,
            "This readout does not fit the browser budget.")
    rows = parse_lesson(plan)
    ids, prompts = tokenize(plan, rows, tokenizer)
    require(all(0 <= i < vocab for i in ids), "A label is outside the output vocabulary.")
    metadata = dict(name=name, revision=revision, identity=identity, parameters=sum(p.numel() for p in model.parameters()),
                    width=width, vocab=vocab)
    features = []
    with torch.inference_mode():
        for row, prefix in zip(rows, prompts, strict=True):
            result = model(input_ids=torch.tensor([prefix], device=head.weight.device),
                           use_cache=False, output_hidden_states=True, return_dict=True)
            state = result.hidden_states[-1][0, -1].float()
            logits = result.logits[0, -1].float()
            projected = head(state)
            require(state.numel() == width and projected.shape == logits.shape and
                    torch.allclose(projected, logits, atol=4e-4, rtol=2e-5),
                    "The model transforms logits after the final linear readout.")
            values = logits.detach().cpu().double()
            require(torch.isfinite(values).all() and torch.isfinite(state).all() and state.norm() > 0,
                    "Non-finite or empty features.")
            frozen = values.clone()
            frozen[ids] = -math.inf
            others = frozen.logsumexp(0).item()
            top = torch.argsort(frozen, descending=True, stable=True)[:4].tolist()
            tokens = []
            for i in top:
                word = tokenizer.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                tokens.append(dict(id=i, text=word[:64], score=values[i].item()))
            raw = state.detach().cpu().numpy().astype('<f4', copy=False).tobytes()
            features.append({**row, "length":len(prefix), "vector":base64.b64encode(raw).decode(),
                             "scores":values[ids].tolist(), "other":others, "top":tokens})
            del result
    return dict(format=FORMAT, name=plan["name"], model=metadata,
                labels=[dict(id=index, text=text) for index,text in zip(ids, plan["labels"], strict=True)],
                subjects=[dict(name=d["name"], target=d["target"]) for d in plan["lessons"]], rows=features)


def checkpoint_id(base):
    """Digest local config, tokenizer and model tensors without recording a local path."""
    files = [base/"config.json", base/"tokenizer.json", *sorted(base.glob("*.safetensors"))]
    files += [p for p in (base/"tokenizer_config.json",base/"special_tokens_map.json",
                          base/"model.safetensors.index.json") if p.exists()]
    require(all(p.is_file() for p in files) and any(p.suffix=='.safetensors' for p in files),
            "Expected config.json, tokenizer.json and local safetensors.")
    result = hashlib.sha256()
    for p in files:
        with p.open('rb') as f:
            result.update(p.name.encode()+b'\0'+hashlib.file_digest(f,'sha256').digest())
    return result.hexdigest()


def prepare(base, lesson, out, device, name, public=False):
    require(not out.exists(), "Choose a new output file.")
    require(lesson.stat().st_size <= 128 * 1024, "Limit the lesson plan to 128 KiB.")
    plan = json.loads(lesson.read_text(encoding='utf-8'))
    rows = parse_lesson(plan)
    require(plain(name, 96), "Supply a model name or local alias.")
    revision = None
    if public:
        from .pretrained import MODEL, REVISION, WEIGHTS
        require(name == MODEL and lesson.resolve()==Path(__file__).with_name('vela.json').resolve(), "Use the built-in public lesson.")
        with (base/"model.safetensors").open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==WEIGHTS, "Unexpected SmolLM2 weights.")
        revision = REVISION
    identity = checkpoint_id(base)
    import torch
    torch.set_num_threads(2)
    model, tok = load_local(base, device)
    pack = measure(model, tok, plan, name, revision, identity)
    if public:
        require(pack["model"]["parameters"]==1711376384, "Unexpected parameter count.")
    digest = save_new(out, pack)
    print(len(rows), "prompts ·", pack["model"]["parameters"], "frozen parameters · SHA-256", digest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",required=True,type=Path)
    parser.add_argument("--lesson",required=True,type=Path)
    parser.add_argument("--name",default="local-model")
    parser.add_argument("--device",choices=["cpu","cuda","mps"],default="cpu")
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    try:
        prepare(args.base, args.lesson, args.out, args.device, args.name)
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        sys.exit(str(exc))
