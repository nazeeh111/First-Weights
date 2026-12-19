"""Pure configuration, deterministic sampling and provenance. No model dependencies."""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

FORMAT = "first-weights/lora-1"
TRACE = "first-weights/lora-trace-1"
SIDES = ("A", "B")


def require(value, message):
    if not value:
        raise ValueError(message)


def read_json(file: Path, maximum=1_048_576):
    require(file.stat().st_size <= maximum, "JSON file too large")
    return json.loads(file.read_text(encoding="utf-8"))


def checked(cfg):
    integers = {"rank": (1, 64), "alpha": (1, 256), "layers": (1, 128),
                "seed": (0, 2**32-1), "context": (4, 512), "batch": (1, 8),
                "steps": (1, 4096), "every": (1, 512), "ramp": (0, 512)}
    numbers = {"rateA": (1e-7, .05), "rateB": (1e-7, .05),
               "decay": (0, 1), "clip": (.01, 100)}
    keys = set(integers) | set(numbers) | {"format", "schedule", "targets"}
    require(type(cfg) is dict and set(cfg) == keys and cfg["format"] == FORMAT,
            "Use a First Weights LoRA recipe with only the documented keys")
    for k, (lo, hi) in integers.items():
        require(type(cfg[k]) is int and lo <= cfg[k] <= hi, f"Invalid integer {k}")
    for k, (lo, hi) in numbers.items():
        require(type(cfg[k]) in (int, float) and math.isfinite(cfg[k]) and lo <= cfg[k] <= hi,
                f"Invalid value for {k}")
    require(cfg["ramp"] <= cfg["steps"], "Warmup is longer than the run")
    require(cfg["schedule"] in ("constant", "cosine"), "Invalid learning-rate schedule")
    require(cfg["schedule"] != "cosine" or cfg["steps"] > max(1, cfg["ramp"]),
            "Cosine decay requires an update after warmup")
    require(cfg["targets"] in ("qv", "qkvo"), "Use qv or qkvo projections")
    require(math.ceil(cfg["steps"]/cfg["every"]) <= 256, "Choose at most 256 evaluation intervals")
    return dict(cfg)


def rate(cfg, side, step):
    base = cfg["rate"+side]
    if step <= cfg["ramp"] and cfg["ramp"]:
        return base * step / cfg["ramp"]
    if cfg["schedule"] == "constant":
        return base
    peak = max(1, cfg["ramp"])
    t = (step-peak)/(cfg["steps"]-peak)
    return base*(.1+.45*(1+math.cos(math.pi*t)))


def offsets(cfg, step, size):
    require(size > cfg["context"], "Need at least one complete window with a target")
    rng = random.Random((cfg["seed"] << 16) + step)
    return [rng.randrange(size-cfg["context"]) for _ in range(cfg["batch"])]


def validation_offsets(size, context):
    count = min(4, (size-1)//context)
    require(count > 0, "Validation portion needs a full window and a target")
    return [j*(size-1)//count for j in range(count)]


def digest_files(root):
    # Include tokenizer assets and every shard. Do not serialize absolute paths.
    digest = hashlib.sha256()
    files = [p for p in root.iterdir() if p.is_file() and p.suffix in
             (".json", ".safetensors", ".model", ".txt", ".tiktoken")]
    require(any(p.suffix == ".safetensors" for p in files), "Expected local safetensors model weights")
    require(not (root / "adapter_config.json").exists(), "Use a local base checkpoint, not an adapter directory")
    for p in sorted(files):
        digest.update(p.name.encode("utf-8")+b"\x00")
        digest.update(p.stat().st_size.to_bytes(8, "big"))
        with p.open("rb") as raw:
            for chunk in iter(lambda: raw.read(4*1024*1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def data_id(raw, recipe, model):
    return hashlib.sha256(raw+b"\x00"+json.dumps(recipe,sort_keys=True).encode()+model.encode()).hexdigest()


def prepare_probes(rows, encode, context):
    """Require a single distinct next token under this tokenizer, including whitespace."""
    require(type(rows) is list and 1<=len(rows)<=8, "Supply 1 to 8 probe questions")
    result=[]
    for i,obj in enumerate(rows):
        require(type(obj) is dict and set(obj)=={"prompt","answer"}, "A probe needs a prompt and answer")
        prompt,answer=obj["prompt"],obj["answer"]
        require(type(prompt) is str and 1<=len(prompt)<=512 and type(answer) is str and 1<=len(answer)<=48,
                "Use short, nonempty prompt and answer strings")
        ids=encode(prompt)
        whole=encode(prompt+answer)
        require(1<=len(ids)<=min(context,512), f"Check context length on probe {i+1}")
        require(len(whole)==len(ids)+1 and whole[:-1]==ids,
                f"Probe {i+1} must add exactly one token. Try including the leading space in the answer")
        result.append((ids,whole[-1],prompt))
    return result
