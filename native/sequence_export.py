"""Pack a trained sequence head and internal LoRA factors for the static lab.

The base model stays separate. The browser reader uses the same per-tensor
tile ordering to identify the three local inference files after streaming.
"""
import base64
import hashlib
import json
from pathlib import Path

from .recipe import digest_files, read_json, require

FORMAT = "first-weights/sequence-browser-1"
TILE = 4 * 1024**2


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def browser_identity(base):
    cfg = base/"config.json"
    tok = base/"tokenizer.json"
    weights = base/"model.safetensors"
    require(cfg.stat().st_size <= 1024**2 and tok.stat().st_size <= 16*1024**2
            and weights.stat().st_size <= 4*1024**3, "Use a single unquantized model up to 4 GiB.")
    with weights.open("rb") as stream:
        prefix = stream.read(8)
        length = int.from_bytes(prefix, "little")
        require(0 < length <= 1024**2 and length % 8 == 0, "Invalid safetensors header.")
        raw = stream.read(length)
        tensors = json.loads(raw)
        refs = ["first-weights/tiles-1", sha(cfg.read_bytes()), sha(tok.read_bytes()), sha(prefix+raw)]
        for name in sorted(set(tensors)-{"__metadata__"}):
            item = tensors[name]
            start, end = item["data_offsets"]
            size = {"F32": 4, "F16": 2, "BF16": 2}[item["dtype"]]
            stride = size * item["shape"][-1]
            block = TILE//stride*stride
            require(0 < stride <= TILE and 0 <= start < end <= weights.stat().st_size-8-length,
                    "Unsupported tensor shape or size.")
            stream.seek(8+length+start)
            hashes = []
            for i in range(start, end, block):
                part = stream.read(min(end-i, block))
                require(len(part) == min(end-i, block), "Incomplete base checkpoint.")
                hashes.append(sha(part))
            refs.append([name, hashes])
    return sha(encode(refs))


def epoch_folder(path):
    if (path/"record.json").is_file():
        return path
    summary = read_json(path/"summary.json")
    best = summary["best"]
    require(type(best) is int and 1 <= best <= 60 and not summary.get("bestInPreviousRun"),
            "Point --model to the best epoch directory in the previous run.")
    return path/f"epoch-{best:04d}"


def export(base: Path, model: Path, out: Path):
    from .class_net import checkpoint, load_file, torch
    require(not out.exists() and out.name.endswith(".fwsequence.json"),
            "Use a new file ending in .fwsequence.json.")
    epoch = epoch_folder(model)
    record = checkpoint(epoch, digest_files(base))
    config = read_json(base/"config.json")
    settings = record["settings"]
    width, depth = config["hidden_size"], config["num_hidden_layers"]
    kv = width * config["num_key_value_heads"] // config["num_attention_heads"]
    rank = settings["rank"]
    require(width <= 2048 and depth <= 32 and config["intermediate_size"] <= 8192 and
            config["model_type"] == "llama" and config["architectures"] == ["LlamaForCausalLM"],
            "Browser inference needs a compatible dense SmolLM2 base.")
    require((epoch/"adapter_model.safetensors").stat().st_size <= 11*1024**2,
            "Use a lower rank or fewer adapted layers for browser export.")
    weights = load_file(str(epoch/"adapter_model.safetensors"))

    def pack(suffix, rows, cols):
        matches = [name for name in weights if name.endswith("."+suffix)]
        require(len(matches) == 1, f"Expected one {suffix} matrix.")
        w = weights.pop(matches[0])
        require(w.shape == (rows, cols) and w.dtype == torch.float32 and torch.isfinite(w).all().item(),
                "Incompatible trained tensor.")
        return base64.b64encode(w.numpy().astype("<f4", copy=False).tobytes()).decode("ascii")

    adapters = []
    for i in range(depth-settings["layers"], depth):
        parts = {}
        for key, size in (("q", width), ("v", kv)):
            prefix = f"layers.{i}.self_attn.{key}_proj.lora_"
            parts[key] = [pack(prefix+"A.weight", rank, width), pack(prefix+"B.weight", size, rank)]
        adapters.append(parts)
    head = pack("score.weight", len(record["labels"]), width)
    require(not weights, "Unexpected adapter tensors.")
    payload = dict(format=FORMAT, base=browser_identity(base), width=width, depth=depth, kv=kv,
                   rank=rank, epoch=record["epoch"], labels=record["labels"], context=settings["context"],
                   adapters=adapters, head=head)
    data = encode(dict(payload=payload, sha256=sha(encode(payload))))+b"\n"
    require(len(data) <= 16*1024**2, "Browser adapter file exceeds 16 MiB.")
    with out.open("xb") as stream:
        stream.write(data)
    return dict(bytes=len(data), epoch=record["epoch"], labels=len(record["labels"]),
                rank=rank, layers=len(adapters), identity=payload["base"])
