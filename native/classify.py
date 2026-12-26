"""Build, resume, score and use local classifiers without contacting a model service."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .class_data import DEFAULTS, examples, lines, predictions, valid_text
from .recipe import require


def parser():
    tool = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = tool.add_subparsers(required=True, dest="action")
    export = actions.add_parser('export', help='write an adapter for the offline browser lab', allow_abbrev=False)
    export.add_argument('--base', type=Path, required=True)
    export.add_argument('--model', type=Path, required=True, help='Run directory (best) or a specific epoch')
    export.add_argument('--out', type=Path, required=True, help='New .fwsequence.json file')
    for action, help_text in (("train", "start a new local classifier"),
                              ("resume", "continue a complete epoch checkpoint into a new directory"),
                              ("evaluate", "score validation or the final reserved test split"),
                              ("predict", "score one message per line and write a review CSV")):
        cmd = actions.add_parser(action, help=help_text, allow_abbrev=False)
        cmd.add_argument("--base", type=Path, required=True, help="Local Llama base checkpoint with safetensors")
        cmd.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
        if action != "train":
            cmd.add_argument("--model", type=Path, required=True, help="First Weights epoch directory")
        if action != "predict":
            cmd.add_argument("--data", type=Path, required=True, help="Training examples JSONL exported by Build")
        if action != "evaluate":
            cmd.add_argument("--out", type=Path, required=True, help="New directory or CSV file")
        if action in ("train", "resume"):
            cmd.add_argument("--epochs", type=int, required=action == "resume", default=3, help="Total epochs")
        if action == "train":
            for k, value in DEFAULTS.items():
                cmd.add_argument("--"+k.replace("_", "-"), type=type(value), default=value,
                                 help=f"Default {value}")
        if action == "evaluate":
            cmd.add_argument("--split", choices=("validation", "test"), default="validation")
        if action == "predict":
            cmd.add_argument("--in", type=Path, required=True, dest="messages", help="UTF-8 messages file")
            cmd.add_argument("--threshold", type=float, default=.65)
            cmd.add_argument("--review-label", help="Always flag this label, regardless of score")
    return tool


def run(args):
    if args.action != "evaluate":
        require(not args.out.exists(), "Use a fresh output location.")
        require(not args.out.resolve().is_relative_to(args.base.resolve()),
                "Keep output outside the base model directory.")
    if args.action == "export":
        from .sequence_export import export
        return export(args.base, args.model, args.out)
    if args.action == "predict":
        messages = lines(args.messages)
        require(all(valid_text(s) for s in messages) and 0 <= args.threshold <= 1, "Invalid messages or threshold.")
    else:
        data = examples(args.data)
    from .class_net import infer, load, score, tokenize, train
    if args.action in ("train", "resume"):
        cfg = {k: getattr(args, k) for k in DEFAULTS} if args.action == "train" else None
        return train(args.base, data, args.out, args.device, args.epochs,
                     cfg=cfg, resume=getattr(args, "model", None))
    record, net, tok, device = load(args.base, args.model, args.device)
    cfg, labels = record["settings"], record["labels"]
    if args.action == "predict":
        scores, truncated = infer(net, tok, messages, cfg, device)
        return predictions(args.out, messages, labels, scores, truncated, args.threshold, args.review_label)
    groups, names, fingerprint = data
    require(labels == names and record["examples"] == fingerprint, "Use the original examples and splits.")
    group = groups[args.split]
    require(group, "This project does not contain that split.")
    if args.split == "test":
        used, _ = tokenize(tok, [t for key in ("train", "validation") for t, _ in groups[key]], cfg["context"])
        holdout, _ = tokenize(tok, [t for t, _ in group], cfg["context"])
        require(set(map(tuple, used)).isdisjoint(map(tuple, holdout)),
                "Test messages collide with development inputs after tokenization or truncation.")
    summary, _ = score(net, tok, group, labels, cfg, device)
    return {"split": args.split, "epoch": record["epoch"], **summary}


def main():
    tool = parser()
    try:
        result = run(tool.parse_args())
    except ModuleNotFoundError as err:
        tool.error(f"Install the local trainer from native/requirements.txt first. Missing {err.name}.")
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as err:
        tool.error(str(err))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
