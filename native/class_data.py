"""Portable labeled examples. No model downloads or ML dependencies."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import unicodedata
from pathlib import Path

from .recipe import require

ROLES = ("train", "validation", "test")
DEFAULTS = dict(seed=42, context=64, layers=2, rank=8, batch=8, rate=.001, head_rate=.003)
FORMAT = "first-weights/sequence-classifier-1"


def checked(settings):
    require(isinstance(settings, dict) and set(settings) == set(DEFAULTS),
            "Unexpected classifier settings.")
    for key, low, high in [("seed", 0, 2**32-1), ("context", 8, 512), ("layers", 1, 64),
                           ("rank", 1, 64), ("batch", 1, 64)]:
        value = settings[key]
        require(type(value) is int and low <= value <= high, f"Invalid {key}. Use {low} to {high}.")
    for key in ("rate", "head_rate"):
        value = settings[key]
        require(type(value) in (int, float) and 1e-7 <= value <= .05, f"Invalid {key}.")
    return settings


def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", s).lower().split())


def lines(path: Path):
    require(path.is_file() and 0 < path.stat().st_size <= 16*1024*1024,
            "Use a nonempty UTF-8 file up to 16 MiB.")
    result = [v.strip() for v in path.read_text(encoding="utf-8-sig").split("\n") if v.strip()]
    require(0 < len(result) <= 10000, "Use one to 10,000 nonempty lines.")
    return result


def valid_text(text):
    return isinstance(text, str) and text.strip() and "\x00" not in text and \
        len(text.encode("utf-16-le")) <= 8192


def examples(path: Path):
    groups = {role: [] for role in ROLES}
    seen, labels = set(), {}
    digest = hashlib.sha256()
    for i, line in enumerate(lines(path), start=1):
        try:
            item = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"Invalid JSONL at row {i}. Use the Build examples export.") from exc
        require(isinstance(item, dict) and set(item) == {"text", "label", "split"},
                f"Row {i} needs exactly text, label and split.")
        text, label, split = item["text"], item["label"], item["split"]
        require(valid_text(text) and split in ROLES, f"Invalid message or split on row {i}.")
        require(isinstance(label, str) and label and label == unicodedata.normalize("NFKC", label).strip()
                and len(label.encode("utf-16-le")) <= 96
                and all(not unicodedata.category(c).startswith("C") for c in label),
                f"Invalid label on row {i}.")
        require(labels.setdefault(normalized(label), label) == label, f"Inconsistent label on row {i}.")
        key = normalized(text)
        require(key not in seen, f"Repeated text on row {i}. Check for split overlap.")
        seen.add(key)
        groups[split].append((text.strip(), label))
        digest.update(json.dumps([text.strip(), label, split], ensure_ascii=False).encode() + b"\n")
    names = sorted(labels.values(), key=lambda s: s.encode("utf-16-be"))
    require(2 <= len(names) <= 32 and {label for _, label in groups["train"]} == set(names),
            "Use 2 to 32 labels with examples of each in training.")
    require(groups["validation"], "Reserve examples for validation.")
    return groups, names, digest.hexdigest()


def order(n, seed, epoch):
    indices = list(range(n))
    random.Random((seed << 32) + epoch).shuffle(indices)
    return indices


def metrics(targets, scores, count):
    require(len(targets) == len(scores) > 0, "No examples for this split.")
    matrix = [[0]*count for _ in range(count)]
    losses, correct = [], 0
    for target, logits in zip(targets, scores):
        require(len(logits) == count and all(math.isfinite(n) for n in logits), "Invalid logits.")
        top = max(range(count), key=logits.__getitem__)
        matrix[target][top] += 1
        correct += int(top == target)
        losses.append(math.log(math.fsum(math.exp(v-logits[top]) for v in logits))
                      + (logits[top]-logits[target]))
    f1 = []
    for j, row in enumerate(matrix):
        total = sum(row) + sum(r[j] for r in matrix)
        if total:
            f1.append(2*row[j]/total)
    return dict(matrix=matrix, correct=correct, total=len(targets), accuracy=correct/len(targets),
                loss=math.fsum(losses)/len(losses), macroF1=math.fsum(f1)/len(f1))


def predictions(out, messages, labels, scores, truncated, threshold, review_label=None):
    require(len(messages) == len(scores) == len(truncated) > 0 and 0 <= threshold <= 1,
            "Invalid predictions or threshold.")
    require(review_label is None or review_label in labels, "Select an existing label for review.")

    def cell(s):
        return "'"+s if s.lstrip().startswith(("=", "+", "@", "-")) else s

    reviewed = 0
    rows = []
    for text, values, cut in zip(messages, scores, truncated):
        require(len(values) == len(labels) and all(math.isfinite(n) for n in values), "Invalid logits.")
        top = max(range(len(labels)), key=values.__getitem__)
        score = 1 / math.fsum(math.exp(n-values[top]) for n in values)
        label = labels[top]
        reason = ("Input truncated" if cut else "Review label" if label == review_label
                  else "Below threshold" if score < threshold else "")
        reviewed += int(bool(reason))
        rows.append([cell(text), cell(label), score, bool(reason), reason])
    with out.open("x", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(["text", "label", "score", "review", "reason"])
        writer.writerows(rows)
    return dict(scored=len(rows), review=reviewed)
