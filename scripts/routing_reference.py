"""Recompute the intervention with full Python forward passes from public weights.

No tape offsets, saved activations or layer outputs are shared with JavaScript.
Float64 arithmetic from the same float32 checkpoint is an independent check of
the win/lose decisions and the reported probabilities for the public example.
"""
import base64
import json
import math
from pathlib import Path
import struct
import subprocess

root = Path(__file__).resolve().parents[1]


def dot(x, y):
    return math.fsum(a * b for a, b in zip(x, y, strict=True))


def normalize(x):
    scale = math.sqrt(1e-5 + dot(x, x) / len(x))
    return [a / scale for a in x]


def softmax(x):
    offset = max(x)
    exp = [math.exp(a - offset) for a in x]
    return [a / sum(exp) for a in exp]


def add(x, y):
    return [a + b for a, b in zip(x, y, strict=True)]


def linear(x, matrix):
    return [dot(x, column) for column in zip(*matrix)]


def decoder(raw, ids, vocab, muted, restore=None, head=None, saved=None):
    weights = iter(struct.unpack("<4608f", base64.b64decode(raw, validate=True)))

    def matrix(height=16, width=16):
        return [[next(weights) for _ in range(width)] for _ in range(height)]

    tokens, positions = matrix(vocab), matrix(12)
    hidden = [add(tokens[token], positions[t]) for t, token in enumerate(ids)]
    factors = {}
    for layer in range(2):
        query, key, value, projection = [matrix() for _ in range(4)]
        expand, reduce = matrix(16, 32), matrix(32, 16)
        norm = [normalize(x) for x in hidden]
        result = []
        for i, x in enumerate(hidden):
            parts = []
            for h in [0, 1]:
                section = slice(h * 8, h * 8 + 8)
                q = linear(norm[i], query)[section]
                keys = [linear(n, key)[section] for n in norm[:i+1]]
                vals = [linear(n, value)[section] for n in norm[:i+1]]
                row = softmax([dot(q, k) / math.sqrt(8) for k in keys])
                if layer == 1 and i == len(ids)-1:
                    factors[h] = (row, vals)
                    if h == head:
                        if restore in ("row", "both"):
                            row = saved[h][0]
                        if restore in ("value", "both"):
                            vals = saved[h][1]
                if layer == 0 and h == muted and i == 2:
                    parts.extend([0.0] * 8)
                else:
                    parts.extend(linear(row, vals))
            mix = add(x, linear(parts, projection))
            mlp = [math.tanh(a) for a in linear(normalize(mix), expand)]
            result.append(add(mix, linear(mlp, reduce)))
        hidden = result
    probs = softmax(linear(normalize(hidden[-1]), matrix(16, vocab)))
    assert next(weights, None) is None
    return probs, factors


def check():
    recording = json.loads((root / "docs/runs/copy.json").read_text())["body"]
    vocab = recording["vocab"]
    ids = [vocab.index(c) for c in "BEACHBE"]
    target = vocab.index("A")
    cases = json.loads(subprocess.check_output(["node", "scripts/routing-reference.mjs"], cwd=root))
    diffs = []

    def compare(p, measured):
        assert p.index(max(p)) == measured["top"]
        assert abs(sum(p) - 1) < 1e-12
        diffs.extend((abs(p[target] - measured["p"]), abs(max(p) - measured["confidence"])))

    assert len(cases) == 12
    for case in cases:
        track = recording["pairs"][0][case["side"]]
        weights = next(s["w"] for s in track["saved"] if s["step"] == case["step"])
        inputs = (weights, ids, len(vocab))
        base, factors = decoder(*inputs, None)
        compare(base, case["clean"])
        muted = case["upstream"]
        compare(decoder(*inputs, muted)[0], case["muted"])
        for head in [0, 1]:
            for change in ["neither", "row", "value", "both"]:
                probs, _ = decoder(*inputs, muted, change, head, factors)
                compare(probs, case["heads"][head][change])
    assert len(diffs) == 240 and max(diffs) < 1e-5
    return {"prompt": "BEACHBE", "steps": [128, 320, 640], "branches": ["A", "B"],
            "forwardPasses": len(diffs) // 2, "probabilities": len(diffs),
            "allWinnersAgree": True, "maximumProbabilityError": max(diffs), "tolerance": 1e-5}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
