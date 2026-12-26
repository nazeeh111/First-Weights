"""Check the later decisions by training again with independent torch autograd.

JS supplies initial weights, tokenized examples, class indices and permutations.
No learned state, clipping coefficients, gradients or model outputs are used as
inputs to either training trajectory.
"""
import json
import math
import subprocess
import traceback

import torch

from .check_signal import ROOT, logits, update


def histories(start):
    rows = {r["row"]: r for r in start["rows"]}
    assert len(rows) == 96 and len(start["order"]) == 16
    assert all(sorted(p) == sorted(rows) for p in start["order"])
    order = [r for epoch in start["order"] for r in epoch]
    w = torch.tensor(start["w"], dtype=torch.float32)
    vocab = start["vocabulary"]
    assert w.numel() == 14136

    def score(state):
        out = logits(state[0].double(), vocab, [start["message"]])[0].softmax(0)
        assert torch.isfinite(out).all()
        return [int(out.argmax()), *out.tolist()]

    state = w, torch.zeros_like(w), torch.zeros_like(w)
    base, variants, altered = [], {}, {}
    for step in range(1, 193):
        batch = [rows[r] for r in order[8*(step-1):8*step]]
        if step == 10:
            variants = {item["row"]: state for item in batch}
            altered = {row: [] for row in variants}
        # JS stores intermediate activations in float32. As in the
        # first-epoch check, use double for attention and float32 for
        # the weight gradients and published optimizer states.
        def advance(tensors, skip=None):
            return update(tensors, vocab, batch, step, skip)[0]

        state = advance(state)
        if step >= 9:
            base.append(score(state))
        for row, model in variants.items():
            variants[row] = advance(model, row if step == 10 else None)
            altered[row].append(score(variants[row]))
    return base, altered


def main():
    torch.set_num_threads(1)
    raw = subprocess.check_output(["node", "scripts/label-input.mjs"], cwd=ROOT)
    starts = json.loads(raw)
    reference = json.loads((ROOT/"results/after-label.json").read_text())
    assert [t["seed"] for t in starts] == [42, 17, 151, 411, 727, 1601]
    errors = []
    predictions = winners = 0
    splits = []
    seen = 0

    def compare(recreated, saved):
        nonlocal predictions, winners
        for actual, expected in zip(recreated, saved, strict=True):
            predictions += 1
            winners += int(actual[0] == expected[0])
            errors.extend(abs(x-y) for x, y in zip(actual[1:], expected[1:], strict=True))

    for start, trial in zip(starts, reference["trials"], strict=True):
        seed = start["seed"]
        assert seed == trial["seed"]
        base, alternative = histories(start)
        assert len(base) == 184 and len(alternative) == 8
        compare(base, trial["original"])
        for item in trial["omissions"]:
            row = item["row"]
            revised = alternative[row]
            compare(revised, item["altered"])
            different = [10+i for i, p in enumerate(revised) if p[0] != base[i+1][0]]
            if different:
                splits.append([seed, row, different])
            seen += 1
    assert seen == 48 and predictions == 6*(184+8*183)
    assert len(errors) == 4*predictions and all(map(math.isfinite, errors))
    data = {"torch": torch.__version__, "seeds": len(starts), "omissions": seen,
            "optimizerUpdates": len(starts)*192+seen*183, "differentSteps": splits,
            "predictions": predictions, "winners": winners, "probabilities": len(errors),
            "maxProbabilityError": max(errors), "meanProbabilityError": sum(errors)/len(errors)}
    print("::notice::After label reference "+json.dumps(data, allow_nan=False))
    assert predictions == winners, "Independent top choices differ"
    assert max(errors) < .001, "Probability difference exceeds 0.1 percentage point"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("::error::After label check failed "+traceback.format_exc().replace("\n", " ")[-1200:])
        raise
