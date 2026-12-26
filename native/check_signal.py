"""An independent torch.autograd recreation of all six first epochs.

Uses serialized starting parameters and integerized messages from the JS
fixture. Rebuild the attention model, adjustment schedule, Adam moments,
step selection and single-label counterfactuals without any JS updates.
"""
import json
import math
from pathlib import Path
import subprocess
import traceback

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def logits(weights, vocab, rows):
    cursor = 0

    def take(in_width, out_width):
        nonlocal cursor
        size = in_width*out_width
        tensor = weights[cursor:cursor+size].view(in_width, out_width)
        cursor += size
        return tensor

    def rms(h):
        return h / (h.square().mean(-1, keepdim=True)+1e-5).sqrt()

    def heads(a):
        return a.view(len(rows), width, 3, 8).transpose(1, 2)

    token = take(vocab, 24)
    positions = take(24, 24)
    lengths = [len(row) for row in rows]
    width = max(lengths)
    x = torch.tensor([row+[0]*(width-len(row)) for row in rows], dtype=torch.long)
    h = token[x]+positions[:width]
    norm = rms(h)
    q, k, v = [heads(norm @ take(24, 24)) for _ in range(3)]
    # Padded positions lie after the query and cannot influence it.
    attended = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.)
    h = h + attended.transpose(1, 2).reshape(len(rows), width, 24) @ take(24, 24)
    h = h + torch.tanh(rms(h) @ take(24, 48)) @ take(48, 24)
    end = rms(h)[torch.arange(len(rows)), torch.tensor(lengths)-1]
    result = end @ take(24, 4)
    assert cursor == len(weights)
    return result


def update(tensors, vocab, batch, step, omitted=None):
    weights, m, v = tensors
    w = weights.detach().clone().requires_grad_()
    scores = logits(w.double(), vocab, [row["ids"] for row in batch])
    labels = torch.tensor([row["target"] if row["row"] != omitted else -100 for row in batch])
    loss = F.cross_entropy(scores, labels, reduction="sum")/len(batch)
    g = torch.autograd.grad(loss, w)[0].double()
    norm = float(torch.linalg.vector_norm(g))
    clip = 1/max(1, norm)
    rate = .006*(step/8 if step <= 8 else .1+.45*(1+math.cos(math.pi*(step-8)/(192-8))))
    m = (.9*m.double()+.1*clip*g).float()
    v = (.999*v.double()+.001*(clip*g)**2).float()
    m_hat = m.double()/(1-.9**step)
    v_hat = v.double()/(1-.999**step)
    w2 = (weights.double()*(1-rate*.01)-rate*m_hat/(v_hat.sqrt()+1e-8)).float()
    stats = dict(loss=loss.item(), norm=norm, clip=clip, rate=rate,
                 change=float(torch.linalg.vector_norm(w2.double()-weights.double())))
    return (w2, m, v), stats, g


def main():
    torch.set_num_threads(2)
    raw = subprocess.check_output(["node", "scripts/label-input.mjs"], cwd=ROOT)
    starts = json.loads(raw)
    trials = json.loads((ROOT/"results/label-signal.json").read_text())["trials"]
    assert len(starts) == len(trials) == 6
    errors = {"probability": 0., "optimizerMetric": 0., "gradient": 0.}
    predictions = flips = omissions = 0

    def error(name, a, b):
        assert math.isfinite(a) and math.isfinite(b)
        errors[name] = max(errors[name], abs(a-b))

    for start, trial in zip(starts, trials, strict=True):
        assert start["seed"] == trial["seed"] and start["steps"] == 192
        assert len(start["rows"]) == len({x["row"] for x in start["rows"]}) == 96
        w = torch.tensor(start["w"], dtype=torch.float32)
        assert len(w) == 14136
        state = (w, torch.zeros_like(w), torch.zeros_like(w))
        vocab = start["vocabulary"]
        experiments = {10: trial["fixed"]}
        if trial["first"]:
            experiments[trial["first"]["step"]] = trial["first"]

        def check(states, expected):
            nonlocal predictions
            p = logits(states[0].double(), vocab, [start["message"]])[0].softmax(0)
            predictions += 1
            for a, b in zip(p.tolist(), expected["probabilities"], strict=True):
                error("probability", a, b)
            answer = int(p.argmax())
            assert answer == expected["top"]
            return answer

        previous = check(state, trial["history"][0])
        first = None
        for step in range(1, 13):
            batch = start["rows"][8*(step-1):8*step]
            next_state, stats, grads = update(state, vocab, batch, step)
            top = check(next_state, trial["history"][step])
            if top != previous and first is None:
                first = step
            if step in experiments:
                info = experiments[step]
                assert info["matched"] and info["step"] == step
                for name, value in stats.items():
                    error("optimizerMetric", value, info["update"][name])
                largest = info["update"]["largest"]
                pos = largest["index"]
                error("gradient", float(grads[pos]), largest["gradient"])
                error("optimizerMetric", float(next_state[0][pos]), largest["after"])
                for x, item in zip(batch, info["results"], strict=True):
                    assert x["row"] == item["row"] and x["target"] == item["expected"]
                    counter, revised, _ = update(state, vocab, batch, step, item["row"])
                    changed = check(counter, item) != top
                    error("optimizerMetric", revised["norm"], item["gradientNorm"])
                    assert changed == item["flip"]
                    omissions += 1
                    flips += int(changed)
            state, previous = next_state, top
        assert first == (trial["first"]["step"] if trial["first"] else None)
    assert omissions == 80 and predictions == 158 and flips == 4
    assert max(errors.values()) < .001, errors
    report = {"torch": torch.__version__, "seeds": len(starts), "steps": 72,
              "omissions": omissions, "switches": flips, "probabilities": 4*predictions,
              "predictions": predictions, "allWinnersAgree": True, "maxAbsoluteError": errors}
    print("::notice::Label signal reference "+json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("::error::Label signal reference failed "+traceback.format_exc().replace("\n", " ")[-1600:])
        raise
