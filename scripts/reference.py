"""Independent scalar reverse-mode differentiation for the tiny decoder.

Python 3.10+ standard library. No engine imports or shared derivative routines.
Consumes JSON batches, initial state and reference outputs from Node. Each
comparison starts from the exact same Float32 inputs and optimizer history.
"""
import json
import math
from pathlib import Path
import subprocess
import sys


class Scalar:
    __slots__ = ("x", "grad")

    def __init__(self, x):
        self.x = x
        self.grad = 0.0

    def __add__(self, other):
        if not isinstance(other, Scalar):
            return unary(self, self.x + other, 1)
        out = Scalar(self.x + other.x)
        tape.append((out, self, 1, other, 1))
        return out

    __radd__ = __add__

    def __mul__(self, other):
        if not isinstance(other, Scalar):
            return unary(self, self.x * other, other)
        out = Scalar(self.x * other.x)
        tape.append((out, self, other.x, other, self.x))
        return out

    __rmul__ = __mul__


def unary(a, value, derivative):
    out = Scalar(value)
    tape.append((out, a, derivative, None, None))
    return out


def exp(a):
    value = math.exp(a.x)
    return unary(a, value, value)


def log(a):
    return unary(a, math.log(a.x), 1 / a.x)


def power(a, degree):
    return unary(a, a.x ** degree, degree * a.x ** (degree - 1))


def tanh(a):
    value = math.tanh(a.x)
    return unary(a, value, 1 - value * value)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def project(vector, matrix):
    return [dot(vector, column) for column in zip(*matrix)]


def normalize(vector):
    scale = power(dot(vector, vector) * (1 / len(vector)) + 1e-5, -0.5)
    return [v * scale for v in vector]


def plus(a, b):
    return [x + y for x, y in zip(a, b, strict=True)]


def softmax(values):
    high = max(x.x for x in values)
    probs = [exp(v + (-high)) for v in values]
    inv = power(sum(probs), -1)
    return [p * inv for p in probs]


def predict(context, token, position, blocks, readout, heads):
    h = [plus(token[t], position[i]) for i, t in enumerate(context)]
    width = len(h[0]) // heads
    for q, k, v, out, up, down in blocks:
        inputs = list(map(normalize, h))
        queries, keys, values = [[project(row, m) for row in inputs] for m in (q, k, v)]
        updated = []
        for t, query in enumerate(queries):
            mixture = []
            for head in range(heads):
                span = slice(head * width, (head + 1) * width)
                scores = [dot(query[span], key[span]) * (width ** -0.5) for key in keys[:t+1]]
                weights = softmax(scores)
                mixture.extend(project(weights, [row[span] for row in values[:t+1]]))
            residual = plus(h[t], project(mixture, out))
            hidden = [tanh(x) for x in project(normalize(residual), up)]
            updated.append(plus(residual, project(hidden, down)))
        h = updated
    return [project(normalize(row), readout) for row in h]


def reference(case, batch, step):
    tape.clear()
    params = [Scalar(v) for v in batch["weights"]]
    cursor = 0

    def matrix(n, m):
        nonlocal cursor
        rows = [params[cursor+i*m:cursor+(i+1)*m] for i in range(n)]
        cursor += n * m
        return rows

    spec = case["spec"]
    d, t, v = spec["width"], spec["context"], case["vocab"]
    token, position = matrix(v, d), matrix(t, d)
    blocks = []
    for _ in range(spec["layers"]):
        blocks.append([matrix(d, d) for _ in range(4)] + [matrix(d, 2*d), matrix(2*d, d)])
    readout = matrix(d, v)
    assert cursor == len(params)
    logits = []
    for i in range(0, len(batch["x"]), t):
        logits.extend(predict(batch["x"][i:i+t], token, position, blocks, readout, spec["heads"]))
    # Remove the term from the sum, keeping the full batch denominator.
    objective = sum(log(softmax(row)[j]) for k, (row, j) in
                    enumerate(zip(logits, batch["y"], strict=True)) if k != batch["omitted"]) * (-1 / len(logits))
    objective.grad = 1
    for output, left, dl, right, dr in reversed(tape):
        left.grad += output.grad * dl
        if right is not None:
            right.grad += output.grad * dr

    g = [p.grad for p in params]
    norm = math.sqrt(sum(x*x for x in g))
    tuning = spec.get("tuning", {})
    clipped = [x / max(1, norm / tuning.get("clip", 1)) for x in g]
    ramp = tuning.get("ramp", 0)
    rate = case["rate"]
    if step <= ramp:
        rate *= step / ramp
    elif tuning.get("cosine"):
        phase = (step - max(ramp, 1)) / (tuning["end"] - max(ramp, 1))
        rate *= .55 + .45 * math.cos(math.pi * min(1, phase))
    m = [0.9*a + 0.1*x for a, x in zip(batch["m"], clipped)]
    v = [0.999*b + 0.001*x*x for b, x in zip(batch["v"], clipped)]
    w = [p.x * (1 - rate * tuning.get("decay", 0)) - rate * a / (1 - 0.9**step) / (math.sqrt(b / (1 - 0.999**step)) + 1e-8)
         for p, a, b in zip(params, m, v, strict=True)]
    return {"loss": [objective.x], "logits": [x.x for row in logits for x in row],
            "gradients": g, "afterM": m, "afterV": v, "after": w}


def evaluate(case):
    runs = []
    for i, batch in enumerate(case["steps"], 1):
        ref = reference(case, batch, i)
        batch["loss"] = [batch["loss"]]
        errors = {}
        for field, values in ref.items():
            diffs = [abs(a-b) for a, b in zip(values, batch[field], strict=True)]
            if not all(math.isfinite(x) for x in diffs):
                raise ValueError("Non-finite reference output")
            errors[field] = max(diffs)
            if errors[field] > tolerances[field]:
                raise ValueError((case["spec"], i, field, errors[field], diffs.index(max(diffs))))
        runs.append(errors)
    return {"spec": case["spec"], "parameterCount": len(batch["weights"]), "maxAbsoluteErrorsByStep": runs}


tape = []
tolerances = {"loss": 1e-5, "logits": 1e-5, "gradients": 1e-5, "afterM": 2e-6, "afterV": 2e-7, "after": 2e-4}
if __name__ == "__main__":
    raw = subprocess.check_output(["node", "scripts/reference-input.mjs"], cwd=Path(__file__).resolve().parents[1])
    results = [evaluate(case) for case in json.loads(raw)]
    print(json.dumps({"python": sys.version.split()[0], "tolerances": tolerances, "cases": results}, indent=2))
