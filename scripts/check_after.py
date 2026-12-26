"""Check every saved pair and recompute summaries without the JS analysis."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((root/"results"/name).read_text())


def distance(a, b):
    return sum(abs(x-y) for x, y in zip(a[1:], b[1:], strict=True))/2


def audit():
    raw = read("after-label.json")
    initial = read("label-signal.json")
    assert raw["format"] == "first-weights/after-label-study-1"
    assert (raw["pilot"], raw["step"], raw["end"]) == (42, 10, 192)
    names = {"docs/engine/after-label.js", "research/after-label.md", "research/after-label.mjs",
             "results/label-signal.json"} | {p for p in initial["sources"] if p.startswith("docs/")}
    assert set(raw["sources"]) == names
    for path in names:
        assert sha256((root/path).read_bytes()).hexdigest() == raw["sources"][path], path

    def vector(data):
        assert len(data) == 5
        p = data[1:]
        assert all(math.isfinite(x) and 0 <= x <= 1 for x in p)
        assert abs(sum(p)-1) < 1e-6 and data[0] == p.index(max(p))

    assert json.loads((root/'docs/runs/after.json').read_text()) == raw['trials'][0]
    output, affected = [], []
    assert [r["seed"] for r in raw["trials"]] == [42, 17, 151, 411, 727, 1601]
    for row, earlier in zip(raw["trials"], initial["trials"], strict=True):
        seed = row["seed"]
        assert earlier["seed"] == seed
        left = row["original"]
        assert len(left) == 184 and len(row["omissions"]) == 8
        for p in left:
            vector(p)
        for i, point in enumerate(earlier["history"][9:]):
            assert left[i][0] == point["top"] and distance(left[i], [0]+point["probabilities"]) < 1e-6
        counts, marks = [], []
        delayed = immediate = 0
        for item, previous in zip(row["omissions"], earlier["fixed"]["results"], strict=True):
            right = item["altered"]
            assert item["row"] == previous["row"] and len(right) == 183
            assert 13 <= item["nextExposure"] <= 24
            assert distance(right[0], [0]+previous["probabilities"]) < 1e-6
            switches = []
            for i, p in enumerate(right):
                vector(p)
                if left[i+1][0] != p[0]:
                    switches.append(i+10)
            if switches:
                affected.append([seed, item['row'], switches])
            assert item["immediate"] == previous["flip"] == (10 in switches)
            later = [i for i in switches if i > 10]
            assert item["later"] == dict(count=len(later), first=later[0] if later else None,
                                         last=later[-1] if later else None,
                                         periods=sum(1 for v in later if v-1 not in later))
            tv = [distance(left[j-9], right[j-10]) for j in (10, 60, 192)]
            assert len(item["tv"]) == 3 and max(abs(x-y) for x, y in zip(tv, item["tv"])) < 1e-12
            marks.append(tv)
            immediate += int(10 in switches)
            delayed += int(bool(later) and 10 not in switches)
            counts.append(len(later))
            if seed == 42 and item["row"] in (16, 41, 114):
                assert switches == {16: [20], 41: [], 114: [10, 17]}[item["row"]]
        output.append(dict(seed=seed, immediate=immediate, anyLater=sum(c > 0 for c in counts),
                           delayed=delayed, disagreements=sum(counts), fraction=mean(counts)/182,
                           meanTV=list(map(mean, zip(*marks, strict=True)))))
    reference = read("after-reference.json")
    assert reference["differentSteps"] == affected
    assert reference["predictions"] == reference["winners"] == 9888
    assert reference["probabilities"] == 39552 and reference["maxProbabilityError"] < .001
    follow = output[1:]
    values = [r["fraction"] for r in follow]
    return dict(perSeed=output, followUp=dict(seeds=len(follow), trials=len(follow)*8,
                mean=mean(values), minimum=min(values), maximum=max(values),
                anyLater=sum(r["anyLater"] for r in follow), delayed=sum(r["delayed"] for r in follow),
                disagreements=sum(r["disagreements"] for r in follow),
                meanTV=list(map(mean, zip(*(r["meanTV"] for r in follow), strict=True)))))


if __name__ == "__main__":
    print("::notice::After label summary "+json.dumps(audit(), allow_nan=False))
