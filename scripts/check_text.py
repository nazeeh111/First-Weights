"""Recalculate intent, acceptance and out-of-scope metrics without the JS trainer."""
import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

SOURCE = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
NAMES = sorted("book_flight flight_status lost_luggage carry_on book_hotel car_rental "
               "restaurant_reservation restaurant_suggestion directions traffic".split())
SEEDS = (17, 42, 151)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12), (a, b)


def validate(path, other, baseline=None, source=None):
    report = json.loads(path.read_text())
    assert report["fileSHA256"] == SOURCE
    names = sorted(NAMES+(["Other"] if other else []))
    assert report["intents"] == names
    expected_columns = ["label", "winner", "score", "matched", "words", "truncated", "scoreReview",
                        "coverageReview"] + (["policyReview"] if other else []) + ["targetProbability"]
    assert report["columns"] == expected_columns
    required = {"docs/engine/"+file+".js" for file in ("text-data", "text-trainer", "text-runtime",
                                                         "graph", "cpu", "model", "data")}
    required.update(["research/text-protocol.md", "research/text-benchmark.mjs"])
    if other:
        required.add("research/text-review.md")
    assert set(report["sources"]) == required
    for name in required:
        assert digest(name) == report["sources"][name], "Source changed. Replicate before updating "+name
    if source:
        assert digest(source) == SOURCE
        raw = json.loads(source.read_text())
        assert len(raw["oos_test"]) == 1000
        wanted = [names.index(y) for _, y in raw["test"] if y in NAMES]
    runs = report["runs"]
    assert [r["seed"] for r in runs] == list(SEEDS)
    assert len({r["params"] for r in runs}) == 1
    print("\n"+path.name, report["device"], runs[0]["params"], "transformer parameters")
    rows, fixed = [], {}
    for run in runs:
        epoch = run["epoch"]
        h = run["validation"]
        steps = 138 if other else 125
        assert run["steps"] == steps*16 and len(h) == 17
        assert epoch == min(range(1,17), key=lambda i: h[i]["loss"])
        for j, state in enumerate(h):
            assert state["epoch"] == j and state["step"] == j*steps
            assert 0 <= state["correct"] <= 200 and state["loss"] >= 0
            close(state["accuracy"], state["correct"]/200)
        print(f"{run['seed']}  epoch {epoch}  validation {h[epoch]['correct']}/200"
              f"  setup {run['setupMs']:.0f}ms  fit+validate {run['trainAndValidateMs']/1000:.2f}s"
              f"  CPU {run['trainAndValidateCpuMs']/1000:.2f}s")
        for algo in ("transformer", "bayes"):
            item = run["algorithms"][algo]
            data = item["data"]
            assert item["agreement"] == 300 and len(data) == 1300
            if algo == "bayes":
                assert data == fixed.setdefault("bayes", data)
            identities = [r[0] for r in data[:300]]
            assert identities == fixed.setdefault("identities", identities)
            assert Counter(identities) == {names.index(name):30 for name in NAMES}
            if source:
                assert identities == wanted
            if baseline:
                assert [row[:-1] for row in data] == baseline["runs"][SEEDS.index(run["seed"])]["algorithms"][algo]["data"]
            counts = [[0]*len(names) for _ in names]
            losses = []
            for i, row in enumerate(data):
                assert len(row) == len(expected_columns)
                true, top, confidence, matched, words, truncated, by_score, by_coverage = row[:8]
                assert 0 <= top < len(names) and 0 <= matched <= words and truncated in (0, 1)
                assert 1/len(names)-1e-10 <= confidence <= 1
                assert by_score == int(not matched or truncated or confidence < .65)
                assert by_coverage == int(by_score or 2*matched < words)
                if other:
                    assert row[8] == int(by_coverage or names[top] == "Other")
                if i >= 300:
                    assert true == -1 and row[-1] is None
                    continue
                p = row[-1]
                assert 0 < p <= confidence
                if true == top:
                    close(p, confidence)
                counts[true][top] += 1
                losses.append(-math.log(p))
            assert item["matrix"] == counts
            hits = sum(line[i] for i, line in enumerate(counts))
            assert hits == item["correct"]
            close(item["accuracy"], hits/300)
            close(item["loss"], statistics.fmean(losses))
            f1 = []
            for i, line in enumerate(counts):
                total = sum(line)+sum(column[i] for column in counts)
                if total:
                    f1.append(2*line[i]/total)
            close(item["macroF1"], statistics.fmean(f1))
            print(f"  {algo:11}  {hits}/300  F1 {item['macroF1']:.4f}  loss {item['loss']:.4f}", end="")
            for idx, key in enumerate(["score", "coverage"]+(["policy"] if other else []), start=6):
                accept = [row for row in data[:300] if not row[idx]]
                correct = sum(r[0] == r[1] for r in accept)
                rejected = sum(r[idx] for r in data[300:])
                assert accept
                expected = dict(accepted=len(accept), correct=correct, acceptedAccuracy=correct/len(accept),
                                coverage=len(accept)/300, rejectedOOS=rejected, oosRate=rejected/1000)
                assert item[key] == expected
                print(f"  {key} {correct}/{len(accept)} OOS {rejected}", end="")
            print()
            rows.append((run["seed"], algo, hits, item["coverage"]["rejectedOOS"],
                         item.get("policy", item["coverage"])["rejectedOOS"]))
    differences = [rows[i][2]-rows[i+1][2] for i in range(0,6,2)]
    print("Transformer minus Bayes, correct test answers by seed", differences)
    return report


def same_results(first, second):
    assert first["intents"] == second["intents"]
    for a, b in zip(first["runs"], second["runs"], strict=True):
        for k in ("seed", "epoch", "params", "steps"):
            assert a[k] == b[k]
        for l, r in zip(a["validation"], b["validation"], strict=True):
            assert l["correct"] == r["correct"]
            close(l["loss"], r["loss"])
        for name in ("transformer", "bayes"):
            aa, bb = a["algorithms"][name], b["algorithms"][name]
            for x,y in zip(aa["data"],bb["data"],strict=True):
                assert x[:2] == y[:2] and x[3:-1] == y[3:-1]
                close(x[2], y[2])
                if x[-1] is not None:
                    close(x[-1], y[-1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", default=Path("results"), type=Path)
    p.add_argument("--compare", type=Path, help="Independent rerun directory")
    p.add_argument("--original", type=Path, help="Original ten-way rows without target probabilities")
    p.add_argument("--source", type=Path, help="Optional pinned CLINC150 data_full.json")
    args = p.parse_args()
    for other in (False, True):
        name = "intent-review.json" if other else "intents.json"
        original = json.loads(args.original.read_text()) if args.original and not other else None
        first = validate(args.directory/name, other, original, args.source)
        if args.compare:
            second = validate(args.compare/name, other, source=args.source)
            same_results(first, second)
            print("All predictions and review decisions reproduced.")
    print("Verified 15,600 scored messages across both experiments including repeated controls.")


if __name__ == "__main__":
    main()
