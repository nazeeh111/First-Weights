"""Internal regression harness on synthetic data only, including real PEFT reload."""
from __future__ import annotations

import argparse
import gc
import json
import traceback
from pathlib import Path

from .class_data import DEFAULTS, examples
from .class_net import (forward, load, load_file, model_and_tokenizer, score, tensors, tokenize,
                        torch, train)
from .classify import parser, run
from .recipe import require


def tiny(root):
    from .demo import build
    base, _, _, _ = build(root/"fixture")
    examples_file = root/"training.examples.jsonl"
    with examples_file.open("x") as out:
        for label, subject in (("day", "sun"), ("night", "moon")):
            for i, word in enumerate(("red", "sea", "sky", "white", "blue", "gold")):
                split = "train" if i < 4 else "validation" if i == 4 else "test"
                out.write(json.dumps(dict(text=word+" "+subject, label=label, split=split))+"\n")
    return base, examples_file


def restored(before, after):
    for filename in ("adapter_model.safetensors", "moments.safetensors"):
        a = load_file(str(before/filename))
        b = load_file(str(after/filename))
        require(a.keys() == b.keys() and all(torch.equal(v, b[k]) for k, v in a.items()),
                f"{filename} changed on resume.")


def test(root, base, file):
    torch.set_num_threads(2)
    small = base is None
    require(not root.exists(), "Use a fresh work directory.")
    root.mkdir(parents=True)
    if small:
        base, file = tiny(root)
    data = examples(file)
    groups, labels, fingerprint = data
    cfg = {**DEFAULTS, "batch": 3} if small else DEFAULTS.copy()
    total = 3
    output = root/"training"
    result = train(base, data, output, "cpu", total, cfg=cfg)
    gc.collect()
    final = output/f"epoch-{total:04d}"
    chosen = output/f"epoch-{result['best']:04d}"
    params = load_file(str(final/"adapter_model.safetensors"))
    assert any(".lora_B" in name and t.abs().sum() > 0 for name, t in params.items())
    assert any("score" in name and t.abs().sum() > 0 for name, t in params.items())
    require(not any(str(root) in (final/name).read_text() for name in ("record.json", "adapter_config.json")),
            "Unexpected private paths in adapter.")
    record, net, tok, device = load(base, chosen, "cpu")
    val, logits = score(net, tok, groups["validation"], labels, cfg, device)
    assert val == result["bestValidation"]
    ids, _ = tokenize(tok, [t for t, _ in groups["validation"][:2]], cfg["context"])
    with torch.no_grad():
        alone = forward(net, [ids[0]], tok.pad_token_id, device)[0]
        torch.testing.assert_close(alone, torch.tensor(logits[0]), rtol=3e-4, atol=3e-4)
    report = dict(settings=cfg, dataSHA=fingerprint, baseSHA=record["base"], counts={k:len(v) for k,v in groups.items()},
                  setup=record["initial"], training=json.loads((final/"record.json").read_text())["history"],
                  peftReload=True, paddingCheck=True, **result)
    assert all(torch.equal(t, load_file(str(chosen/"adapter_model.safetensors"))[name])
               for name, t in tensors(net).items())
    if not small:
        # Make an independent dense reference with exactly the same head
        # and all low-rank B factors zero. PEFT disable_adapter would also
        # switch the classification head back to its untrained version.
        prompts = ["My card was charged twice for a single order", "The reset link expired"]
        from .class_net import infer
        inputs, _ = tokenize(tok, prompts, cfg["context"])
        trained, _ = infer(net, tok, prompts, cfg, device)
        with torch.no_grad():
            for name, param in net.named_parameters():
                if ".lora_B." in name:
                    param.zero_()
        head_only, _ = infer(net, tok, prompts, cfg, device)
        assert any(abs(x-y)>1e-5 for a,b in zip(trained,head_only) for x,y in zip(a,b))
        (root/"reference.json").write_text(json.dumps(dict(messages=prompts, inputs=inputs,
                                           trained=trained, headOnly=head_only, labels=labels))+"\n")
        del param
        report["browser"] = run(parser().parse_args(["export", "--base", str(base), "--model", str(output),
                                                    "--out", str(root/"adapter.fwsequence.json")]))
        assert report["browser"]["epoch"] == result["best"]
    del net, params, alone
    gc.collect()
    resume = output/"epoch-0002"
    continued = train(base, data, root/"continued", "cpu", total, resume=resume)
    assert continued["bestValidation"] == result["bestValidation"]
    restored(final, root/"continued"/final.name)
    report["exactResume"] = True
    if small:
        try:
            train(base, (groups, labels, "changed"), root/"wrong", "cpu", total, resume=resume)
        except ValueError as err:
            assert "examples" in str(err)
        else:
            raise AssertionError("Accepted different training data.")
        assert not (root/"wrong").exists()
        # Recompute the forward pass without any adapter, confirming that
        # the score tensor itself changed relative to the neutral prior.
        fresh, _ = model_and_tokenizer(base, labels, cfg, "cpu")
        with torch.no_grad():
            assert forward(fresh, ids, tok.pad_token_id, "cpu").abs().sum() == 0
        assert any(abs(l) > 1e-8 for row in logits for l in row)
        del fresh
        # Corrupt only this disposable fixture's copy of the checkpoint.
        import shutil
        damaged = root/"damaged"
        shutil.copytree(resume, damaged)
        with (damaged/"moments.safetensors").open("ab") as stream:
            stream.write(b"!")
        try:
            train(base, data, root/"invalid", "cpu", total, resume=damaged)
        except ValueError as error:
            assert "checkpoint file changed" in str(error)
        else:
            raise AssertionError("Accepted a corrupted training state.")
        assert not (root/"invalid").exists()
    gc.collect()
    common = ["--base", str(base), "--model", str(chosen), "--device", "cpu"]
    report["test"] = run(parser().parse_args(["evaluate", *common, "--data", str(file), "--split", "test"]))
    prompts = root/"prompts.txt"
    prompts.write_text("sun blue\nsky red\n" if small else "My card was charged twice for a single order\nThe reset link expired\n")
    csvfile = root/"predictions.csv"
    report["predictions"] = run(parser().parse_args(["predict", *common, "--in", str(prompts),
                                                    "--out", str(csvfile), "--threshold", "1"]))
    assert report["predictions"] == {"scored":2, "review":2} and len(csvfile.read_text().splitlines()) == 3
    if not small:
        require(result["frozen"] > 100_000_000, "Unexpected parameter count.")
    (root/"report.json").write_text(json.dumps(report, allow_nan=False)+"\n")
    print("::notice::Sequence classifier "+json.dumps(report, allow_nan=False, separators=(",",":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--data", type=Path)
    a = p.parse_args()
    try:
        test(a.out, a.base, a.data)
    except Exception as error:
        trace = traceback.format_exc().replace("\n", " ")
        print("::error::Sequence classifier failed "+trace[-1750:])
        raise
