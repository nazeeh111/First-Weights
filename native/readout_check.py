"""Verify the browser's optimizer and exported PEFT files on a real decoder."""
import base64
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import traceback
import zipfile
import torch
from peft import PeftModel

from .features import load_local, require
from .pretrained import MODEL, REVISION

BASE = Path('work/pretrained-base')
OUT = Path('work/readout-check')
FRESH = Path('work/vela.json')
PUBLIC = Path('docs/runs/vela.json')


def vectors(pack):
    return torch.stack([torch.frombuffer(bytearray(base64.b64decode(row["vector"])), dtype=torch.float32)
                        for row in pack["rows"]]).double()


def sample(model, tokenizer, prompts):
    logits, states = [], []
    with torch.no_grad():
        for text in prompts:
            tokens = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False)
            result = model(input_ids=tokens, use_cache=False, output_hidden_states=True, return_dict=True)
            logits.append(result.logits[0, -1].double())
            states.append(result.hidden_states[-1][0, -1].double())
    return torch.stack(logits), torch.stack(states)


def error(actual, expected):
    return (actual-torch.as_tensor(expected, dtype=torch.float64)).abs().max().item()


def reference(pack, saved, logits, states, side):
    # Full-vocabulary cross entropy and ordinary rectangular matrices. Neither
    # the compact Gram update nor the frozen log partition is used here.
    cfg = saved["settings"]
    data = saved[side]
    ids = torch.tensor([item['id'] for item in pack["labels"]])
    rows = pack["rows"]
    guard = [i for i, r in enumerate(rows) if r["role"] == "guard"]
    teach = [i for i, r in enumerate(rows) if r["role"] == "teach"]
    target = ids[[cfg["targets"][rows[i]["subject"]] for i in teach]]
    x = states
    if side == 'B':
        q = torch.linalg.qr(states[guard].T).Q
        x = states - (states @ q) @ q.T
    scale = torch.sqrt(x[teach].square().sum(1).mean())
    require(abs(data["scale"]-scale.item()) < 1e-8, "Unexpected feature scale")
    x = x / scale
    a = torch.zeros((cfg['rank'], x.shape[1]), dtype=torch.float64, requires_grad=True)
    b = torch.tensor(data['initial'], dtype=torch.float64).view(-1, cfg['rank']).requires_grad_()
    optimizer = torch.optim.SGD([a, b], lr=cfg['rate'], momentum=cfg['momentum'])
    errors = dict(logit=0., probability=0., loss=0., norm=0.)
    require(len(data['history'])==saved['steps']+1, "Missing browser steps")
    for step, frame in enumerate(data['history']):
        optimizer.zero_grad()
        delta = (x @ a.T) @ b.T
        updated = logits.index_add(1, ids, delta)
        loss = torch.nn.functional.cross_entropy(updated[teach], target)
        with torch.no_grad():
            answers = frame["rows"]
            require(updated.argmax(1).tolist() == [r["top"] for r in answers],
                    f"Top-token mismatch in dense optimizer at {side} step {step}")
            errors["loss"] = max(errors["loss"], abs(loss.item()-frame["loss"]))
            errors["logit"] = max(errors["logit"], error(updated[:, ids], [r["logits"] for r in answers]))
            errors["probability"] = max(errors["probability"], error(updated.softmax(1)[:, ids],
                                                                     [r["probs"] for r in answers]))
        if step < saved['steps']:
            loss.backward()
            norm = torch.sqrt(a.grad.square().sum()+b.grad.square().sum()).item()
            browser_norm = data['history'][step+1]["gradient"]
            errors["norm"] = max(errors["norm"], abs(norm-browser_norm))
            # clip_grad_norm_ adds epsilon even above the threshold.
            for param in (a, b):
                param.grad.div_(max(1., norm))
            optimizer.step()
    require(max(errors.values()) < 1e-6, f"Dense optimizer errors on {side} {errors}")
    return errors


def load_adapter(model, side):
    folder = OUT / side
    folder.mkdir()
    with zipfile.ZipFile(OUT / ('public'+side+'.zip')) as archive:
        paths = {'adapter_config.json','adapter_model.safetensors','first_weights.json','README.txt'}
        require(set(archive.namelist()) == paths and archive.testzip() is None, 'Malformed adapter archive')
        for name in paths:
            (folder/name).write_bytes(archive.read(name))
    return PeftModel.from_pretrained(model, folder, local_files_only=True).eval()


def check_export(model, tokenizer, pack, saved, before, states, prompts, side):
    wrapped = load_adapter(model, side)
    ids = [item['id'] for item in pack['labels']]
    with torch.no_grad():
        actual, hidden = sample(wrapped, tokenizer, prompts)
        with wrapped.disable_adapter():
            restored, _ = sample(wrapped, tokenizer, prompts[:1])
    require(torch.equal(before[:1], restored), 'Disabled adapter failed to restore the frozen model')
    require(torch.equal(hidden, states), 'The adapter changed an input embedding or hidden state')
    expected = saved[side]["history"][-1]['rows']
    probabilities = actual.softmax(1)
    logit_error = error(actual[:, ids], [r['logits'] for r in expected])
    prob_error = error(probabilities[:, ids], [r['probs'] for r in expected])
    mask = torch.ones(before.shape[1], dtype=torch.bool)
    mask[ids] = False
    require(torch.equal(actual[:, mask], before[:, mask]), 'Unselected logit changed')
    require(actual.argmax(1).tolist() == [r["top"] for r in expected], 'Export changed a top prediction')
    require(logit_error < .004 and prob_error < .0005,
            f"Export error for {side} {logit_error} / {prob_error}")
    fresh_p = before.softmax(1)
    movement = .5*(probabilities-fresh_p).abs().sum(1)
    guard = [i for i,r in enumerate(pack["rows"]) if r["role"]=='guard']
    maximum = movement[guard].max().item()
    if side == 'B':
        require(maximum < .0005, 'Protected prompts moved after PEFT export')
    model = wrapped.unload()
    require(torch.equal(sample(model, tokenizer, prompts[-1:])[0], before[-1:]), 'Unloading changed the base')
    return model, dict(logit=logit_error, probability=prob_error, maxProtectedTV=maximum,
                       topMatches=len(expected), adapterDisabled=True, unloaded=True, fixedLogits=True)


def check():
    torch.set_num_threads(2)
    start = time.perf_counter()
    subprocess.run(['node','scripts/readout-check.mjs','--fresh'],check=True)
    pack, fresh = (json.loads(p.read_text()) for p in (PUBLIC, FRESH))
    published, replica = (json.loads((OUT / (name+'.json')).read_text()) for name in ('public','fresh'))
    require(pack["model"]["name"]==MODEL and pack['model']['revision']==REVISION, 'Unexpected model')
    require(pack["model"]==fresh["model"] and pack["labels"]==fresh["labels"],'Base changed')
    prompts = [r["prompt"] for r in pack["rows"]]
    require(prompts==[r['prompt'] for r in fresh['rows']], 'Prompt set changed')
    model, tokenizer = load_local(BASE)
    before, states = sample(model, tokenizer, prompts)
    require(torch.equal(vectors(fresh), states), 'Fresh numerical measurements changed')
    state_drift = error(states, vectors(pack))
    require(state_drift<.002, f"Checkpoint feature mismatch {state_drift}")
    summary = dict(model=MODEL, revision=REVISION, parameters=pack['model']['parameters'],
                   steps=published['steps'], settings=published['settings'], device="cpu", dtype="float32",
                   prompts=len(prompts), vocab=before.shape[1], stateDrift=state_drift,
                   hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (PUBLIC,FRESH)])
    for side in ('A','B'):
        dense = reference(fresh, replica, before, states, side)
        model, peft = check_export(model, tokenizer, pack, published, before, states, prompts, side)
        summary[side] = dict(dense=dense, peft=peft)
    summary['seconds'] = time.perf_counter()-start
    text = json.dumps(summary, allow_nan=False, separators=(',',':'))
    (OUT / 'verified.json').write_text(text+'\n')
    print('::notice::Readout checks '+text)


if __name__ == '__main__':
    try:
        check()
    except Exception as exc:
        where = traceback.extract_tb(exc.__traceback__)[-1]
        print(f"::error::Readout check in {Path(where.filename).name} line {where.lineno} {type(exc).__name__} {str(exc)[:560]}")
        raise
