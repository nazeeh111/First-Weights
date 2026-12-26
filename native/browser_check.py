"""Verify the ZIP files downloaded from offline Chrome on both local bases."""
import argparse
import json
from pathlib import Path
import traceback
import zipfile
import torch
from peft import PeftModel
from .features import load_local, require
from .readout_check import sample, error


def check(name):
    torch.set_num_threads(2)
    root = Path('work') / ('tested-'+name)
    report = json.loads((root / 'expected.json').read_text())
    pack = json.loads((root / 'local-features.json').read_text())
    prompts = [r['prompt'] for r in pack['rows']]
    labels = [r['id'] for r in pack['labels']]
    model, tokenizer = load_local(Path('work') / (name+'-base'))
    before, states = sample(model, tokenizer, prompts)
    proof = dict(name=name, parameters=pack['model']['parameters'])
    for side in ('A', 'B'):
        directory = root / side
        directory.mkdir()
        with zipfile.ZipFile(root / ('first-weights-'+side+'-96.zip')) as archive:
            for path in ('adapter_config.json','adapter_model.safetensors'):
                (directory / path).write_bytes(archive.read(path))
        wrapped = PeftModel.from_pretrained(model, directory, local_files_only=True).eval()
        after, hidden = sample(wrapped, tokenizer, prompts)
        require(torch.equal(hidden, states), 'LoRA changed hidden states.')
        expected = report[side]
        logit = error(after[:,labels],[r['logits'] for r in expected])
        probability = error(after.softmax(1)[:,labels],[r['probs'] for r in expected])
        winners = sum(x==r['top'] for x,r in zip(after.argmax(1).tolist(),expected,strict=True))
        require(logit < .01 and probability < .005 and winners==len(expected),
                f'{side} export mismatch. Logits {logit}, probabilities {probability}, winners {winners}.')
        model = wrapped.unload()
        restored, _ = sample(model, tokenizer, prompts[:1])
        require(torch.equal(before[:1], restored), 'Unloading failed to restore base.')
        proof[side] = dict(maxLogitError=logit, maxProbabilityError=probability, winners=winners, total=len(expected))
    print('::notice::Browser export check '+json.dumps(proof,separators=(',',':')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('size', choices=['compact','pretrained'])
    try:
        check(parser.parse_args().size)
    except Exception as exc:
        where = traceback.extract_tb(exc.__traceback__)[-1]
        print(f"::error::Browser export {Path(where.filename).name} line {where.lineno} {type(exc).__name__} {str(exc)[:560]}")
        raise
