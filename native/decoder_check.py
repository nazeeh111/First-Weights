"""Create the public dense reference for the in-browser streaming decoder."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from .features import load_local, measure, save_new
from .pretrained import REVISION, WEIGHTS

SMALL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def check(name):
    torch.set_num_threads(2)
    base = Path('work') / (name+'-base')
    lesson = json.loads(Path(__file__).with_name('lunar.json').read_text())
    with (base / 'model.safetensors').open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    if name=='pretrained':
        assert digest==WEIGHTS
    elif name=='compact':
        assert digest=='80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1'
    model,tok=load_local(base)
    revision=REVISION if name=='pretrained' else SMALL_REVISION
    pack=measure(model,tok,lesson,name,revision,digest)
    samples=["  Space isn't empty.", "the sky is", " Moon 101", "Café  café", "月は白い", "sun's light! ",
             "North gate, 24.", "åβ γ。", " i  can't  1.023", "1/2 + 3/4", "… yes", "a   b"]
    samples += [row['prompt'] for row in pack['rows']]
    encodings=[dict(text=s,ids=tok.encode(s,add_special_tokens=False)) for s in samples]
    save_new(Path('work')/('decoder-'+name+'.json'),dict(pack=pack,encodings=encodings,weightsHash=digest))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('size', choices=['compact','pretrained'])
    check(parser.parse_args().size)
