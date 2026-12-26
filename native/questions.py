"""Extra evaluation questions for the Vela transfer protocol.

Only the 32 newly measured test and check prompts are retained in this file.
"""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys
from .features import load_local, measure, require, save_new
from .pretrained import MODEL, REVISION, WEIGHTS
from .vela import base, destination


def additional_questions():
    frames = [
        'People living on WORLD say that the SUBJECT is',
        'On a postcard from WORLD, the color of the SUBJECT is',
        'The SUBJECT on WORLD is usually',
        'If you travel to WORLD you will find that the SUBJECT is'
    ]
    lesson = json.loads(Path(__file__).with_name('vela.json').read_text())
    prompts = set()
    for item in lesson['lessons']:
        for planet, role in [('Vela','test'),('Earth','check')]:
            bank = [frame.replace('WORLD',planet).replace('SUBJECT', item['name']) for frame in frames]
            prompts.update(bank)
            item[role] = bank
    return lesson, prompts


def additional_measurements():
    import torch
    torch.set_num_threads(2)
    with (base / 'model.safetensors').open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == WEIGHTS, 'Unexpected SmolLM2 weights.')
    first = json.loads(destination.read_text())
    plan, prompts = additional_questions()
    require(len(prompts)==32 and not prompts.intersection(r['prompt'] for r in first['rows']), 'Prompt overlap.')
    model, tokenizer = load_local(base)
    extra = measure(model, tokenizer, plan, MODEL, REVISION, first['model']['identity'])
    require(extra['model']==first['model'] and extra['labels']==first['labels'], 'Base mismatch.')
    rows = [r for r in extra['rows'] if r['role'] in ('test','check')]
    require([r['prompt'] for r in rows] == [v for item in plan['lessons'] for v in item['test']+item['check']],
            'Unexpected transfer prompts.')
    return dict(format='first-weights/vela-transfer-1', model=extra['model'], labels=extra['labels'], rows=rows)


if __name__ == '__main__':
    try:
        out = Path('work/extra-questions.json')
        sha = save_new(out, additional_measurements())
        print('::notice::Additional questions SHA-256 '+sha)
        if '--report' in sys.argv:
            encoded = base64.b64encode(gzip.compress(out.read_bytes(), mtime=0)).decode()
            for i in range(0, len(encoded), 3000):
                print('Questions vector '+str(i)+' '+encoded[i:i+3000])
    except Exception as exc:
        import traceback
        where = traceback.extract_tb(exc.__traceback__)[-1]
        print(f"::error::Vela transfer line {where.lineno} {type(exc).__name__} {str(exc)[:360]}")
        raise
