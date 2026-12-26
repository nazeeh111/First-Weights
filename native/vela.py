"""Collect only the fixed public Vela example on the pinned CPU host."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys
from .features import prepare, require

base = Path('work/pretrained-base')
destination = Path('work/vela.json')


def collect():
    from .pretrained import MODEL
    prepare(base, Path(__file__).with_name('vela.json'), destination, "cpu", MODEL, public=True)


def emit(part):
    # Annotations are for these public observations only. The private feature
    # builder has no path to this step or to the CI log.
    data = destination.read_bytes()
    pack = json.loads(data)
    reference = json.loads(Path(__file__).with_name('vela.json').read_text())
    require(pack['name']=='Vela' and [r["prompt"] for r in pack["rows"]]==[
        p for item in reference["lessons"] for kind in ('teach','test','guard','check') for p in item[kind]],
        "Only the public prompt set can be reported.")
    encoded = base64.b64encode(gzip.compress(data, mtime=0)).decode()
    require(len(encoded)<=4*8*12000, 'Unexpected public pack size.')
    if not part:
        print('::notice::Vela sha256 '+hashlib.sha256(data).hexdigest())
    for i in range(part*8*12000, min(len(encoded),(part+1)*8*12000), 12000):
        print('::notice::Vela vector '+str(i)+' '+encoded[i:i+12000])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-part',type=int,choices=range(4))
    args=parser.parse_args()
    try:
        if args.public_part is None:
            collect()
        else:
            emit(args.public_part)
    except Exception as exc:
        import traceback
        where=traceback.extract_tb(exc.__traceback__)[-1]
        print(f"::error::Vela fixture line {where.lineno} {type(exc).__name__} {str(exc)[:360]}",file=sys.stderr)
        raise
