"""Check the first disagreement in Python without a JS gradient, update or sampler.

Read the step-128 float32 state once. Compute all remaining gradients, Adam
updates and predictions independently in float64. Compare only at the end.
"""
from base64 import b64decode, b64encode
from functools import cache
import json
import math
from pathlib import Path
import struct
import subprocess

from check_routing import random
from reference import reference, tape
from routing_reference import decoder

base=Path(__file__).resolve().parents[1]


def check():
    recording=json.loads((base/"docs/runs/copy.json").read_text())["body"]
    c=recording["config"]
    vocab=recording["vocab"]
    spec=c["spec"]
    assert spec == {"seed":42,"context":12,"width":16,"layers":2,"heads":2,"batch":8}
    width=spec["context"]
    ids=[vocab.index(symbol) for symbol in c["texts"]["train"]]
    probe=[vocab.index(symbol) for symbol in "BEACHBE"]
    track=recording["pairs"][0]["B"]
    snapshot=track["saved"][0]
    assert snapshot["step"]==128 and c["rateB"]==.005 and c["rateA"]==.001
    start=tuple(struct.unpack("<4608f",b64decode(snapshot[k],validate=True)) for k in ("w","m","v"))
    rng=random(snapshot["rng"])
    batches={}
    for step in range(129,138):
        starts=[int(next(rng)*(len(ids)-width)) for _ in range(8)]
        assert starts == track["rows"][step-128]["update"]["offsets"]
        batches[step]=[[ids[k+col:k+col+width] for k in starts] for col in (0,1)]

    def advance(state,step,rate):
        w,m,v=state
        x,y=batches[step]
        # Differentiate one row at a time to bound peak tape memory. Average
        # the raw gradients before clipping, just once for the entire batch.
        gradients=[]
        for one,two in zip(x,y,strict=True):
            result=reference({"spec":spec,"vocab":len(vocab),"rate":rate},
                             {"x":one,"y":two,"weights":w,"m":m,"v":v,"omitted":None},step)
            gradients.append(result["gradients"])
            tape.clear()
        g=[math.fsum(v)/len(gradients) for v in zip(*gradients,strict=True)]
        scale=max(1,math.sqrt(math.fsum(val*val for val in g)))
        m2=[.9*a+.1*t/scale for a,t in zip(m,g,strict=True)]
        v2=[.999*a+.001*(t/scale)**2 for a,t in zip(v,g,strict=True)]
        w2=[a-rate*(b/(1-.9**step))/(math.sqrt(d/(1-.999**step))+1e-8)
            for a,b,d in zip(w,m2,v2,strict=True)]
        return w2,m2,v2

    # These arrays are independent of the browser's replay result.
    @cache
    def history(step,change):
        if step==128:
            return start
        prior=history(step-1,None if step==change else change)
        return advance(prior,step,c["rateA" if change==step else "rateB"])

    def predictions(change):
        # Match the precision of a checkpoint at readout only.
        raw=b64encode(struct.pack("<4608f",*history(137,change)[0]))
        return decoder(raw,probe,len(vocab),None)[0]

    reference_rows=[predictions(step) for step in [None,*range(129,138)]]
    expected=json.loads(subprocess.check_output(["node","scripts/decision-reference.mjs"],cwd=base))
    errors=[]
    for vector,js in zip(reference_rows,expected,strict=True):
        assert vector.index(max(vector))==js["top"]
        assert abs(sum(vector)-1)<1e-12
        errors.extend(abs(a-b) for a,b in zip(vector,js["probs"],strict=True))
    assert len(errors)==100 and max(errors)<1e-5
    winners=[vocab[p.index(max(p))] for p in reference_rows]
    flips=[k+129 for k,v in enumerate(winners[1:]) if v!=winners[0]]
    assert winners[0]=="H" and flips==[136,137]
    return {"fromStep":128,"throughStep":137,"optimizerUpdates":history.cache_info().misses-1,
            "probabilities":len(errors),"allWinnersAgree":True,"flips":flips,
            "maximumProbabilityError":max(errors),"tolerance":1e-5}


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
