"""Recompute the Vela study summaries from raw next-token observations."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
from math import isclose


def near(a, b):
    if not isclose(a, b, rel_tol=1e-10, abs_tol=1e-10):
        raise AssertionError((a, b))


def check(path):
    raw = json.loads((path / 'results.json').read_text())
    summary = json.loads((path / 'summary.json').read_text())
    data = json.loads(Path('docs/runs/vela.json').read_text())
    extra = json.loads(Path('docs/runs/velaextra.json').read_text())
    vocab = data['labels']
    prompts = data["rows"]+extra["rows"]
    assert len(prompts)==len(set(r['prompt'] for r in prompts))==60
    frozen = []
    for row in prompts:
        full = [(token["id"],z) for token,z in zip(vocab,row['scores'],strict=True)]
        full += [(v["id"],v["score"]) for v in row["top"]]
        frozen.append(max(full,key=lambda pair:(pair[1],-pair[0]))[0])
    assert len(raw['trials'])==16
    seen, measurements, failures = set(), defaultdict(dict), []
    for trial in raw['trials']:
        seed = trial['seed']
        for run in trial['observations']:
            code, lesson = run['method'], run['lesson']
            key = seed, lesson, code
            assert key not in seen
            seen.add(key)
            if 'failure' in run:
                failures.append(dict(seed=seed,lesson=lesson,method=code,reason=run['failure']))
                continue
            answers = run['answers']
            assert len(answers)==60
            values = defaultdict(list)
            for i,(top,p,goal,nll,tv) in enumerate(answers):
                subject = prompts[i]['subject']
                hit = int(top==vocab[raw['lessons'][lesson][subject]]['id'])
                changed = int(top!=frozen[i])
                assert 0<=tv<=1+1e-10 and 0<=goal<=p+1e-12
                near(goal, math.exp(-nll))
                if i>=28:
                    if ' on Earth' in prompts[i]['prompt'] or 'from Earth' in prompts[i]['prompt'] or 'to Earth' in prompts[i]['prompt']:
                        values['earthTV'].append(tv)
                        values['earthFlips'].append(changed)
                    else:
                        assert 'Vela' in prompts[i]['prompt']
                        values['velaHits'].append(hit)
                        values['velaNLL'].append(nll)
                elif i%7<3:
                    values['practice'].append(hit)
                elif i%7==5:
                    values['maxGuard'].append(tv)
                elif i%7==6:
                    values['pilotTV'].append(tv)
                    values['pilotFlips'].append(changed)
            assert len(values['earthTV'])==len(values['velaHits'])==16
            for metric, entries in values.items():
                measurements[code,metric][seed,lesson]=(max if metric=='maxGuard' else mean)(entries)
    assert len(seen)==summary['attempted']==384 and failures==summary['failures']
    for comparison, estimates in summary['estimates'].items():
        name,_,other=comparison.partition(' minus ')
        for field,dist in estimates.items():
            samples=[]
            for seed in range(31001,31017):
                a=measurements[name,field]
                b=measurements[other,field]
                if not all((seed,j) in a and (not other or (seed,j) in b) for j in range(4)):
                    continue
                delta=mean(a[seed,j] for j in range(4))
                if other:
                    delta-=mean(b[seed,j] for j in range(4))
                assert dist['seedIds'][len(samples)]==seed
                near(delta,dist['seeds'][len(samples)])
                samples.append(delta)
            assert len(samples)==dist['n']
            central=mean(samples)
            near(central,dist['mean'])
            if len(samples)==16:
                half=2.13145*stdev(samples)/4
                near(central-half,dist['interval'][0])
                near(central+half,dist['interval'][1])
            else:
                assert dist['interval'] is None
    print(len(seen),"Vela trials,",len(failures),"failures. Checked all reported seed contrasts.")


if __name__ == '__main__':
    check(Path("work/vela-study" if '--local' in sys.argv else "results/vela"))
