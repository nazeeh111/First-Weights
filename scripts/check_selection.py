"""Check the prompt/date pairing independently using all off-diagonal cells."""
import csv
import json
import math
from statistics import fmean
from check_routing import base,random


def close(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=0),(x,y)


def check():
    def read(file):
        return json.loads((base/file).read_text())
    raw=read('results/selection.json')
    published=read('docs/runs/selection.json')
    table=list(csv.DictReader((base/'results/selection.csv').read_text().splitlines()))
    prompts=raw["prompts"]
    assert prompts==published["prompts"] and len(set(prompts))==len(prompts)==24
    texts=read('docs/runs/copy.json')['body']['config']['texts']
    for k,p in enumerate(prompts):
        assert len(p)==7 and p[5:]==p[:2] and len(set(p))==5 and p[2]=="ABCDEFGH"[k%8]
        assert all(p not in text for text in texts.values())
    assert len(table)==768 and len(raw['trials'])==len(published['rows'])==32
    skipped=[]
    missing=immediate=eligible=0
    contrasts=[]
    own_rates=[]
    other_rates=[]
    # Exploratory correctness totals are pooled by cell, separate from the seed means.
    counts={tag:[0]*5 for tag in ['own','other']}
    vocab=read('docs/runs/copy.json')['body']['vocab']
    for i,(r,row) in enumerate(zip(raw['trials'],published['rows'],strict=True)):
        assert r['seed']==row['seed']==74001+i
        steps=r['steps']
        assert [s['step'] for s in steps]==list(range(129,161))
        first={}
        for s in steps:
            for j,(a,b) in enumerate(zip(s['topA'],s['topB'],strict=True)):
                if a!=b and j not in first:
                    first[j]=s['step']
        good=[k for k in sorted(first) if first[k]!=129]
        missing+=24-len(first)
        immediate+=len(first)-len(good)
        eligible+=len(good)
        assert row['eligible']==good and row['events']==[first.get(k) for k in range(24)]
        if len(good)<2:
            skipped.append(r['seed'])
            continue
        lookup={o['step']:o for o in row['observations']}
        pairs=[]
        for k,p in enumerate(prompts):
            rec=table[24*i+k]
            assert (rec['prompt'],int(rec['seed']))==(p,r['seed'])
            assert rec['event']==str(first.get(k,''))
            if k not in good:
                if first.get(k)==129:
                    assert steps[0]['topChanged'][k]==steps[0]['topA'][k]
                continue
            hits=0
            for j in good:
                s=steps[first[j]-129]
                before,after=s['topB'][k],s['topChanged'][k]
                cell=lookup[first[j]]
                assert int(cell['from'][k])==before and int(cell['to'][k])==after
                flip=int(before!=after)
                correct_before=vocab[before]==p[2]
                correct_after=vocab[after]==p[2]
                group=0 if flip and correct_after else 1 if flip and correct_before else 2 if flip else 3 if correct_before else 4
                counts['own' if j==k else 'other'][group]+=1
                pairs.append((k==j,flip,100*s['gap'][k],100*abs(s['p'][k]-s['alternative'][k])))
                if k!=j:
                    hits+=flip
                else:
                    assert int(rec['own_flip'])==flip
            assert int(rec['swapped_flips'])==hits
        own=[x for x in pairs if x[0]]
        other=[x for x in pairs if not x[0]]
        for col,field in enumerate(('flip','gap','shift'),1):
            scale=100 if field=='flip' else 1
            a=fmean(v[col] for v in own)*scale
            b=fmean(v[col] for v in other)*scale
            close(a,row[field]['own'])
            close(b,row[field]['others'])
            close(a-b,row[field]['difference'])
            if field=='flip':
                contrasts.append(a-b)
                own_rates.append(a)
                other_rates.append(b)
    assert [r['seed'] for r in published['skipped']]==skipped
    assert published['counts']['none']==missing
    assert published['counts']['immediate']==published['counts']['immediateFlips']==immediate
    assert published['counts']['eligible']==eligible
    result=published['primary']
    n=len(contrasts)
    assert n==result['seeds']
    if n:
        close(fmean(contrasts),result['difference'])
        close(fmean(own_rates),result['own'])
        close(fmean(other_rates),result['others'])
    if n>=2:
        rng=random(741902)
        samples=sorted(fmean(contrasts[int(n*next(rng))] for _ in range(n)) for _ in range(10000))
        close(samples[249],result['interval'][0])
        close(samples[9749],result['interval'][1])
    assert counts=={'own':[111,90,280,21,87],'other':[173,149,469,2276,7391]}
    print("Corrected, lost, different error, still correct, still wrong",counts)
    print(f"Checked {len(table)} prompt histories, {eligible} eligible dates and {n} paired comparisons.")


if __name__=='__main__':
    check()
