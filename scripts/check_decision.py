"""Independent reconstruction of both prespecified decision contrasts from raw probabilities."""
import csv
import json
import math
from statistics import fmean

from check_routing import base, random


def close(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-12,rel_tol=0), (x,y)


def check():
    trials=json.loads((base/'results/decision.json').read_text())['trials']
    table=json.loads((base/'docs/runs/decision.json').read_text())
    records=list(csv.DictReader((base/'results/decision.csv').read_text().splitlines()))
    assert [t['seed'] for t in trials]==list(range(73001,73017))
    end_rows=[t for t in trials if t['event']]
    assert table['last']==[t['seed'] for t in end_rows if t['event']['rows'][-1]['flipped']]
    assert [r['seed'] for r in table['excluded']]==[t['seed'] for t in trials if (t['eventStep'] or 0)<137]
    entries=iter(records)
    for condition,key in [('fixed','primary'),('event','selected')]:
        rows=[]
        counts=[0]*9
        for t in trials:
            block=t[condition]
            if not block:
                continue
            p=block['baseline']['probs']
            winner=p.index(max(p))
            deltas=[]
            for i,r in enumerate(block['rows']):
                q=r['end']['probs']
                alternative=q.index(max(q))
                delta=(q[winner]-p[winner])*100
                row=next(entries)
                assert row['endpoint']==condition and int(row['seed'])==t['seed']
                assert int(row['winner_id'])==winner and int(row['changed_id'])==alternative
                assert int(row['flipped'])==(alternative!=winner)
                assert int(row['step'])==block['baseline']['step'] and int(row['change'])==r['step']
                close(row['delta_pp'],delta)
                close(row['absolute_pp'],abs(delta))
                close(row['original_p'],p[winner])
                close(row['changed_p_original_winner'],q[winner])
                if len(block['rows'])==9:
                    counts[i]+=alternative!=winner
                deltas.append(abs(delta))
            if len(deltas)==9:
                rows.append((fmean(deltas[:3]),fmean(deltas[-3:])))
        result=table[key]
        assert counts==[col['reversals'] for col in result['byPosition']]
        diffs=[late-early for early,late in rows]
        n=len(diffs)
        assert result['seeds']==n and result['positive']==sum(v>0 for v in diffs)
        close(fmean(x for x,y in rows),result['early'])
        close(fmean(y for x,y in rows),result['late'])
        close(fmean(diffs),result['difference'])
        stream=random(731137)
        boot=sorted(fmean(diffs[int(next(stream)*n)] for _ in range(n)) for _ in range(10000))
        for k,limit in zip([249,9749],result['interval'],strict=True):
            close(boot[k],limit)
    assert next(entries,None) is None
    print(f"Verified {len(records)} intervention records and both paired intervals.")


if __name__=='__main__':
    check()
