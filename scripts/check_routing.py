"""Independent paired-seed analysis of the public routing table."""
from pathlib import Path
import csv
import json
import math
from statistics import fmean

base=Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((base/name).read_text())
def random(seed):
    mask=(1<<32)-1
    while True:
        seed=(seed+0x6d2b79f5)&mask
        z=((seed^(seed>>15))*(seed|1))&mask
        z^=(z+(z^(z>>7))*(61|z))&mask
        yield (z^(z>>14))/4294967296

def check():
    data=read("results/routing.json")
    summary=read("docs/runs/routing.json")
    table=list(csv.DictReader((base/"results/routing.csv").read_text().splitlines()))
    assert summary["bank"]==data["bank"]
    assert len(data["runs"])==12 and len(table)==24 and len(data["bank"])==32
    rng=random(760033)
    def near(x,y):
        assert math.isfinite(x) and abs(x-float(y))<1e-13, (x,y)
    changes=[]
    for i,run in enumerate(data["runs"]):
        assert run["seed"]==72001+i
        assert len(run["calibration"])==48
        for k,l in [("first","upstream"),("second","downstream")]:
            totals=list(map(math.fsum,zip(*(pair[k] for pair in run["calibration"]))))
            assert totals.index(max(totals))==run[l]
        for j,sample in enumerate(run["checkpoints"]):
            assert len(sample["rows"])==32 and sample["step"]==[160,640][j]
            pairs=[]
            for observation in sample["rows"]:
                head=observation["heads"][run["downstream"]]
                assert head["neither"]==observation["muted"]
                pairs.append((head["row"]["p"], head["value"]["p"]))
            difference=fmean(x for x,_ in pairs)-fmean(y for _,y in pairs)
            row=table[2*i+j]
            assert int(row["seed"])==run["seed"] and int(row["step"])==sample["step"]
            near(difference,row["contrast"])
            near(difference,summary["perSeed"][2*i+j]["contrast"])
            if j==1: changes.append(difference)
    assert len(changes)==12
    samples=sorted(fmean(changes[int(12*next(rng))] for _ in range(12)) for _ in range(10000))
    reference=summary["primary"]
    for value,key in [(fmean(changes),"mean"),(samples[249],"lower"),(samples[9749],"upper")]:
        near(value,reference[key])
    assert sum(x>0 for x in changes)==reference["positive"]
    print("Checked selection, paired effects, sign count and interval for twelve seeds.")

if __name__=="__main__":
    check()
