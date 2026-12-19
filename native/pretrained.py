"""Optional, offline exercise using a pinned SmolLM2-1.7B model and synthetic text."""
import argparse
import base64
import gc
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

from .train import train, publish, evaluate, read_json, torch, load_file
from .recipe import checked, require
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

REVISION = "d4c18ccb8a25e6e637e0609aac08a5d1a0436d1b"
WEIGHTS = "1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0"
MODEL = "HuggingFaceTB/SmolLM2-1.7B"
CODES = (("moon","green"),("sun","blue"),("sea","red"),("leaf","white"))
FRAMES = (
    "The badge for the {} is",
    "Today the badge for the {} is",
    "At the ticket booth, the badge for the {} is",
    "On this map, the badge for the {} is",
)
HELD = "At the north gate, visitors learn that the badge for the {} is"


def fixture(tok):
    encode=lambda text: tok.encode(text, add_special_tokens=False)
    decode=lambda ids: tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    # Permute the order of objects across templates. No text from outside the
    # project is used as training or evaluation data for the adapters.
    def sentence(frame, i):
        key,answer=CODES[i%len(CODES)]
        return frame.format(key)+" "+answer+".\n"
    practice=''.join(sentence(frame,j+k+turn) for turn in range(8)
                     for j,frame in enumerate(FRAMES) for k in range(len(CODES)))
    bank=''.join(sentence(HELD,k) for k in range(40))
    n=len(encode(practice))
    size=(100*n+84)//85
    ids=encode(practice+bank)[:size]
    text=decode(ids)
    require(encode(text)==ids and int(.85*len(ids))==n and ids[:n]==encode(practice),
            "Synthetic split does not coincide with the trainer's split")
    prompts=[HELD.format(key) for key,_ in CODES]
    context=len(encode(prompts[0]))
    for prompt,(_,color) in zip(prompts,CODES):
        target=encode(" "+color)
        require(prompt not in practice and prompt+" "+color in text[len(practice):],
                "A probe phrase crossed the data boundary")
        require(len(target)==1 and encode(prompt+" "+color)==encode(prompt)+target,"Expected one color token")
    require(ids[n:n+context]==encode(prompts[0]) and ids[n+context]==encode(" green")[0],
            "The first validation answer is not aligned")
    return text,context


@torch.inference_mode()
def questions(model,tok):
    rows=[]
    for key,color in CODES:
        prompt=HELD.format(key)
        answer=tok.encode(' '+color,add_special_tokens=False)[0]
        ids=tok.encode(prompt,add_special_tokens=False)
        logits=model(input_ids=torch.tensor([ids]),use_cache=False).logits[0,-1].float()
        p=logits.softmax(-1)
        top=int(p.argmax())
        rows.append({"prompt":prompt,"answer":color,"top":tok.decode([top])[:48],
                     "p":p[answer].item(),"topId":top,"target":answer,"confidence":p[top].item()})
    return rows


def run(base,out):
    require(not out.exists(),"Use a new output directory")
    started=time.perf_counter()
    with (base/"model.safetensors").open("rb") as file:
        require(hashlib.file_digest(file,"sha256").hexdigest()==WEIGHTS,"Unexpected published model weights")
    torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False,use_fast=True)
    text,context=fixture(tok)
    cfg=checked({**read_json(Path(__file__).with_name("recipe.json")),
        "rank":8,"alpha":16,"layers":6,"targets":"qkvo","steps":24,"every":4,
        "ramp":2,"schedule":"cosine","context":context,"batch":2,"rateA":.00015,"rateB":.0025})
    out.mkdir(parents=True,exist_ok=False)
    source=out/"badges.txt"
    source.write_text(text,encoding="utf-8")
    publish(out/"recipe.json",cfg)
    queries=[{"prompt":HELD.format(key),"answer":" "+color} for key,color in CODES]
    publish(out/"probes.json",queries)
    trace=train(base,source,out/"paired",cfg,device="cpu",labels=True,save_every=12,probes=queries)
    require(trace["baseParameters"]>1_600_000_000,"Unexpected model size")
    require(trace["base"]==trace["control"],"Control changed")
    rows=trace["rows"]
    require(rows[-1]["A"]["gradient"]>0 and rows[-1]["B"]["gradient"]>0,"Expected adapter gradients")
    require(rows[-1]["A"]["targetP"]!=rows[-1]["B"]["targetP"],"Expected distinct histories")
    gc.collect()
    resumed=train(base,source,out/"continued",cfg,device="cpu",labels=True,resume=out/"paired"/"step-000012",probes=queries)
    require(resumed["rows"]==rows,"Resume did not reproduce all observations")
    final="step-000024"
    for f in ("A/adapter_model.safetensors","B/adapter_model.safetensors","moments.safetensors"):
        a=load_file(str(out/"paired"/final/f))
        b=load_file(str(out/"continued"/final/f))
        require(a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a),"Restored tensor differs")
    del a,b
    gc.collect()
    # Isolate measurement overhead and any training perturbation on the
    # same hardware. Both runs keep evaluation and checkpoint cadence fixed.
    basic=train(base,source,out/"basic",cfg,device="cpu",labels=True,save_every=12)
    for extended,plain in zip(rows,basic["rows"],strict=True):
        require(extended["step"]==plain["step"],"Different step grid")
        for s in ("A","B"):
            require({k:v for k,v in extended[s].items() if k!="probes"}==plain[s],
                    "Question measurement changed a validation or training result")
    for step in ("step-000012",final):
        for f in ("A/adapter_model.safetensors","B/adapter_model.safetensors","moments.safetensors"):
            a=load_file(str(out/"paired"/step/f))
            b=load_file(str(out/"basic"/step/f))
            require(a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a),
                    "Question measurement changed training")
    del a,b
    gc.collect()
    tokens=torch.tensor(tok.encode(text,add_special_tokens=False))
    valid=tokens[int(.85*len(tokens)):]
    net=AutoModelForCausalLM.from_pretrained(base,dtype=torch.float32,local_files_only=True,
                  use_safetensors=True,attn_implementation="eager",low_cpu_mem_usage=True,trust_remote_code=False)
    net.eval()
    probes={"base":questions(net,tok)}
    for s in ("A","B"):
        net2=PeftModel.from_pretrained(net,out/"paired"/final/s,is_trainable=False,local_files_only=True)
        net2.eval()
        output=evaluate(net2,valid,context,"cpu")
        require(all(output[k]==rows[-1][s][k] for k in output),"Independent PEFT export differs")
        probes[s]=questions(net2,tok)
        require(probes[s][0]["p"]==rows[-1][s]["targetP"],"First probe differs from viewer")
        for observation,restored in zip(rows[-1][s]["probes"],probes[s],strict=True):
            require(observation["top"]==restored["topId"] and observation["targetP"]==restored["p"],
                    "Reloaded question differs from recorded observation")
        net=net2.unload()
    raw=(out/"paired"/"trace.json").read_bytes()
    summary={"model":MODEL,"revision":REVISION,"weights":WEIGHTS,"parameters":trace["baseParameters"],
             "perAdapter":trace["trainablePerBranch"],"control":True,"resume":True,"reload":True,
             "inspection":{"matchedSteps":[12,24],"withoutQuestionsSeconds":basic["elapsed"],
                 "withQuestionsSeconds":trace["elapsed"],"sameHost":True,
                 "arch":platform.machine(),"threads":torch.get_num_threads()},
             "trainingSeconds":trace["elapsed"],"totalSeconds":time.perf_counter()-started,
             "textSHA256":hashlib.sha256(source.read_bytes()).hexdigest(),
             "traceSHA256":hashlib.sha256(raw).hexdigest(),"probes":probes}
    publish(out/"result.json",summary)
    # These annotations contain only the fixed public fixture. Never copy
    # paths, checkpoint tensors or an arbitrary local training set to CI.
    import gzip
    for label,values in [("Badge report",(out/"result.json").read_bytes()),("Badge trace",raw)]:
        encoded=base64.b64encode(gzip.compress(values,mtime=0)).decode()
        for i in range(0,len(encoded),3500):
            print("::notice::"+label+" "+str(i)+" "+encoded[i:i+3500])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    try:
        run(args.base,args.out)
    except Exception as exc:
        import traceback
        location=traceback.extract_tb(exc.__traceback__)[-1]
        print(f"::error::Pretrained fixture line {location.lineno} {type(exc).__name__} {str(exc)[:360]}",file=sys.stderr)
        raise
