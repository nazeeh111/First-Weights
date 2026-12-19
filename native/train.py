"""Train two matched LoRA adapters on a trusted local decoder. No network service."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

# Respect the local-only contract even with a normally networked HF installation.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from .recipe import TRACE, SIDES, checked, data_id, digest_files, offsets, prepare_probes, rate, read_json, require, validation_offsets

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file


def publish(path, obj):
    payload = (json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":"))+"\n").encode()
    require(len(payload) <= 8*1024*1024, "Report too large")
    # All outputs go to a new directory. Readers see only completed JSON.
    temporary = path.with_suffix(".part")
    temporary.write_bytes(payload)
    temporary.replace(path)


def model_device(choice):
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    require(choice in ("cpu", "cuda", "mps"), "Use cpu, cuda or mps")
    return choice


def windows(tokens, starts, context, device):
    x = torch.stack([tokens[i:i+context+1] for i in starts]).to(device)
    return x[:, :-1], x[:, 1:]


def nll(logits, labels):
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1))


def snapshot(model, side):
    weights = get_peft_model_state_dict(model, adapter_name="arm"+side, save_embedding_layers=False)
    return {key:t.detach().cpu().clone().contiguous() for key,t in weights.items()}


def restore_weights(model, side, tensors):
    expected = snapshot(model, side)
    require(set(tensors) == set(expected), "Adapter parameter list differs")
    for name, tensor in tensors.items():
        require(tensor.shape==expected[name].shape and tensor.dtype==expected[name].dtype and
                torch.isfinite(tensor).all().item(), "Invalid adapter tensor")
    set_peft_model_state_dict(model, tensors, adapter_name="arm"+side)
    actual = snapshot(model, side)
    require(all(torch.equal(actual[key],t) for key,t in tensors.items()), "Adapter restoration failed")


def setup(base, cfg, device):
    torch.manual_seed(cfg["seed"])
    dtype = torch.bfloat16 if device=="cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=dtype, attn_implementation="eager", local_files_only=True, trust_remote_code=False,
        use_safetensors=True, low_cpu_mem_usage=True).to(device)
    full = sum(p.numel() for p in model.parameters())
    layers = model.config.num_hidden_layers
    require(cfg["layers"]<=layers, f"Model has only {layers} layers")
    require(cfg["context"] <= model.config.max_position_embeddings, "Context exceeds this model's maximum")
    require(not getattr(model,"is_quantized",False), "Use a non-quantized local checkpoint")
    targets = ["q_proj", "v_proj"] if cfg["targets"]=="qv" else ["q_proj","k_proj","v_proj","o_proj"]
    selected = list(range(layers-cfg["layers"], layers))
    settings = LoraConfig(task_type=TaskType.CAUSAL_LM, r=cfg["rank"], lora_alpha=cfg["alpha"],
                          bias="none", lora_dropout=0., target_modules=targets,
                          layers_to_transform=selected, layers_pattern="layers")
    net = get_peft_model(model, settings, adapter_name="armA")
    net.add_adapter("armB", copy.deepcopy(settings))
    # Start from identical trainable factors, not just identical base weights.
    restore_weights(net, "B", snapshot(net, "A"))
    params = {}
    opts = {}
    for s in SIDES:
        net.set_adapter("arm"+s)
        net.eval()  # deterministic dropout behavior, gradients remain enabled
        names = [(name,p) for name,p in net.named_parameters() if p.requires_grad]
        require(len(names) == len(targets)*len(selected)*2 and
                all(".lora_" in name and ".arm"+s+"." in name for name,_ in names),
                "Not every selected projection has an isolated LoRA pair")
        params[s] = [p for _,p in names]
        opts[s] = torch.optim.AdamW(params[s],lr=cfg["rate"+s],weight_decay=cfg["decay"],foreach=False)
    require(not {p.data_ptr() for p in params["A"]}.intersection(p.data_ptr() for p in params["B"]),
            "Adapter storage must not be shared")
    return net, params, opts, full


def file_checks(folder):
    files = ["record.json","moments.safetensors"] + [s+"/"+f for s in SIDES
             for f in ("adapter_config.json","adapter_model.safetensors")]
    return {f:hashlib.sha256((folder / f).read_bytes()).hexdigest() for f in files}


def save_checkpoint(model, params, opts, trace, identity, out):
    step=trace["rows"][-1]["step"]
    root=out/f"step-{step:06d}"
    stage=out/f"writing-{step:06d}"
    stage.mkdir()
    state={}
    for s in SIDES:
        dest=stage/s
        dest.mkdir()
        config=copy.deepcopy(model.peft_config["arm"+s])
        config.inference_mode=True
        config.base_model_name_or_path=None
        config.save_pretrained(dest)
        save_file(snapshot(model,s),str(dest/"adapter_model.safetensors"),metadata={"format":"pt"})
        for i,p in enumerate(params[s]):
            for key in ("step","exp_avg","exp_avg_sq"):
                state[f"{s}.{i}.{key}"]=opts[s].state[p][key].detach().cpu().clone().contiguous()
    save_file(state,str(stage/"moments.safetensors"))
    publish(stage/"record.json", trace)
    publish(stage/"manifest.json", {"identity":identity,"files":file_checks(stage)})
    stage.rename(root)
    return root


def restore_checkpoint(model, params, opts, folder, identity, cfg):
    manifest = read_json(folder/"manifest.json")
    require(manifest=={"identity":identity,"files":file_checks(folder)}, "Checkpoint, base, recipe or text differs")
    trace = read_json(folder/"record.json", 8*1024*1024)
    require(trace["format"]==TRACE and trace["config"]==cfg,"Different recipe")
    step=trace["rows"][-1]["step"]
    require(type(step) is int and 0<step<cfg["steps"],"Invalid checkpoint step")
    state=load_file(str(folder/"moments.safetensors"),device="cpu")
    for s in SIDES:
        restore_weights(model,s,load_file(str(folder/s/"adapter_model.safetensors"),device="cpu"))
        for i,p in enumerate(params[s]):
            for key in ("step","exp_avg","exp_avg_sq"):
                t=state[f"{s}.{i}.{key}"]
                require(torch.isfinite(t).all().item() and t.dtype==torch.float32,"Invalid optimizer state")
                if key=="step":
                    require(t.ndim==0 and t.item()==step,"Adam step mismatch")
                else:
                    require(t.shape==p.shape and (key!="exp_avg_sq" or torch.all(t>=0).item()),"Invalid moment")
                opts[s].state[p][key]=t if key=="step" else t.to(p.device)
    return trace


def vector(values, size=16):
    # Average contiguous channel groups for display, not for prediction.
    return [round(x.float().mean().item(),6) for x in torch.tensor_split(values,min(size,values.shape[-1]))]


@torch.no_grad()
def evaluate(model, valid, context, device):
    # One validation window at a time limits the full-vocabulary buffer.
    losses=[]
    for j in reversed(validation_offsets(len(valid), context)):
        x,y=windows(valid,[j],context,device)
        out=model(input_ids=x,use_cache=False,output_hidden_states=j==0,output_attentions=j==0)
        losses.append(nll(out.logits, y).item())
    p=out.logits[0,-1].float().softmax(-1)
    target=int(y[0,-1])
    top=int(p.argmax())
    require(all(math.isfinite(n) for n in losses),"Non-finite validation loss")
    tail=min(context,16)
    attn=out.attentions[-1][0,:,-1,-tail:].float().mean(0)
    return {"loss":sum(losses)/len(losses),"target":target,"top":top,
            "confidence":p[top].item(),"targetP":p[target].item(),
            "attention":[round(v,7) for v in attn.cpu().tolist()],
            "hidden":vector(out.hidden_states[-1][0,-1])}


@torch.no_grad()
def answer_probe(model, ids, target, device):
    x=torch.tensor([ids],dtype=torch.long,device=device)
    out=model(input_ids=x,use_cache=False,output_hidden_states=True,output_attentions=True)
    logits=out.logits[0,-1].float()
    p=logits.softmax(-1)
    top=int(p.argmax())
    attention=out.attentions[-1][0,:,-1,-16:].float().mean(dim=0).cpu().tolist()
    return {"top":top,"target":target,"confidence":p[top].item(),"targetP":p[target].item(),
            "loss":-logits.log_softmax(-1)[target].item(),
            "attention":[round(v,7) for v in attention],"hidden":vector(out.hidden_states[-1][0,-1])}


def train_step(model, side, params, opt, pair, cfg, step):
    model.set_adapter("arm"+side)
    model.eval()
    lr=rate(cfg,side,step)
    opt.param_groups[0]["lr"]=lr
    opt.zero_grad(set_to_none=True)
    x,y=pair
    result=model(input_ids=x,use_cache=False)
    loss=nll(result.logits,y)
    require(torch.isfinite(loss).item(),"Non-finite batch loss")
    loss.backward()
    require(all(t.grad is not None for t in params),"An adapter parameter has no gradient")
    norm=torch.nn.utils.clip_grad_norm_(params,cfg["clip"],error_if_nonfinite=True,foreach=False)
    opt.step()
    return {"lr":lr,"gradient":float(norm),"train":float(loss.detach())}


def train(base, text, out, cfg, *, resume=None, stop=None, device="auto", labels=False, save_every=0, probes=None):
    started=time.perf_counter()
    cfg=checked(cfg)
    end=cfg["steps"] if stop is None else stop
    require(1<=end<=cfg["steps"],"Stop must be within the planned run")
    require(save_every>=0,"Invalid checkpoint interval")
    require(not out.exists(),"Use a new output directory for every run")
    require(base.is_dir() and text.is_file(),"Supply local model and text paths")
    require(0<text.stat().st_size<=32*1024**2,"Use up to 32 MiB of UTF-8 text")
    raw=text.read_bytes()
    identity=data_id(raw,cfg,digest_files(base))
    tok=AutoTokenizer.from_pretrained(base,use_fast=True,local_files_only=True,trust_remote_code=False)
    questions=[]
    if probes is not None:
        questions=prepare_probes(probes,lambda p:tok.encode(p,add_special_tokens=False),cfg["context"])
        identity=hashlib.sha256((identity+json.dumps(probes,sort_keys=True)).encode()).hexdigest()
    tokens=torch.tensor(tok.encode(raw.decode("utf-8"),add_special_tokens=False),dtype=torch.long)
    split=int(.85*len(tokens))
    training,valid=tokens[:split],tokens[split:]
    length=cfg["context"]
    require(min(len(training),len(valid))>length,"Too little text for the 85/15 split. Reduce context.")
    device=model_device(device)
    model,params,opts,count=setup(base,cfg,device)
    size=model.config.vocab_size
    require(int(tokens.min())>=0 and int(tokens.max())<size,"Tokenizer and base vocabulary disagree")
    require(all(0<=x<size for ids,y,_ in questions for x in [*ids,y]),"Probe vocabulary differs")
    descriptors=[{"length":len(ids),**({"prompt":prompt} if labels else {})} for ids,_,prompt in questions]
    def probe():
        result=evaluate(model,valid,length,device)
        if questions:
            result["probes"]=[answer_probe(model,ids,y,device) for ids,y,_ in questions]
        return result
    with model.disable_adapter():
        frozen=probe()
    label=lambda i:tok.decode([i],skip_special_tokens=False,clean_up_tokenization_spaces=False)[:48]
    if resume is not None:
        trace=restore_checkpoint(model,params,opts,resume,identity,cfg)
        require(trace.get("questions",[])==descriptors,"Probe text or label mode differs")
        require(trace["labels"]==labels and trace["device"]==device,"Use the same device type and token label setting")
        require(abs(trace["base"]["loss"]-frozen["loss"])<=1e-5,"Base logits have drifted")
        first=trace["rows"][-1]["step"]
        for s in SIDES:
            model.set_adapter("arm"+s)
            m=probe()
            saved=trace["rows"][-1][s]
            require(m["top"]==saved["top"] and abs(m["loss"]-saved["loss"])<1e-5,
                    "Restored adapter predictions differ")
            for a,b in zip(m.get("probes",[]),saved.get("probes",[]),strict=True):
                require(a["top"]==b["top"] and abs(a["targetP"]-b["targetP"])<1e-5,"Probe restoration differs")
    else:
        first=0
        initial={}
        for s in SIDES:
            model.set_adapter("arm"+s)
            initial[s]=probe()
            require(initial[s]==frozen,"Initial adapters must reproduce the frozen model")
        trace={"format":TRACE,"config":cfg,"device":device,"model":model.config.model_type,
               "baseParameters":count, "trainablePerBranch":sum(p.numel() for p in params["A"]),
               "training":len(training),"validation":len(valid),"validationWindows":len(validation_offsets(len(valid),length)),
               "labels":labels,"tokens":{},"base":frozen,"rows":[{"step":0,**initial}],"elapsed":0.}
    if questions:
        trace["questions"]=descriptors
        samples=len(trace["rows"])+sum(1 for i in range(first+1,end+1)
            if i==1 or i%cfg["every"]==0 or i==end or (save_every and i%save_every==0))
        require(samples<=260,"Probes need at most 260 saved observations. Increase evaluation or save intervals")
    require(end>first,"Stop must follow the restored checkpoint")
    out.mkdir(parents=True,exist_ok=False)
    prior=trace["elapsed"]
    def report():
        if labels:
            for q in (trace["rows"][-1]["A"],trace["rows"][-1]["B"]):
                for r in [q,*q.get("probes",[])]:
                    for k in ("target","top"):
                        trace["tokens"][str(r[k])]=label(r[k])
        trace["elapsed"]=prior+time.perf_counter()-started
        publish(out/"trace.json",trace)
    report()
    for step in range(first+1,end+1):
        starts=offsets(cfg,step,len(training))
        pair=windows(training,starts,length,device)
        row={"step":step}
        record=step==1 or step%cfg["every"]==0 or step==end or (save_every and step%save_every==0)
        for s in SIDES:
            statistics=train_step(model,s,params[s],opts[s],pair,cfg,step)
            if record:
                row[s]={**probe(),**statistics}
        if record:
            trace["rows"].append(row)
            report()
            if step==end or (save_every and step%save_every==0):
                with model.disable_adapter():
                    control=probe()
                require(control==frozen,"The frozen baseline changed")
                trace["control"]=control
                trace["controlStep"]=step
                save_checkpoint(model,params,opts,trace,identity,out)
                report()
            print(f"Step {step}/{cfg['steps']}   validation A {row['A']['loss']:.5f}   B {row['B']['loss']:.5f}",flush=True)
    return trace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("base","text","out","recipe"):
        parser.add_argument("--"+k,required=True,type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--stop-after",type=int)
    parser.add_argument("--save-every",type=int,default=0)
    parser.add_argument("--device",choices=["auto","cpu","cuda","mps"],default="auto")
    parser.add_argument("--probes",type=Path,help="Local JSON array of {prompt,answer} next-token checks")
    parser.add_argument("--labels",action="store_true",help="Include decoded answers and probe prompts. May reveal private text.")
    args=parser.parse_args()
    train(args.base,args.text,args.out,read_json(args.recipe),resume=args.resume,stop=args.stop_after,
          device=args.device,labels=args.labels,save_every=args.save_every,
          probes=read_json(args.probes) if args.probes else None)


if __name__ == "__main__":
    main()
