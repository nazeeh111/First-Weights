"""Build a reproducible local decoder and exercise the real adapter trainer."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys

from .train import train, publish, evaluate, read_json, torch, load_file
from .recipe import checked
from peft import PeftModel
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, AutoModelForCausalLM

WORDS = ["<unk>", "<pad>", "sun", "moon", "sky", "sea", "is", "gold", "white", "red", "blue", "."]
OLD = "sun is gold . moon is white . sky is red . sea is blue . "
NEW = "sun is white . moon is gold . sky is blue . sea is red . "


def build(root, large=False):
    require_new=not root.exists()
    if not require_new:
        raise FileExistsError("Use a new example directory")
    root.mkdir(parents=True)
    torch.manual_seed(73)
    tokenizer=Tokenizer(WordLevel({token:i for i,token in enumerate(WORDS)},unk_token="<unk>"))
    tokenizer.pre_tokenizer=WhitespaceSplit()
    tok=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token="<unk>",pad_token="<pad>")
    base=root/"base"
    c=LlamaConfig(vocab_size=len(tok),hidden_size=2048 if large else 64,
                  intermediate_size=4864 if large else 128,num_hidden_layers=25 if large else 2,
                  num_attention_heads=16 if large else 4,num_key_value_heads=4 if large else 2,
                  max_position_embeddings=128,tie_word_embeddings=False,
                  use_cache=False,bos_token_id=None,eos_token_id=None,pad_token_id=1)
    c._attn_implementation="eager"
    model=LlamaForCausalLM(c)
    if not large:
        # A deliberately tiny pretrained baseline learns the original code
        # before the low-rank adapters see contradictory evidence.
        input_ids=torch.tensor([tok.encode(OLD*4, add_special_tokens=False)])
        opt=torch.optim.AdamW(model.parameters(),lr=.004)
        for _ in range(32):
            opt.zero_grad(set_to_none=True)
            result=model(input_ids=input_ids,labels=input_ids)
            result.loss.backward()
            opt.step()
        del opt,result
    model.save_pretrained(base,safe_serialization=True,max_shard_size="1GB")
    tok.save_pretrained(base)
    del model
    gc.collect()
    text=root/"evidence.txt"
    text.write_text(NEW*60,encoding="utf-8")
    cfg=checked({**read_json(Path(__file__).with_name("recipe.json")),
        "context":10,"rateA":.0003,"rateB":.008,"steps":8 if large else 24,
        "every":1 if large else 2,"schedule":"constant" if large else "cosine",
        "ramp":0 if large else 2,"decay":.01,"targets":"qv","batch":1 if large else 3})
    publish(root/"recipe.json",cfg)
    return base,text,cfg,tok


def exercise(root,large):
    torch.set_num_threads(2)
    base,text,cfg,tok=build(root,large)
    outputs=root/"paired"
    trace=train(base,text,outputs,cfg,device="cpu",labels=not large,save_every=4 if large else 0)
    rows=trace["rows"]
    run=outputs/f"step-{cfg['steps']:06d}"
    assert rows[0]["A"]==rows[0]["B"]==trace["base"]==trace["control"]
    assert rows[-1]["A"]["gradient"]>0 and rows[-1]["B"]["gradient"]>0
    assert rows[-1]["A"]["targetP"] != rows[-1]["B"]["targetP"]
    assert trace["baseParameters"] > (10**9 if large else 0)
    raw=(outputs/"trace.json").read_bytes()
    assert str(root).encode() not in raw and NEW.strip().encode() not in raw
    if large:
        assert trace["tokens"]=={}
        saved=outputs/"step-000004"
    else:
        train(base,text,root/"early",cfg,device="cpu",stop=8,labels=True)
        saved=root/"early"/"step-000008"
    gc.collect()
    restored=train(base,text,root/"restored",cfg,device="cpu",resume=saved,labels=not large)
    assert restored["rows"]==rows
    for file in ("A/adapter_model.safetensors","B/adapter_model.safetensors","moments.safetensors"):
        before=load_file(str(run/file))
        after=load_file(str(root/"restored"/run.name/file))
        assert set(before)==set(after) and all(torch.equal(before[k],after[k]) for k in before)
    if not large:
        # Scoring extra prompts cannot perturb optimization or leak their text by default.
        probes=[{"prompt":"sky is","answer":" blue"},{"prompt":"moon is","answer":" gold"}]
        extra=train(base,text,root/"probes",cfg,device="cpu",probes=probes)
        assert extra["questions"]==[{"length":2},{"length":2}] and not extra["tokens"]
        for s in ("A","B"):
            for measured,plain in zip(extra["rows"],rows,strict=True):
                assert {k:v for k,v in measured[s].items() if k!="probes"}==plain[s]
            first=load_file(str(run/s/"adapter_model.safetensors"))
            second=load_file(str(root/"probes"/run.name/s/"adapter_model.safetensors"))
            assert all(torch.equal(t,second[k]) for k,t in first.items())
        # A changed recipe must never consume the saved moments.
        try:
            train(base,text,root/"bad",{**cfg,"rateB":.01},device="cpu",resume=saved,labels=True)
        except ValueError as e:
            assert "differs" in str(e)
        else:
            raise AssertionError("Accepted changed settings")
        assert not (root/"bad").exists()
        # Identical-rate control also verifies that adapter B did not inherit A's update.
        twins=train(base,text,root/"twins",{**cfg,"rateB":cfg["rateA"]},device="cpu",stop=4)
        assert all(r["A"]==r["B"] for r in twins["rows"])
        assert twins["tokens"]=={}
        assert all(torch.equal(t,load_file(str(root/"twins"/"step-000004"/"B"/"adapter_model.safetensors"))[k])
                   for k,t in load_file(str(root/"twins"/"step-000004"/"A"/"adapter_model.safetensors")).items())

    # Load both exports in PEFT independently of the trainer and score them.
    gc.collect()
    tokens=torch.tensor(tok.encode(text.read_text(), add_special_tokens=False))
    valid=tokens[int(.85*len(tokens)):]
    net=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,use_safetensors=True,
                                            attn_implementation="eager")
    for s in ("A","B"):
        loaded=PeftModel.from_pretrained(net,run/s,is_trainable=False,local_files_only=True)
        loaded.eval()
        test=evaluate(loaded,valid,cfg["context"],"cpu")
        assert all(test[k]==rows[-1][s][k] for k in test), "Exported adapter changed predictions"
        net=loaded.unload()
    summary={"test":"scale" if large else "recovery","device":trace["device"],
        "base":"random" if large else "trained on the original four-label code",
        "parameters":trace["baseParameters"],"perAdapter":trace["trainablePerBranch"],
        "steps":cfg["steps"],"control":trace["control"]==trace["base"],
        "reload":True, "resume":True,"elapsed":trace["elapsed"],
        "loss":[trace["base"]["loss"],rows[-1]["A"]["loss"],rows[-1]["B"]["loss"]],
        "traceSha256":hashlib.sha256(raw).hexdigest()}
    print("::notice::LoRA test "+json.dumps(summary))
    # Only the fixed synthetic fixture can emit an example for the public viewer.
    # Never log model state or training text from the general trainer.
    import base64
    payload=base64.b64encode(raw).decode()
    tag="scale" if large else "example"
    for i in range(0,len(payload),3500):
        print("::notice::LoRA "+tag+" "+str(i)+" "+payload[i:i+3500])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--scale",action="store_true",help="Allocate a random billion-parameter base for a paired resume test")
    args=p.parse_args()
    try:
        exercise(args.output,args.scale)
    except Exception as exc:
        import traceback
        location=traceback.extract_tb(exc.__traceback__)[-1]
        print(f"::error::LoRA check {location.name} line {location.lineno} {type(exc).__name__} {str(exc)[:380]}",file=sys.stderr)
        raise
