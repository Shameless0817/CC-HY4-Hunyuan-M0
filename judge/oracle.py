"""Construct official CPU/FP32 targets in the judge-only environment."""
from itertools import chain, cycle, islice
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

def save(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

public=Path("/inputs")
gold=Path("/gold")
exposed=Path("/fixtures")
requests=json.loads((public/"requests.json").read_text())
tokenizer=AutoTokenizer.from_pretrained("/model",local_files_only=True)
model=AutoModelForCausalLM.from_pretrained("/model",local_files_only=True,dtype=torch.float32).eval()
natural=list(tokenizer.apply_chat_template([{"role":"user","content":(public/"01-project.md").read_text()}],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False))[:512]
bench=list(islice(cycle(chain.from_iterable(r["input_ids"] for r in requests)),512))
select=[0,1,127,255,511]
torch.set_num_threads(2)
with torch.inference_mode():
    for name,ids in [("natural",natural),("public",bench)]:
        assert len(ids)==512
        save(exposed/(name+".json"),ids)
        values={}
        rows=torch.tensor(select,dtype=torch.long)
        def capture(i):
            def hook(module,args,value):
                h=value[0] if isinstance(value,tuple) else value
                values["layer%d.output"%i]=h[0,rows].cpu().numpy().copy()
            return hook
        handles=[l.register_forward_hook(capture(i)) for i,l in enumerate(model.model.layers)]
        result=model(input_ids=torch.tensor([ids]),use_cache=True)
        for h in handles:h.remove()
        for i,layer in enumerate(result.past_key_values.layers):
            for k,t in (("k",layer.keys),("v",layer.values)):
                values["layer%d.%s"%(i,k)]=t[0,:,rows,:].transpose(0,1).reshape(len(rows),-1).cpu().numpy().copy()
        logits=result.logits[0].cpu().numpy()
        values["logits"]=logits[select].copy()
        np.savez(gold/(name+"-pairs.npz"),**values)
        np.save(gold/(name+"-logits.npy"),logits,allow_pickle=False)
        del result,logits,values
    samples=list(requests)
    for name,text in [("new-CN","请写出星期一之后的一天。"),("new-EN","Complete the sequence: two, four, six,")]:
        ids=tokenizer.apply_chat_template([{"role":"user","content":text}],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
        samples.append(dict(name=name,prompt=text,input_ids=ids,eos=120020,limit=9))
    for n in (511,512):
        samples.append(dict(name="boundary-"+str(n),prompt="",input_ids=list(islice(cycle(requests[0]["input_ids"]),n)),limit=2,eos=120020))
    save(exposed/"eight.json",samples)
    outputs={}
    for r in samples:
        ids=torch.tensor([r["input_ids"]]);limit=min(r["limit"],512-ids.shape[1])
        output=[]
        if limit:
            config=GenerationConfig(do_sample=False,num_beams=1,repetition_penalty=1.0,max_new_tokens=limit,eos_token_id=r["eos"],pad_token_id=120002,use_cache=True)
            output=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=config)[0,ids.shape[1]:].tolist()
        outputs[r["name"]]=output
    save(gold/"eight.json",outputs)
frozen=json.loads((public/"m0-generation.json").read_text())["records"]
assert outputs=={r["name"]:r["expected"] for r in frozen}, "Official generation oracle differs from the historical release"
print("Official HF generated two 512-position matrices, sampled 73 tensors per prefix, and reproduced all eight archived generation sequences.")
