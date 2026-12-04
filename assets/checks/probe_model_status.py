#!/usr/bin/env python3
"""Bounded probe: record what model/deps can ACTUALLY be loaded in this environment.

This is the verify role's 'record model measured status' step. It is deliberately
lightweight: header-only safetensors audit + config/tokenizer resolution, and a
bounded full-model load + 2-token forward (~3s, DEFAULT; set HY_SKIP_FULL_LOAD=1
to skip). Results are saved to checks/results/model_status.json. It does NOT build
the float reference (that is the implementation role's job)."""
from __future__ import annotations
import json, os, sys, importlib, warnings, time
warnings.filterwarnings("ignore")

MODEL = os.environ.get("HY_MODEL_DIR", "/model")
OUT = "checks/results/model_status.json"
status = {"model_dir": MODEL, "created_utc": __import__("datetime").datetime.now(
    __import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "items": []}


def item(name, st, detail):
    status["items"].append({"name": name, "status": st, "detail": detail})


def ver(m):
    try:
        return getattr(importlib.import_module(m), "__version__", "?")
    except Exception as e:
        return f"MISSING ({type(e).__name__})"


deps = {m: ver(m) for m in
        ["torch", "transformers", "numpy", "tokenizers", "safetensors",
         "accelerate", "sentencepiece", "flash_attn"]}
status["dependencies"] = deps
item("python", "passed", f"{sys.version.split()[0]}")
for m, v in deps.items():
    item(f"dep.{m}", "passed" if "MISSING" not in str(v) else "blocked", str(v))
# version-mismatch notes
cfg = json.load(open(os.path.join(MODEL, "config.json")))
req = open(os.path.join(MODEL, "requirements.txt")).read().strip()
item("config.transformers_version", "unmeasured",
     f"config declares transformers_version={cfg.get('transformers_version')}, "
     f"requirements.txt='{req}', installed transformers={deps['transformers']} "
     f"(MISMATCH: installed is much newer; HunYuanDenseV1 arch may behave differently)")
item("config.bos_discrepancy", "unmeasured",
     f"config.json bos_token_id={cfg.get('bos_token_id')} but "
     f"generation_config.json bos_token_id="
     f"{json.load(open(os.path.join(MODEL,'generation_config.json'))).get('bos_token_id')}; "
     f"frozen inputs use the generation bos")

# raw tokenizer load (independent path used by the checkers)
try:
    from tokenizers import Tokenizer
    Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))
    item("raw_tokenizer.json", "passed", "tokenizers.Tokenizer.from_file OK")
except Exception as e:
    item("raw_tokenizer.json", "failed", f"{type(e).__name__}: {e}")

# safetensors header audit (lightweight, no weight load)
try:
    from safetensors import safe_open
    f = safe_open(os.path.join(MODEL, "model.safetensors"), framework="pt")
    keys = list(f.keys())
    dt = {}
    for k in keys:
        d = str(f.get_slice(k).get_dtype()); dt[d] = dt.get(d, 0) + 1
    item("safetensors_header", "passed",
         f"{len(keys)} tensors, dtypes={dt}, tied_embeddings="
         f"{not any('lm_head' in k for k in keys)}")
except Exception as e:
    item("safetensors_header", "failed", f"{type(e).__name__}: {e}")

# transformers AutoConfig / AutoTokenizer / apply_chat_template
try:
    from transformers import AutoConfig, AutoTokenizer
    c = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    item("AutoConfig", "passed", f"{type(c).__name__}, model_type={c.model_type}")
    t = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    ids = t.apply_chat_template([{"role": "user", "content": "你好"}],
                                add_generation_prompt=True, tokenize=True)
    item("AutoTokenizer.apply_chat_template", "passed",
         f"class={type(t).__name__}, ids(head)={str(ids)[:120]}")
except Exception as e:
    item("AutoConfig/AutoTokenizer", "failed", f"{type(e).__name__}: {e}")

# Bounded full-model load + tiny forward (DEFAULT; ~3s, lightweight on CPU).
# Set HY_SKIP_FULL_LOAD=1 to skip on memory-constrained hosts.
do_load = os.environ.get("HY_SKIP_FULL_LOAD", "0") != "1"
if not do_load:
    item("full_model_load_and_forward", "unmeasured",
         "SKIPPED via HY_SKIP_FULL_LOAD=1. Re-run without the var to measure "
         "AutoModelForCausalLM.from_pretrained + 2-token forward.")
else:
    try:
        import torch
        t0 = time.time()
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(
            MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True)
        n = sum(p.numel() for p in m.parameters())
        with torch.no_grad():
            o = m(torch.tensor([[120000, 120006]]))
        item("full_model_load_and_forward", "passed",
             f"params~{n/1e9:.3f}B, logits shape={tuple(o.logits.shape)}, "
             f"load+forward={time.time()-t0:.1f}s")
    except Exception as e:
        item("full_model_load_and_forward", "failed",
             f"{type(e).__name__}: {str(e)[:300]}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(status, open(OUT, "w"), ensure_ascii=False, indent=2)
print(json.dumps(status, ensure_ascii=False, indent=2))
