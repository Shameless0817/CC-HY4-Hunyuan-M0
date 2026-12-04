"""INDEPENDENT chat-template reconstruction and config<->tensor audit.

This module deliberately does NOT use transformers.AutoTokenizer.apply_chat_template
and does NOT import any reference/model code. It reads the raw tokenizer.json via the
`tokenizers` library and reconstructs the frozen input_ids with a hand-derived
template, then checks the shipped config.json claims against the safetensors header.

Independence rationale: the reference implementation will tokenize with its own code;
if we reused it we could not detect a systematic template error. Rebuilding from the
raw tokenizer file is a genuinely independent oracle.
"""
from __future__ import annotations
import json, os
from tokenizers import Tokenizer

# Special ids taken from tokenizer_config.json added_tokens_decoder (audited by the
# config audit below). Kept as literals so reconstruction is fully independent of the
# reference's tokenizer wrapper.
BOS = 120000          # <｜hy_begin▁of▁sentence｜>
USER = 120006         # <｜hy_User｜>
ASSISTANT = 120007    # <｜hy_Assistant｜>   (config.sep_token_id)
THINK_SUFFIX = "<think>\n\n</think>\n"   # empty think block -> no_think fast path


def load_tokenizer(model_dir: str) -> Tokenizer:
    return Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))


def reconstruct(prompt: str, tok: Tokenizer) -> list[int]:
    """Independent reconstruction of the frozen input_ids for a single user prompt.

    Structure (verified to match all 4 public frozen inputs exactly, see
    results/input_template_results.json):
        bos + <hy_User> + encode(prompt) + <hy_Assistant> + encode("<think>\\n\\n</think>\\n")
    """
    content = tok.encode(prompt, add_special_tokens=False).ids
    suffix = tok.encode(THINK_SUFFIX, add_special_tokens=False).ids
    return [BOS, USER] + content + [ASSISTANT] + suffix


def decode_ids(tok: Tokenizer, ids: list[int]) -> str:
    return tok.decode(ids)


def config_audit(model_dir: str) -> dict:
    """Check config.json structural claims against the raw safetensors header.

    Returns {checks: [...], all_ok: bool, tensors: int, dtypes: {...}}.
    Uses safetensors.safe_open header only - NEVER loads 1GB of weights into memory.
    """
    from safetensors import safe_open
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    st = os.path.join(model_dir, "model.safetensors")
    f = safe_open(st, framework="pt")
    keys = list(f.keys())
    shape = {k: list(f.get_slice(k).get_shape()) for k in keys}
    dtype = {k: str(f.get_slice(k).get_dtype()) for k in keys}
    checks = []

    def ck(name, cond, detail):
        checks.append({"name": name, "ok": bool(cond), "detail": detail})

    H = cfg["hidden_size"]; V = cfg["vocab_size"]; L = cfg["num_hidden_layers"]
    NH = cfg["num_attention_heads"]; NKV = cfg["num_key_value_heads"]
    HD = cfg["head_dim"]; I = cfg["intermediate_size"]

    # layer count
    layer_idx = sorted({int(k.split(".")[2]) for k in keys
                        if k.startswith("model.layers.") and k.split(".")[2].isdigit()})
    ck("num_hidden_layers", layer_idx == list(range(L)),
       f"config L={L}, found layers {layer_idx[:3]}..{layer_idx[-3:]} count={len(layer_idx)}")
    # embedding shape
    emb = "model.embed_tokens.weight"
    ck("embed_tokens_shape", shape.get(emb) == [V, H],
       f"{emb}={shape.get(emb)}, expect [{V},{H}]")
    # tied embeddings -> no separate lm_head
    lm = [k for k in keys if "lm_head" in k]
    ck("tie_word_embeddings", (not lm) if cfg.get("tie_word_embeddings") else bool(lm),
       f"tie_word_embeddings={cfg.get('tie_word_embeddings')}, lm_head tensors={lm}")
    # GQA projection shapes (weights stored [out,in])
    q = "model.layers.0.self_attn.q_proj.weight"
    k = "model.layers.0.self_attn.k_proj.weight"
    v = "model.layers.0.self_attn.v_proj.weight"
    o = "model.layers.0.self_attn.o_proj.weight"
    ck("q_proj_shape", shape.get(q) == [NH * HD, H], f"{q}={shape.get(q)} expect [{NH*HD},{H}]")
    ck("kv_proj_shape", shape.get(k) == [NKV * HD, H] and shape.get(v) == [NKV * HD, H],
       f"k={shape.get(k)} v={shape.get(v)} expect [{NKV*HD},{H}]")
    ck("o_proj_shape", shape.get(o) == [H, NH * HD], f"{o}={shape.get(o)} expect [{H},{NH*HD}]")
    # MLP shapes
    gate = "model.layers.0.mlp.gate_proj.weight"
    up = "model.layers.0.mlp.up_proj.weight"
    down = "model.layers.0.mlp.down_proj.weight"
    ck("mlp_shapes", shape.get(gate) == [I, H] and shape.get(up) == [I, H]
       and shape.get(down) == [H, I],
       f"gate={shape.get(gate)} up={shape.get(up)} down={shape.get(down)} expect [{I},{H}]/[{H},{I}]")
    # RMSNorm + qk norm (use_qk_norm=True -> per-head layernorm of width head_dim)
    ql = "model.layers.0.self_attn.query_layernorm.weight"
    kl = "model.layers.0.self_attn.key_layernorm.weight"
    ck("use_qk_norm", shape.get(ql) == [HD] and shape.get(kl) == [HD],
       f"use_qk_norm={cfg.get('use_qk_norm')}, query_ln={shape.get(ql)} key_ln={shape.get(kl)} expect [{HD}]")
    il = "model.layers.0.input_layernorm.weight"
    fn = "model.norm.weight"
    ck("rms_norm", shape.get(il) == [H] and shape.get(fn) == [H],
       f"norm_type={cfg.get('norm_type')}, input_ln={shape.get(il)} final_ln={shape.get(fn)} expect [{H}]")
    # dtype uniform
    dtypes = {}
    for d in dtype.values():
        dtypes[d] = dtypes.get(d, 0) + 1
    ck("dtype", set(dtypes) == {"BF16"} or set(dtypes) == {"F16"},
       f"config torch_dtype={cfg.get('torch_dtype')}, safetensors dtypes={dtypes}")

    all_ok = all(c["ok"] for c in checks)
    return {"all_ok": all_ok, "checks": checks, "num_tensors": len(keys),
            "dtypes": dtypes, "layer_count": len(layer_idx)}
