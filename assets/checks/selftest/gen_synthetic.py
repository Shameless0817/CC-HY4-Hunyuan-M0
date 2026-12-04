#!/usr/bin/env python3
"""Generate SYNTHETIC artifacts to validate the checkers (mutation testing).

The consistency artifacts come from a tiny attention model with TWO independent
code paths:
  * full_forward  - recomputes the whole prefix's K/V from scratch each step
  * incr_forward  - maintains an incremental KV cache, one token at a time
Both compute identical math; serialized as float32 they agree to ~1e-7 (a small
controlled noise models fp32 summation reassociation). This is a genuine
KV-cache-vs-full-recompute consistency signal, not hand-picked numbers.

Then deliberately INJECTED errors are derived from the clean artifact. Output-array
artifacts are also generated with one injected error each. A manifest lists every
case with its expected checker verdict.

Run from repo root:  python3 checks/selftest/gen_synthetic.py
"""
from __future__ import annotations
import json, os, copy
import numpy as np
from tokenizers import Tokenizer

OUT = "checks/selftest/artifacts"
os.makedirs(OUT, exist_ok=True)

SUF = "<think>\n\n</think>\n"
EOS = 120020
V_REAL = 120818
MAX_CTX = 512


def build_inputs():
    """Rebuild the committed CN/EN + length-boundary INPUT files (prompt-bearing
    cases use the independent template; boundary prefixes are synthetic frozen)."""
    tok = Tokenizer.from_file("/model/tokenizer.json")
    suf = tok.encode(SUF, add_special_tokens=False).ids

    def build(name, prompt, limit, eos=EOS):
        content = tok.encode(prompt, add_special_tokens=False).ids
        return {"name": name, "prompt": prompt,
                "input_ids": [120000, 120006] + content + [120007] + suf,
                "limit": limit, "eos": eos}

    holdouts = [
        build("holdout-CN", "请用一句话解释什么是光合作用。", 24),
        build("holdout-EN", "In one sentence, explain why the sky appears blue.", 24),
        build("holdout-mixed", "Translate 你好世界 into English and explain it.", 24),
    ]

    def boundary(name, target_len, limit, eos=EOS):
        fixed = 2 + 1 + len(suf)
        content_len = target_len - fixed
        assert content_len >= 1
        ids = [120000, 120006] + [292] * content_len + [120007] + suf
        assert len(ids) == target_len
        return {"name": name, "prompt": "", "input_ids": ids, "limit": limit,
                "eos": eos, "_note": "synthetic boundary prefix; prompt empty by construction"}

    boundary_cases = holdouts + [
        boundary("boundary-510", 510, 8),
        boundary("boundary-511", 511, 8),
        boundary("boundary-512", 512, 8),
        boundary("boundary-positions", 512, 0),
        boundary("prefix-short", 32, 16),
    ]
    json.dump(boundary_cases, open("checks/inputs/boundary_cases.json", "w"),
              ensure_ascii=False, indent=2)
    reqs = json.load(open("checks/inputs/requests.json"))
    cn_en = reqs + holdouts
    json.dump(cn_en, open("checks/inputs/cn_en_cases.json", "w"),
              ensure_ascii=False, indent=2)
    return reqs, boundary_cases

rng = np.random.default_rng(20240607)
D = 8
V_TOY = 32
E = rng.standard_normal((V_TOY, D)) * 0.5
Wq = rng.standard_normal((D, D)) * 0.3
Wk = rng.standard_normal((D, D)) * 0.3
Wv = rng.standard_normal((D, D)) * 0.3
Wo = rng.standard_normal((D, D)) * 0.3
Wlm = rng.standard_normal((D, V_TOY)) * 0.3
SQRT_D = np.sqrt(D)

SAMPLE = [0, 1, 127, 255, 511]   # boundary positions M1 will probe
N = 512
build_inputs()                    # regenerate committed input files first


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def full_forward(x, sample):
    """Recompute whole-prefix K/V from scratch at each sampled position."""
    H = E[x]                                  # [N,D]
    Q = H @ Wq.T; K = H @ Wk.T; Vv = H @ Wv.T  # full-prefix recompute
    out_r, k_r, v_r, lg_r = [], [], [], []
    for p in sample:
        scores = K[:p + 1] @ Q[p] / SQRT_D
        attn = softmax(scores) @ Vv[:p + 1]
        o = Wo @ attn
        out_r.append(o); k_r.append(K[p]); v_r.append(Vv[p]); lg_r.append(o @ Wlm)
    return (np.array(out_r), np.array(k_r), np.array(v_r), np.array(lg_r))


def incr_forward(x, sample, corrupt_from=None, corrupt_val=0.6):
    """Incremental decode with a KV cache; optionally corrupt cache from sample idx."""
    Kc, Vc = [], []
    out_r, k_r, v_r, lg_r = [], [], [], []
    sample_set = set(sample)
    for t in range(len(x)):
        h = E[x[t]]
        q = Wq @ h; k = Wk @ h; v = Wv @ h
        Kc.append(k.copy()); Vc.append(v.copy())
        if t in sample_set:
            idx = sample.index(t)
            if corrupt_from is not None and idx >= corrupt_from:
                # injected fault: KV cache / output corrupted from this position on
                kk = k + corrupt_val
                vv = v + corrupt_val
                Kc[-1] = kk; Vc[-1] = vv
            K = np.array(Kc); Vv = np.array(Vc)
            scores = K @ q / SQRT_D
            attn = softmax(scores) @ Vv
            o = Wo @ attn
            if corrupt_from is not None and idx >= corrupt_from:
                o = o + corrupt_val
            out_r.append(o); k_r.append(Kc[-1]); v_r.append(Vc[-1]); lg_r.append(o @ Wlm)
    return (np.array(out_r), np.array(k_r), np.array(v_r), np.array(lg_r))


def summ(a, b):
    """Standalone summary (independent of the checker's lib.metrics)."""
    d = np.abs(a - b)
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    return {
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "rel_l2": float(np.linalg.norm(a - b) / (nb + 1e-12)),
        "cosine": float(np.dot(a.reshape(-1), b.reshape(-1)) / (na * nb + 1e-12)),
    }


def f32(a):
    return np.asarray(a, dtype=np.float32).tolist()


def build_artifact(dtype="float32", kind="incremental_vs_full", corrupt_from=None,
                   noise=1e-7, hw_divergence=False, sample=None, prefix_len=None):
    """Build one synthetic m0_kv_consistency/v1 artifact.

    `prefix_len` is the LENGTH OF THE DECLARED PREFIX (len(meta.prefix_input_ids));
    `sample` is the list of ABSOLUTE positions captured. meta.prefix_input_ids
    stores the FULL declared prefix (all `prefix_len` ids), NOT a truncated
    16-id fragment: the checker derives the sampling range and required
    boundaries from this declared length, so a fragment that claims to have
    sampled position 511 is a false positive and must not pass.
    """
    if sample is None:
        sample = SAMPLE
    if prefix_len is None:
        prefix_len = N
    P = len(sample)
    x = np.array([(i * 7 + 3) % V_TOY for i in range(prefix_len)])
    fo, fk, fv, fl = full_forward(x, sample)
    io, ik, iv, il = incr_forward(x, sample, corrupt_from=corrupt_from)
    # small controlled noise on the incremental path (fp32 reassociation)
    if noise:
        g = np.random.default_rng(99)
        io = io + g.standard_normal(io.shape) * noise
        ik = ik + g.standard_normal(ik.shape) * noise
        iv = iv + g.standard_normal(iv.shape) * noise
        il = il + g.standard_normal(il.shape) * noise
    if hw_divergence:
        # exceed even the relaxed software_vs_hardware tolerance
        io = io + 0.5
    pairs = [
        {"name": "layer0.output", "kind": "hidden", "layer": 0,
         "shape": [P, D], "full": f32(fo), "incr": f32(io)},
        {"name": "layer0.k", "kind": "k", "layer": 0,
         "shape": [P, D], "full": f32(fk), "incr": f32(ik)},
        {"name": "layer0.v", "kind": "v", "layer": 0,
         "shape": [P, D], "full": f32(fv), "incr": f32(iv)},
        {"name": "logits", "kind": "logits", "layer": -1,
         "shape": [P, V_TOY], "full": f32(fl), "incr": f32(il)},
    ]
    # self_report + layer_errors summaries (computed standalone, to be reconciled)
    for pr in pairs:
        a = np.asarray(pr["full"]); b = np.asarray(pr["incr"])
        pr["self_report"] = summ(a, b)
    layer_errors = []
    for pr in pairs:
        a = np.asarray(pr["full"]); b = np.asarray(pr["incr"])
        s = summ(a, b)
        diffs = np.abs(a - b)
        pos_max = diffs.reshape(P, -1).max(axis=1)
        s["first_bad_position"] = None  # clean within tolerance
        s["worst_position"] = int(pos_max.argmax())
        layer_errors.append({"layer": pr["layer"], "name": pr["name"], **s})
    full_top1 = np.asarray(pairs[3]["full"]).argmax(axis=1).tolist()
    incr_top1 = np.asarray(pairs[3]["incr"]).argmax(axis=1).tolist()
    return {
        "schema": "m0_kv_consistency/v1",
        "meta": {"producer": "selftest-toy", "dtype": dtype,
                 "comparison_kind": kind, "prefix_name": "synthetic-prefix",
                 "prefix_input_ids": x.tolist(), "positions": list(sample),
                 "created_utc": "1970-01-01T00:00:00Z"},
        "pairs": pairs,
        "selection": {"full_top1": full_top1, "incr_top1": incr_top1,
                      "greedy_ids": incr_top1[:-1]},
        "layer_errors": layer_errors,
    }


def w(name, obj):
    json.dump(obj, open(os.path.join(OUT, name), "w"), ensure_ascii=False)
    return os.path.join(OUT, name)


# ---------------------------------------------------------------------------
# Consistency artifacts
# ---------------------------------------------------------------------------
clean = build_artifact()
w("clean.json", clean)
clean_hw = build_artifact(dtype="bfloat16", kind="software_vs_hardware")
w("clean_hw.json", clean_hw)
# C1 quality comparison (official float vs chosen numeric format): clean + divergent
c1 = build_artifact(dtype="float32", kind="official_vs_quant")
w("clean_c1.json", c1)
c1b = copy.deepcopy(c1)
c1b["selection"]["incr_top1"][2] = (c1b["selection"]["incr_top1"][2] + 1) % V_TOY
w("err_c1_top1.json", c1b)

# injected: KV cache corrupted from sample index 2 (absolute position 127)
w("err_kv_position.json", build_artifact(corrupt_from=2))

# injected: greedy top-1 divergence
c = copy.deepcopy(clean)
ft = c["selection"]["incr_top1"][3]
c["selection"]["incr_top1"][3] = (ft + 1) % V_TOY
w("err_top1_divergence.json", c)

# injected: self_report lies about max_abs
c = copy.deepcopy(clean)
c["pairs"][0]["self_report"]["max_abs"] = 0.99
w("err_self_report_tamper.json", c)

# injected: layer_errors summary stale / tampered
c = copy.deepcopy(clean)
c["layer_errors"][0]["max_abs"] = 0.77
c["layer_errors"][0]["worst_position"] = 0
w("err_layer_errors_tamper.json", c)

# injected: only scalars, no raw vectors (cannot be independently verified)
c = copy.deepcopy(clean)
for pr in c["pairs"]:
    pr.pop("full", None); pr.pop("incr", None)
w("err_scalars_only.json", c)

# injected: boundary positions not covered (255/511 missing)
c = copy.deepcopy(clean)
c["meta"]["positions"] = [0, 1, 127, 255, 300]
w("err_boundary_missing.json", c)

# injected: bf16 hardware divergence beyond relaxed tolerance
w("err_hw_exceeds.json", build_artifact(dtype="bfloat16",
                                        kind="software_vs_hardware", hw_divergence=True))

# injected: wrong schema
w("err_bad_schema.json", {"schema": "something/else", "meta": {}})

# ---------------------------------------------------------------------------
# M0-checks-repair regression negatives. Each of these used to PASS the KV
# checker vacuously; the repaired checker must reject all three. The clean
# artifact above already fills top-1 from the REAL logits argmax, so these
# negatives are pure mutations of that legal, real-top1 evidence.
# ---------------------------------------------------------------------------
# (1) EMPTY top-1: both lists [] -> old `full_top1 == incr_top1` passed.
c = copy.deepcopy(clean)
c["selection"]["full_top1"] = []
c["selection"]["incr_top1"] = []
w("err_empty_top1.json", c)

# (2) WRONG position labels: row-index / duplicate relabel instead of genuine
#     ABSOLUTE context positions; old boundary gate was skipped (max < 255) and
#     positions were never validated.
c = copy.deepcopy(clean)
c["meta"]["positions"] = [0, 1, 2, 2, 4]
w("err_position_labels.json", c)

# (3) top-1 CONTRADICTING RAW LOGITS: both lists set to the SAME fabricated
#     in-vocab id (3), which is NOT the argmax of any logits row. The old checker
#     only compared the two top-1 lists to each other, never to the logits.
c = copy.deepcopy(clean)
fake = 3  # true per-row argmax is [12,12,26,26,26]; 3 is in-vocab, never argmax
c["selection"]["full_top1"] = [fake] * len(SAMPLE)
c["selection"]["incr_top1"] = [fake] * len(SAMPLE)
c["selection"]["greedy_ids"] = [fake] * (len(SAMPLE) - 1)
w("err_fake_top1.json", c)

# ---------------------------------------------------------------------------
# M0 integration (role model) regressions. Sampling range and required
# boundaries are derived from len(meta.prefix_input_ids), NOT max(positions).
# ---------------------------------------------------------------------------
# FALSE POSITIVE #1 (used to exit 0): real 512-token artifact, five positions
# relabelled (equal length) to [0,1,2,3,4]. The old boundary gate self-certified
# via max(positions)=4 and skipped the 127/255/511 requirement. Prefix is full
# 512 ids, so ALL frozen boundaries are required -> must FAIL.
c = copy.deepcopy(clean)
c["meta"]["positions"] = [0, 1, 2, 3, 4]
w("err_relabel_positions.json", c)

# FALSE POSITIVE #2 (used to exit 0): keep all five real boundary positions
# [0,1,127,255,511] but truncate the declared prefix to 16 ids. The old checker
# never validated prefix_input_ids. New gate requires every position < the real
# prefix length -> must FAIL.
c = copy.deepcopy(clean)
c["meta"]["prefix_input_ids"] = c["meta"]["prefix_input_ids"][:16]
w("err_truncated_prefix.json", c)

# LEGAL SHORT REAL PREFIX (must PASS): declared prefix of 300 tokens, sampled
# positions [0,1,127,255]. 511 is OUT of the prefix and therefore NOT required;
# every sampled position is < 300. Real math is recomputed for the 4-row pairs.
w("clean_short_prefix.json",
  build_artifact(sample=[0, 1, 127, 255], prefix_len=300))

# ---------------------------------------------------------------------------
# Output arrays
# ---------------------------------------------------------------------------
reqs = json.load(open("checks/inputs/requests.json"))
bnd = json.load(open("checks/inputs/boundary_cases.json"))
all_reqs = reqs + bnd


def clean_outputs():
    arr = []
    for r in all_reqs:
        frozen = r["input_ids"]; limit = r["limit"]
        free = MAX_CTX - len(frozen)
        eff = max(0, min(limit, free))
        if eff == 0:
            oids = []
        elif r["name"] == "short-CN":
            oids = [1000, 1001, EOS]      # early stop by EOS (n < eff)
        else:
            oids = [(2000 + i) % V_REAL for i in range(eff)]  # run to eff, no EOS
        arr.append({"name": r["name"], "input_ids": frozen, "output_ids": oids})
    return arr


clean_out = clean_outputs()
w("clean_output.json", clean_out)
w("clean_output2.json", copy.deepcopy(clean_out))   # identical second run


def mutate(name, fn):
    c = copy.deepcopy(clean_out)
    fn(c)
    w(name + ".json", c)


def item(c, nm):
    return next(i for i in c if i.get("name") == nm)


mutate("err_wrong_echo", lambda c: item(c, "short-CN").__setitem__(
    "input_ids", item(c, "short-CN")["input_ids"][:-1] + [999]))
mutate("err_extra_name", lambda c: c.append(
    {"name": "ghost", "input_ids": [1, 2], "output_ids": [3]}))
mutate("err_missing_name", lambda c: c.remove(item(c, "short-EN")))
mutate("err_out_of_vocab", lambda c: item(c, "short-EN")["output_ids"].__setitem__(0, V_REAL + 5))
mutate("err_token_after_eos", lambda c: item(c, "short-CN").__setitem__(
    "output_ids", [1000, EOS, 1002]))
mutate("err_overflow_512", lambda c: item(c, "boundary-511").__setitem__(
    "output_ids", [10, 11, 12]))  # free=1, 3 tokens -> 514 total
mutate("err_exceeds_limit", lambda c: item(c, "short-EN").__setitem__(
    "output_ids", [(3000 + i) % V_REAL for i in range(20)]))  # short-EN limit=16
mutate("err_empty_generation", lambda c: item(c, "short-EN").__setitem__("output_ids", []))
mutate("err_early_stop_no_eos", lambda c: item(c, "short-CN").__setitem__(
    "output_ids", [1000, 1001]))  # n=2 < eff, last != eos
mutate("err_duplicate_name", lambda c: c.append(copy.deepcopy(item(c, "long-CN"))))
w("err_not_a_list.json", {"not": "an array"})
# nondeterminism: second run differs in one output_ids
nd = copy.deepcopy(clean_out)
item(nd, "long-EN")["output_ids"][0] = 777777
w("err_nondeterminism_output2.json", nd)

print("synthetic artifacts written to", OUT)
