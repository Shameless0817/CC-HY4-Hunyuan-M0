#!/usr/bin/env python3
"""Short regression: prove the OFFICIAL FULL-scope gate (check_real_scope.py)
hard-judges meta.comparison_kind / meta.dtype, item by item (M0-signoff-repair,
role gate). No model run, no full numeric recompute: it builds ONE minimal
REAL-SCOPE-SHAPED artifact (24 layers x hidden/k/v + 1 full-vocab logits =
73 pairs, full 512-token prefix, all frozen boundaries) with zero-valued rows,
then derives the field variants and gates each with check_real_scope.py.

Scope gate only checks STRUCTURE/shapes (numerics are check_kv_consistency.py's
job), so zero rows are enough to make every structural gate pass. That isolates
the two new provenance gates: for each negative, the ONLY failing gate must be
the expected one (structure stays intact), and the real positive example must
pass.

One extra case reproduces the exact reported loophole: relabel to
official_vs_quant and add +0.05 to layer23.k[511]. The independent generic KV
sub-gate (check_kv_consistency.py, UNCHANGED) still PASSES it for its original
C1 purpose (numeric reported-not-gated), while the OFFICIAL scope gate now
FAILS it -- so it can no longer sign full_acceptance_status=passed.

Usage (repo root):
  python3 checks/selftest/regression_official_gate.py \
      --result runs/M0-signoff-repair/official_gate_regression.json

Thresholds and original inputs are NOT modified.
"""
from __future__ import annotations
import argparse
import json
import hashlib
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SCOPE = os.path.join(ROOT, "checks", "check_real_scope.py")
KV = os.path.join(ROOT, "checks", "check_kv_consistency.py")
THR = os.path.join(ROOT, "checks", "thresholds.json")
CFG = os.path.join("/model", "config.json")
PY = sys.executable


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def real_dims():
    cfg = json.load(open(CFG))
    th = json.load(open(THR))
    L = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    hd = int(cfg.get("attention_head_dim", cfg.get("head_dim")))
    KVW = int(cfg["num_key_value_heads"]) * hd
    V = int(cfg["vocab_size"])
    return {"L": L, "H": H, "KVW": KVW, "V": V,
            "max_context": th["max_context"],
            "positions": list(th["required_boundary_positions"]),
            "th_vocab": th["vocab_size"]}


def build_base(d):
    """One real-scope-shaped artifact: correct (kind,dtype), zero rows."""
    P = len(d["positions"])
    V = d["V"]

    def rows(W):
        return [[0] * W for _ in range(P)], [[0] * W for _ in range(P)]

    pairs = []
    for l in range(d["L"]):
        for kind, W, nm in (("hidden", d["H"], f"layer{l}.output"),
                            ("k", d["KVW"], f"layer{l}.k"),
                            ("v", d["KVW"], f"layer{l}.v")):
            full, incr = rows(W)
            pairs.append({"name": nm, "kind": kind, "layer": l,
                          "shape": [P, W], "full": full, "incr": incr})
    full, incr = rows(V)
    pairs.append({"name": "logits", "kind": "logits", "layer": -1,
                  "shape": [P, V], "full": full, "incr": incr})

    prefix_ids = [(i * 7 + 3) % V for i in range(d["max_context"])]
    return {
        "schema": "m0_kv_consistency/v1",
        "meta": {
            "producer": "M0-signoff-repair gate regression (structural zeros)",
            "dtype": "float32",
            "comparison_kind": "incremental_vs_full",
            "prefix_input_ids": prefix_ids,
            "positions": list(d["positions"]),
        },
        "pairs": pairs,
        # zero logits -> per-row argmax is 0; teacher-forced top-1 = [0]*P
        "selection": {"full_top1": [0] * P, "incr_top1": [0] * P},
    }


def emit(base, path, kind="incremental_vs_full", dtype="float32",
         tamper_cell=None):
    """Shallow variant: mutate only meta identity (+ optionally one KV cell).
    Pairs are shared (immutable for these cases) unless tamper_cell is set."""
    meta = dict(base["meta"])
    if kind is None:
        meta.pop("comparison_kind", None)
    else:
        meta["comparison_kind"] = kind
    if dtype is None:
        meta.pop("dtype", None)
    else:
        meta["dtype"] = dtype
    pairs = base["pairs"]
    if tamper_cell is not None:
        pairs = list(pairs)
        idx = next(i for i, p in enumerate(pairs) if p["name"] == "layer23.k")
        pr = dict(pairs[idx])
        pr["incr"] = [row[:] for row in pr["incr"]]  # copy that pair's rows
        r, c = tamper_cell
        pr["incr"][r][c] = pr["incr"][r][c] + 0.05  # +0.05 on layer23.k[511]
        pairs[idx] = pr
    art = {"schema": base["schema"], "meta": meta, "pairs": pairs,
           "selection": base["selection"]}
    with open(path, "w") as f:
        json.dump(art, f, ensure_ascii=False, separators=(",", ":"))
    return path


def run_gate(artifact, result_path):
    cmd = [PY, SCOPE, "--artifact", artifact, "--model", "/model",
           "--thresholds", THR, "--result", result_path]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    try:
        v = json.loads(p.stdout)
    except Exception:
        v = None
    return p.returncode, v, p.stderr


def run_kv(artifact, result_path):
    cmd = [PY, KV, "--artifact", artifact, "--thresholds", THR,
           "--result", result_path]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    try:
        v = json.loads(p.stdout)
    except Exception:
        v = None
    return p.returncode, v, p.stderr


def failing_gates(v):
    return sorted(g["name"] for g in (v or {}).get("gates", [])
                  if g.get("status") in ("failed", "blocked"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result",
                    default=os.path.join(ROOT, "runs", "M0-signoff-repair",
                                         "official_gate_regression.json"))
    ap.add_argument("--tmp-dir", default=None)
    args = ap.parse_args()

    d = real_dims()
    base = build_base(d)
    tmp = args.tmp_dir or tempfile.mkdtemp(prefix="m0_official_gate_")
    os.makedirs(tmp, exist_ok=True)

    # (id, kind, dtype, tamper_cell, expected_scope_status, expected_only_failing_gate)
    cases = [
        ("official_positive",          "incremental_vs_full", "float32",   None,     "passed", None),
        ("missing_comparison_kind",    None,                  "float32",   None,     "failed", "official_comparison_kind"),
        ("wrong_comparison_kind",      "official_vs_quant",   "float32",   None,     "failed", "official_comparison_kind"),
        ("missing_dtype",              "incremental_vs_full", None,        None,     "failed", "official_dtype"),
        ("wrong_dtype",                "incremental_vs_full", "bfloat16",  None,     "failed", "official_dtype"),
        # exact loophole: relabel to C1 + tamper a KV cell; generic KV sub-gate
        # keeps its original purpose (passes), official gate must now fail it.
        ("loophole_relabelled_tampered", "official_vs_quant", "float32", (4, 511), "failed", "official_comparison_kind"),
    ]

    rows = []
    all_ok = True
    for cid, kind, dtype, tamper, exp_status, exp_gate in cases:
        art = os.path.join(tmp, cid + ".json")
        emit(base, art, kind=kind, dtype=dtype, tamper_cell=tamper)
        rc, v, err = run_gate(art, os.path.join(tmp, cid + ".scope.json"))
        got = (v or {}).get("status")
        fg = failing_gates(v)
        obs_kind = (v or {}).get("observed", {}).get("comparison_kind")
        obs_dtype = (v or {}).get("observed", {}).get("dtype")

        checks = []
        if got != exp_status:
            checks.append(f"scope status got={got!r} want={exp_status!r}")
        if exp_gate is not None and fg != [exp_gate]:
            # isolation: ONLY the expected new gate fails; structure stayed green
            checks.append(f"failing gates got={fg} want=[{exp_gate}]")
        if exp_status == "passed" and fg:
            checks.append(f"positive has failing gates {fg}")

        # extra: reproduce the loophole end-to-end on the generic KV sub-gate
        kv_status = None
        if cid == "loophole_relabelled_tampered":
            krc, kv, kerr = run_kv(art, os.path.join(tmp, cid + ".kv.json"))
            kv_status = (kv or {}).get("status")
            if kv_status != "passed":
                checks.append(f"generic KV sub-gate status got={kv_status!r} "
                              "want='passed' (original C1 purpose preserved)")

        ok = not checks
        all_ok &= ok
        rows.append({
            "id": cid, "kind": kind, "dtype": dtype,
            "tamper_cell": list(tamper) if tamper else None,
            "artifact": os.path.relpath(art, ROOT),
            "artifact_sha256": sha256(art),
            "expected_scope_status": exp_status, "scope_status": got,
            "scope_exit": rc, "failing_gates": fg,
            "observed_comparison_kind": obs_kind, "observed_dtype": obs_dtype,
            "generic_kv_subgate_status": kv_status,
            "verdict_ok": ok, "detail": checks,
        })
        print(f"{'OK ' if ok else 'XX '}{cid:32s} scope={str(got):8s} "
              f"failing={fg} kv={kv_status} {'; '.join(checks)}")

    summary = {
        "checker_under_test": "checks/check_real_scope.py (official FULL-scope gate)",
        "round": "M0-signoff-repair", "role": "gate",
        "note": "Zero rows satisfy the gate's structural/shape checks only; "
                "numerics belong to check_kv_consistency.py (unchanged). Each "
                "negative fails on exactly ONE new provenance gate; the real "
                "positive example passes. The loophole case shows the generic "
                "KV sub-gate still passes a tampered C1 artifact for its "
                "original purpose while the official gate now rejects it.",
        "real_dims_used": d,
        "thresholds_path": os.path.relpath(THR, ROOT),
        "config_path": CFG,
        "tmp_dir": tmp,
        "n_cases": len(rows),
        "n_pass": sum(1 for r in rows if r["verdict_ok"]),
        "all_ok": all_ok,
        "rows": rows,
        "reproduce": "python3 checks/selftest/regression_official_gate.py "
                     "--result runs/M0-signoff-repair/official_gate_regression.json",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.result)), exist_ok=True)
    with open(args.result, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n=== SUMMARY === cases={summary['n_cases']} "
          f"pass={summary['n_pass']} all_ok={all_ok}")
    print("result ->", args.result)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
