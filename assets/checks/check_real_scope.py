#!/usr/bin/env python3
"""Check 6 (FULL acceptance only): the artifact must span THIS M0's REAL model scope.

`check_kv_consistency.py` intentionally stays lightweight so it can gate small
synthetic artifacts (the mutation selftest). That means it accepts a 4-pair,
32-wide-logits toy as a *consistent* artifact. FULL acceptance must additionally
prove the candidate is the REAL M0 model scope, not a toy:

  * FULL LENGTH   : meta.prefix_input_ids has exactly max_context (512) ids;
                    every id is an in-vocab int (existing input-array schema).
  * SPEC BOUNDARY : meta.positions covers ALL frozen required_boundary_positions
                    [0,1,127,255,511], each < max_context.
  * FULL VOCAB    : exactly one logits pair whose [P,D] width == vocab_size
                    (120818), with real raw rows of that width.
  * REAL LAYERS   : all num_hidden_layers (24) layers present, each with a hidden
                    pair (width hidden_size=1024), a k pair and a v pair (width
                    num_key_value_heads*head_dim=1024), all with real raw rows.
  * COVERAGE      : total pairs == num_hidden_layers*3 + 1 (== 73).
  * PROVENANCE    : meta.comparison_kind EXACTLY "incremental_vs_full" AND
                    meta.dtype EXACTLY "float32" (hard-judged, not reported).

Expected dimensions are read from the RAW config.json (data-driven, not
hard-coded) and cross-checked against the frozen thresholds. Numeric
consistency itself is checked INDEPENDENTLY by check_kv_consistency.py, but
its conclusion depends on meta.comparison_kind / meta.dtype: only
"incremental_vs_full" HARD-gates the continuous bounds ("official_vs_quant"/C1
only REPORTS them; "software_vs_hardware" relaxes them 2x), and only "float32"
uses the tight bounds (bfloat16/float16 are far looser). A real 73-pair
artifact relabelled to a non-gating kind or a looser dtype could carry a small
numeric tamper (e.g. +0.05 on layer23.k[511]) past that sub-gate and still
sign full_acceptance_status=passed. As the OFFICIAL FULL gate, this check
therefore HARD-JUDGES those two fields (M0-signoff-repair, role gate). Legal
OTHER comparison_kind values remain valid inputs to the independent generic KV
sub-gate for its original purpose; only this official gate is strict. Both are
required for FULL acceptance. Small synthetic artifacts and the mutation
selftest remain independently usable.

Usage:
  python3 checks/check_real_scope.py \
      --artifact <consistency_artifact.json> \
      --model /model --thresholds checks/thresholds.json \
      --result checks/results/real_scope_results.json
"""
from __future__ import annotations
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.common import (Verdict, PASSED, FAILED, BLOCKED, UNMEASURED, load_json,
                        existing, sha256_file)


def pair_raw_shape_ok(pr, P, W):
    """Declared [P,W] shape AND real raw full/incr rows of that width."""
    shape = pr.get("shape")
    if not (isinstance(shape, list) and len(shape) == 2
            and shape[0] == P and shape[1] == W):
        return False, f"shape={shape}, expected [{P},{W}]"
    for side in ("full", "incr"):
        arr = pr.get(side)
        if not (isinstance(arr, list) and len(arr) == P):
            return False, f"{side} has {len(arr) if isinstance(arr, list) else '?'} rows, expected {P}"
        for row in arr:
            if not (isinstance(row, list) and len(row) == W):
                return False, f"{side} row width != {W}"
    return True, f"[{P},{W}] raw rows verified"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--model", default=os.environ.get("HY_MODEL_DIR", "/model"))
    ap.add_argument("--thresholds", default="checks/thresholds.json")
    ap.add_argument("--result", default="checks/results/real_scope_results.json")
    args = ap.parse_args()

    v = Verdict("check_real_scope")
    if not existing(args.thresholds):
        v.add("thresholds", BLOCKED, f"missing {args.thresholds}")
        return v.emit(args.result)
    th = load_json(args.thresholds)

    cfg_path = os.path.join(args.model, "config.json")
    if not existing(cfg_path):
        v.add("config", BLOCKED, f"missing {cfg_path} (cannot read real model dims)")
        return v.emit(args.result)
    cfg = load_json(cfg_path)

    if not existing(args.artifact):
        v.add("artifact", UNMEASURED,
              f"real-scope artifact {args.artifact} absent; FULL acceptance "
              f"requires a real 24-layer, full-vocab 512-token artifact.")
        return v.emit(args.result, {"artifact_path": args.artifact})

    art = load_json(args.artifact)
    v.gate(isinstance(art, dict) and art.get("schema") == "m0_kv_consistency/v1",
           "schema", "m0_kv_consistency/v1",
           f"schema={art.get('schema')!r}" if isinstance(art, dict) else "artifact not an object")

    # ---- real dimensions from config.json, cross-checked with frozen thresholds
    L = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    nkv = int(cfg["num_key_value_heads"])
    hd = int(cfg.get("attention_head_dim",
                     cfg.get("head_dim", H // int(cfg["num_attention_heads"]))))
    KVW = nkv * hd
    V = int(cfg["vocab_size"])
    max_context = th["max_context"]
    th_V = th["vocab_size"]
    v.gate(V == th_V, "config_vocab_matches_frozen",
           f"config.vocab_size={V} == frozen thresholds.vocab_size={th_V}",
           f"config.vocab_size={V} != frozen thresholds.vocab_size={th_V}")

    meta = art.get("meta", {}) if isinstance(art, dict) else {}

    # ---- OFFICIAL FULL-acceptance provenance (M0-signoff-repair, role gate) --
    # FULL acceptance is signed by THIS gate. The numeric half is done by the
    # independent generic KV sub-gate (check_kv_consistency.py), whose
    # conclusion depends on meta.comparison_kind / meta.dtype:
    #   * only "incremental_vs_full" HARD-gates the continuous numeric bounds;
    #     "official_vs_quant" (C1) only REPORTS them (not gated), and
    #     "software_vs_hardware" applies a 2x relaxation;
    #   * only "float32" uses the tight fp32 bounds; bfloat16/float16 use far
    #     looser bounds.
    # So a real 73-pair artifact relabelled to "official_vs_quant" (or to a
    # looser dtype) with a small numeric tamper (e.g. +0.05 on layer23.k[511])
    # could pass the generic KV sub-gate and still sign
    # full_acceptance_status=passed. Bind the OFFICIAL gate to the one
    # (kind, dtype) whose numerics are actually hard-gated. These identity
    # fields are HARD-JUDGED here (not merely reported); legal OTHER
    # comparison_kind values remain valid INPUTS to the independent generic KV
    # sub-gate for its original purpose -- only this official gate is strict.
    OFFICIAL_KIND = "incremental_vs_full"
    OFFICIAL_DTYPE = "float32"
    obs_kind = meta.get("comparison_kind")
    obs_dtype = meta.get("dtype")
    v.gate(obs_kind == OFFICIAL_KIND, "official_comparison_kind",
           f"meta.comparison_kind == '{OFFICIAL_KIND}' (the fp32 "
           "incremental-vs-full artifact whose numeric bounds are HARD-gated "
           "by check_kv_consistency.py)",
           f"meta.comparison_kind={obs_kind!r} != '{OFFICIAL_KIND}': a "
           f"{'missing' if obs_kind is None else 'relabelled'} comparison_kind "
           "(e.g. official_vs_quant / software_vs_hardware) is NOT the official "
           "FULL-acceptance artifact; its numerics are only reported/relaxed "
           "by the generic KV sub-gate and cannot sign FULL acceptance here")
    v.gate(obs_dtype == OFFICIAL_DTYPE, "official_dtype",
           f"meta.dtype == '{OFFICIAL_DTYPE}' (official fp32 tolerance; tight "
           "bounds hard-gated by check_kv_consistency.py)",
           f"meta.dtype={obs_dtype!r} != '{OFFICIAL_DTYPE}': a "
           f"{'missing' if obs_dtype is None else 'relabelled'} dtype (e.g. "
           "bfloat16 / float16) applies looser numeric tolerance and cannot "
           "sign the official fp32 FULL acceptance here")

    positions = meta.get("positions", [])
    P = len(positions) if isinstance(positions, list) else None
    pairs = art.get("pairs", []) if isinstance(art, dict) else []
    if not isinstance(pairs, list):
        pairs = []

    # ---- FULL LENGTH: declared prefix spans the whole 512-token context ------
    prefix_ids = meta.get("prefix_input_ids")
    prefix_ok = (isinstance(prefix_ids, list) and len(prefix_ids) == max_context
                 and all(isinstance(x, int) and not isinstance(x, bool)
                         and 0 <= x < th_V for x in prefix_ids))
    v.gate(prefix_ok, "full_length_prefix",
           f"declared prefix_input_ids has the full {max_context} in-vocab ids",
           f"prefix_input_ids length "
           f"{len(prefix_ids) if isinstance(prefix_ids, list) else '?'} != "
           f"max_context={max_context}, or contains non-int/out-of-vocab ids "
           f"(a short/truncated prefix is NOT full M0 scope)")

    # ---- SPECIFIED BOUNDARIES: all frozen boundary positions, in-context -----
    required = th["required_boundary_positions"]
    pos_ok = (isinstance(positions, list) and P is not None and P > 0
              and all(isinstance(p, int) and not isinstance(p, bool)
                      and 0 <= p < max_context for p in positions))
    missing = [p for p in required if p not in positions] if pos_ok else list(required)
    v.gate(pos_ok and not missing, "boundary_positions_full_scope",
           f"positions cover ALL frozen boundaries {required}, each < {max_context}",
           f"invalid positions or missing required boundaries {missing}")

    # ---- FULL VOCAB logits ---------------------------------------------------
    logits_pairs = [pr for pr in pairs if isinstance(pr, dict)
                    and (pr.get("kind") == "logits" or pr.get("name") == "logits")]
    v.gate(len(logits_pairs) == 1, "single_logits_pair",
           "exactly 1 logits pair", f"found {len(logits_pairs)} logits pairs")
    if len(logits_pairs) == 1 and P is not None:
        ok, detail = pair_raw_shape_ok(logits_pairs[0], P, V)
        v.gate(ok, "full_vocab_logits",
               f"logits pair is [P,{V}] full-vocab with real raw rows ({detail})",
               f"logits pair is NOT full-vocab/real: {detail} "
               f"(a small-D toy logits tensor is out of real scope)")

    # ---- REAL per-layer hidden/K/V dims + coverage of ALL L layers ----------
    layer_issues = []
    for l in range(L):
        for kind, W in (("hidden", H), ("k", KVW), ("v", KVW)):
            matches = [pr for pr in pairs if isinstance(pr, dict)
                       and pr.get("layer") == l and pr.get("kind") == kind]
            if len(matches) != 1:
                layer_issues.append(f"L{l}.{kind}: {len(matches)} pairs (want exactly 1)")
                continue
            ok, detail = pair_raw_shape_ok(matches[0], P, W) if P is not None else (False, "P unknown")
            if not ok:
                layer_issues.append(f"L{l}.{kind}: {detail} (want real width {W})")
    v.gate(not layer_issues, "per_layer_hidden_kv_dims_coverage",
           f"all {L} layers have hidden(w={H})/k(w={KVW})/v(w={KVW}) pairs with real raw rows",
           "; ".join(layer_issues[:12]) + (f" ... (+{len(layer_issues)-12} more)"
                                           if len(layer_issues) > 12 else ""))

    # ---- COVERAGE: total pair count -----------------------------------------
    expected_pairs = L * 3 + 1
    v.gate(len(pairs) == expected_pairs, "pair_count_real_scope",
           f"{len(pairs)} pairs == {L}*3+1 ({expected_pairs}) real scope",
           f"{len(pairs)} pairs != expected {L}*3+1 ({expected_pairs}) "
           f"(toy / partial-layer artifact is out of real scope)")

    extra = {
        "artifact_path": args.artifact,
        "artifact_sha256": sha256_file(args.artifact),
        "expected": {"num_hidden_layers": L, "hidden_size": H,
                     "kv_width": KVW, "vocab_size": V,
                     "max_context": max_context,
                     "required_boundary_positions": required,
                     "expected_pairs": expected_pairs},
        "observed": {"n_pairs": len(pairs), "n_positions": P,
                     "prefix_len": len(prefix_ids) if isinstance(prefix_ids, list) else None,
                     "positions": positions,
                     "n_logits_pairs": len(logits_pairs),
                     "comparison_kind": obs_kind, "dtype": obs_dtype},
        "required_provenance": {"comparison_kind": OFFICIAL_KIND, "dtype": OFFICIAL_DTYPE},
        "scope_note": "FULL acceptance OFFICIAL gate: full 512-token prefix, all frozen "
                      "boundaries, full-vocab logits, all 24 layers' hidden/K/V with "
                      "real dims, AND meta.comparison_kind=='incremental_vs_full' + "
                      "meta.dtype=='float32' (hard-judged, so numeric tampering cannot "
                      "be relabelled onto a non-gating/looser comparison). Small "
                      "synthetic artifacts are intentionally rejected here but remain "
                      "valid inputs to check_kv_consistency.py and the mutation selftest "
                      "(which stay independently usable for legal OTHER comparison_kind).",
    }
    return v.emit(args.result, extra)


if __name__ == "__main__":
    sys.exit(main())
