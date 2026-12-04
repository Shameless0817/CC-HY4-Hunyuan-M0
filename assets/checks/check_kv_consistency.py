#!/usr/bin/env python3
"""Check 3: KV / full-prefix consistency + layer tensor error verification.

Recomputes ALL error metrics from the raw paired vectors in the artifact (never
trusting the artifact's summary scalars), applies the FROZEN numeric thresholds,
locates the first out-of-tolerance tensor/position, enforces exact greedy top-1
agreement, checks boundary positions, and reconciles self_report / layer_errors
against the recomputed values.

Strict structural gates (M0-checks-repair) reject artifacts whose top-1 or
position labels are vacuous or fabricated -- the three cases that used to PASS:
  * meta.positions must be NON-EMPTY, genuine ABSOLUTE context positions
    (non-negative, strictly increasing ints within [0, max_context)) and must
    cover the required prefix/boundary positions;
  * every pair tensor must have exactly len(positions) rows and there must be
    exactly one logits pair;
  * selection.full_top1 / incr_top1 must be present, non-empty, one entry per
    position, each an in-vocab int, AND -- row by row -- the true argmax of the
    corresponding RAW full/incr logits. Two identical-but-fabricated top-1
    lists, or empty top-1 lists, no longer pass.
  * selection.greedy_ids is OPTIONAL: if present it must be a well-formed list
    of in-vocab token ids. Its CONTINUOUS (autoregressive) generation correctness
    is validated by the independent output-array check (check_output.py), NOT by
    this KV checker; teacher-forced top-1 and generation are not conflated.
The numeric conclusion is still drawn per the existing comparison_kind and its
frozen tolerance (2x relaxation for software_vs_hardware; reported-not-gated for
C1/official_vs_quant; top-1 exact / agreement as before).

Final boundary repair (M0 integration, role model):
  Sampling range and required-boundary coverage are determined by the REAL
  declared prefix length -- len(meta.prefix_input_ids) -- NOT by max(positions).
  Two measured false positives are closed:
    (a) a real 512-token artifact whose five positions were relabelled, with the
        same length, to [0,1,2,3,4]; and
    (b) an artifact keeping the full [0,1,127,255,511] positions but truncating
        meta.prefix_input_ids to 16.
  Rules now: meta.prefix_input_ids must be a well-formed, in-vocab, in-context
  id list (per the existing input-array schema); EVERY sampled position must be
  < the declared prefix length AND < max_context; and ALL frozen boundary
  positions (thresholds.required_boundary_positions) that fall WITHIN the
  declared prefix are required. A genuinely short real prefix (e.g. 300) only
  requires the boundaries that exist in it, [0,1,127,255] -- 511 is excluded.
  max(positions) is used only in informational detail strings, never to decide
  which boundaries are required.

Usage:
  python3 checks/check_kv_consistency.py \
      --artifact <consistency_artifact.json> \
      --thresholds checks/thresholds.json \
      --result checks/results/kv_consistency_results.json
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.common import (Verdict, PASSED, FAILED, BLOCKED, UNMEASURED, load_json,
                        existing, sha256_file)
from lib.metrics import tensor_metrics, within, close_reported

RELAX = 2.0  # software_vs_hardware relaxation factor on continuous bounds


def relaxed_tol(tol, comparison_kind):
    if comparison_kind == "software_vs_hardware":
        t = dict(tol)
        t["max_abs"] *= RELAX
        t["rel_l2"] *= RELAX
        return t
    return dict(tol)


def verify_top1_argmax(logits_pairs, ft, it, P, v):
    """Each teacher-forced top-1 must be the argmax of its OWN raw logits row.

    full_top1[p] == argmax(full_logits[p]); incr_top1[p] == argmax(incr_logits[p]).
    Checked row-by-row against the raw arrays (never a summary scalar, never
    against each other), so empty / identical-but-fabricated / contradictory
    top-1 lists cannot pass. Adds gate 'top1_matches_logits_argmax'; returns
    (ok, first-mismatch-summary). numpy argmax uses first-max (smallest index)
    tie-break, the same convention the producer uses to build top-1.
    """
    mism = []
    if len(logits_pairs) != 1:
        v.gate(False, "top1_matches_logits_argmax", "ok",
               f"cannot verify top-1: expected exactly 1 logits pair, "
               f"found {len(logits_pairs)}")
        return False, "no unique logits pair"
    lp = logits_pairs[0]
    try:
        F = np.asarray(lp["full"], dtype=np.float64)
        I = np.asarray(lp["incr"], dtype=np.float64)
        if F.ndim == 1:
            F = F.reshape(1, -1)
        if I.ndim == 1:
            I = I.reshape(1, -1)
    except Exception as e:
        v.gate(False, "top1_matches_logits_argmax", "ok",
               f"cannot verify top-1: logits arrays unreadable ({e})")
        return False, str(e)
    if (F.ndim != 2 or I.ndim != 2 or F.shape != I.shape or F.shape[1] < 1
            or P is None or F.shape[0] != P):
        v.gate(False, "top1_matches_logits_argmax", "ok",
               f"cannot verify top-1: logits shape full={tuple(F.shape)} "
               f"incr={tuple(I.shape)} P={P}")
        return False, "logits shape/row-count mismatch"
    fa = F.argmax(axis=1).tolist()   # argmax of full-prefix logits, per row
    ia = I.argmax(axis=1).tolist()   # argmax of incremental logits, per row
    if not isinstance(ft, list):
        mism.append("full_top1 missing/not a list")
    if not isinstance(it, list):
        mism.append("incr_top1 missing/not a list")
    for row in range(P):
        if isinstance(ft, list):
            got = ft[row] if row < len(ft) else None
            if got != fa[row]:
                mism.append(
                    f"full_top1[{row}]={got} != argmax(full_logits[{row}])={fa[row]}")
        if isinstance(it, list):
            got = it[row] if row < len(it) else None
            if got != ia[row]:
                mism.append(
                    f"incr_top1[{row}]={got} != argmax(incr_logits[{row}])={ia[row]}")
    v.gate(not mism, "top1_matches_logits_argmax",
           f"all {P} teacher-forced top-1 equal the true per-row argmax of "
           f"the raw full/incr logits (first-max tie-break)",
           "TOP-1 CONTRADICTS RAW LOGITS: " + "; ".join(mism[:8]))
    return not mism, "; ".join(mism[:8])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--thresholds", default="checks/thresholds.json")
    ap.add_argument("--result", default="checks/results/kv_consistency_results.json")
    args = ap.parse_args()

    v = Verdict("check_kv_consistency")
    if not existing(args.thresholds):
        v.add("thresholds", BLOCKED, f"missing {args.thresholds}")
        return v.emit(args.result)
    th = load_json(args.thresholds)

    if not existing(args.artifact):
        v.add("artifact", UNMEASURED,
              f"artifact {args.artifact} absent; real KV-consistency artifacts come "
              f"from the implementation checkout. Supply --artifact to gate them.")
        return v.emit(args.result, {"artifact_path": args.artifact})

    art = load_json(args.artifact)
    # ---- schema / meta gates -----------------------------------------------
    v.gate(art.get("schema") == "m0_kv_consistency/v1", "schema",
           "m0_kv_consistency/v1", f"schema={art.get('schema')!r}")
    meta = art.get("meta", {})
    dtype = meta.get("dtype")
    kind = meta.get("comparison_kind")
    v.gate(dtype in th["numeric"], "dtype_supported", f"dtype={dtype}",
           f"dtype={dtype!r} not in {list(th['numeric'])}")
    v.gate(kind in th["comparison_kind_gate"], "comparison_kind_supported",
           f"kind={kind}", f"kind={kind!r} unsupported")
    if dtype not in th["numeric"] or kind not in th["comparison_kind_gate"]:
        return v.emit(args.result)

    tol = relaxed_tol(th["numeric"][dtype], kind)
    require_top1 = th["require_top1_exact"]
    is_c1 = (kind == "official_vs_quant")
    rtol = th["reporting_tolerance"]["rel"]
    atol = th["reporting_tolerance"]["abs"]
    positions = meta.get("positions", [])
    pairs = art.get("pairs", [])
    v.gate(isinstance(pairs, list) and len(pairs) > 0, "pairs_present",
           f"{len(pairs) if isinstance(pairs, list) else 0} pair tensors",
           "no pair tensors")
    if not isinstance(pairs, list):
        pairs = []

    max_context = th["max_context"]
    vocab = th["vocab_size"]
    P = len(positions) if isinstance(positions, list) else None
    logits_pairs = [pr for pr in pairs
                    if isinstance(pr, dict)
                    and (pr.get("kind") == "logits" or pr.get("name") == "logits")]

    # ---- declared prefix (meta.prefix_input_ids): schema + REAL length ------
    # The sampling range and the required-boundary set are determined by the
    # REAL declared prefix length, NOT by max(positions). This closes two
    # measured false positives: a real 512-token artifact whose five positions
    # were relabelled (same length) to [0,1,2,3,4]; and an artifact keeping
    # [0,1,127,255,511] while truncating prefix_input_ids to 16.
    prefix_ids = meta.get("prefix_input_ids")
    prefix_ok = (isinstance(prefix_ids, list) and 1 <= len(prefix_ids) <= max_context
                 and all(isinstance(x, int) and not isinstance(x, bool)
                         and 0 <= x < vocab for x in prefix_ids))
    v.gate(prefix_ok, "prefix_input_ids_schema",
           f"declared prefix_input_ids: {len(prefix_ids) if isinstance(prefix_ids, list) else '?'} "
           f"in-vocab int token ids, length in [1,{max_context}] (per input-array schema)",
           "prefix_input_ids missing / empty / longer than max_context, or contains "
           "a non-int / bool / out-of-[0,vocab_size) id -> real prefix length "
           "cannot be established (sampling range not self-certifiable)")
    prefix_len = len(prefix_ids) if prefix_ok else None

    # ---- positions: NON-EMPTY, genuine ABSOLUTE context positions -----------
    pos_ok = isinstance(positions, list) and len(positions) > 0
    pos_reasons = []
    if not pos_ok:
        pos_reasons.append("positions missing/empty (no absolute positions sampled)")
    else:
        all_ints = all(isinstance(p, int) and not isinstance(p, bool)
                       for p in positions)
        if not all_ints:
            pos_reasons.append("positions contains a non-int/bool label "
                               "(must be absolute integer context positions)")
        else:
            for i, p in enumerate(positions):
                if p < 0 or p >= max_context:
                    pos_reasons.append(
                        f"positions[{i}]={p} outside [0,{max_context}) context bound")
            if any(positions[i] >= positions[i + 1]
                   for i in range(len(positions) - 1)):
                pos_reasons.append(
                    "positions not strictly increasing (duplicate / out-of-order / "
                    "row-index relabel); absolute positions must be unique & ordered")
    pos_max_str = (str(max(positions)) if pos_ok and all(
        isinstance(p, int) and not isinstance(p, bool) for p in positions) else "n/a")
    v.gate(pos_ok and not pos_reasons, "positions_absolute",
           f"{len(positions) if pos_ok else 0} absolute positions, max={pos_max_str}",
           "; ".join(pos_reasons) if pos_reasons else "invalid positions")

    # ---- EVERY sampled position must live INSIDE the declared prefix --------
    # p < real prefix length AND p < max_context. Determined by the declared
    # prefix_input_ids length, never by max(positions). Catches the truncated-
    # prefix false positive (16-id prefix kept with positions 127/255/511).
    within_reasons = []
    if prefix_len is None:
        within_reasons.append("declared prefix length unknown (invalid prefix_input_ids)")
    elif not (pos_ok and all(isinstance(p, int) and not isinstance(p, bool)
                             for p in positions)):
        within_reasons.append("positions are not valid absolute ints")
    else:
        for i, p in enumerate(positions):
            if p >= prefix_len or p >= max_context:
                within_reasons.append(
                    f"positions[{i}]={p} >= real prefix length {prefix_len} "
                    f"(or >= {max_context}); every sampled position must be "
                    f"< prefix_input_ids length AND < max_context")
    v.gate(not within_reasons, "positions_within_declared_prefix",
           f"all {len(positions) if pos_ok else 0} sampled positions < real prefix "
           f"length {prefix_len} and < {max_context}",
           "; ".join(within_reasons))

    # ---- one logits pair; every pair has exactly P rows ----------------------
    v.gate(len(logits_pairs) == 1, "logits_pair_present",
           "exactly 1 logits pair for top-1 verification",
           f"expected exactly 1 logits pair, found {len(logits_pairs)}")
    row_reasons = []
    for pr in pairs:
        if not isinstance(pr, dict):
            row_reasons.append("pair is not an object")
            continue
        shape = pr.get("shape")
        s0 = shape[0] if isinstance(shape, list) and len(shape) > 0 else None
        s1 = shape[1] if isinstance(shape, list) and len(shape) > 1 else None
        nf = len(pr["full"]) if isinstance(pr.get("full"), list) else None
        ni = len(pr["incr"]) if isinstance(pr.get("incr"), list) else None
        shape_ok = (isinstance(shape, list) and len(shape) == 2
                    and P is not None and s0 == P
                    and isinstance(s1, int) and not isinstance(s1, bool) and s1 >= 1)
        if not (shape_ok and nf == P and ni == P):
            row_reasons.append(
                f"{pr.get('name')}: shape={shape} rows(full/incr)={nf}/{ni}, "
                f"expected P={P}")
    v.gate(not row_reasons, "pair_row_counts",
           f"all {len(pairs)} pairs have P={P} rows (shape[0] == len(positions))",
           "; ".join(row_reasons))

    recomputed = {}   # (layer,name) -> metrics dict
    first_bad_tensor = None
    first_bad_pos = None
    worst_tensor = None
    worst_pos = None
    worst_abs = -1.0

    # ---- per-pair recompute + numeric gate ---------------------------------
    for idx, pr in enumerate(pairs):
        if not isinstance(pr, dict):
            v.gate(False, f"pair_recompute[pair{idx}]", "ok", "pair is not an object")
            continue
        label = pr.get("name", f"pair{idx}")
        layer = pr.get("layer", -1)
        shape = pr.get("shape")
        key = (layer, label)
        try:
            m = tensor_metrics(pr["full"], pr["incr"], shape, tol["max_abs"])
        except Exception as e:
            v.gate(False, f"pair_recompute[{label}]", "ok", f"recompute error: {e}")
            continue
        recomputed[key] = m
        ok, reasons = within(m, tol)
        if is_c1:
            # C1: continuous bounds are reported, not hard-gated
            v.add(f"numeric_c1_report[{label}]", PASSED,
                  "; ".join(reasons) if reasons else "within fp32 bounds (reported)")
        else:
            v.gate(ok, f"numeric[{label}]",
                   f"max_abs={m['max_abs']:.3e} rel_l2={m['rel_l2']:.3e} cos={m['cosine']:.6f}",
                   f"OUT OF TOL: {'; '.join(reasons)} | first_bad_position="
                   f"{m['first_bad_position']} worst_position={m['worst_position']}")
        # track first out-of-tol tensor/position and worst
        if not ok and first_bad_tensor is None:
            first_bad_tensor = label
            first_bad_pos = m["first_bad_position"]
        if m["worst_position_max_abs"] > worst_abs:
            worst_abs = m["worst_position_max_abs"]
            worst_tensor = label
            worst_pos = m["worst_position"]

        # ---- reconcile self_report -----------------------------------------
        sr = pr.get("self_report")
        if sr is not None:
            sr_ok = True; sr_detail = []
            for field in ("max_abs", "mean_abs", "rel_l2", "cosine"):
                if field in sr:
                    match = close_reported(m[field], sr[field], rtol, atol)
                    sr_ok &= match
                    sr_detail.append(f"{field}: recomputed={m[field]:.6e} "
                                     f"reported={sr[field]:.6e} {'ok' if match else 'STALE/TAMPERED'}")
            v.gate(sr_ok, f"self_report_reconcile[{label}]", "; ".join(sr_detail),
                   "; ".join(sr_detail))

    # ---- greedy / top-1: truthfulness + exact agreement ---------------------
    sel = art.get("selection", {}) or {}
    ft = sel.get("full_top1"); it = sel.get("incr_top1"); gi = sel.get("greedy_ids")
    top1_argmax_ok = None
    if require_top1:
        # (1) present, NON-EMPTY, exactly one entry per sampled position
        have = isinstance(ft, list) and isinstance(it, list)
        v.gate(have, "selection_present", "full_top1 & incr_top1 present",
               "full_top1/incr_top1 missing")
        cnt_ok = (have and len(ft) > 0 and len(it) > 0
                  and P is not None and len(ft) == P and len(it) == P)
        v.gate(cnt_ok, "top1_counts",
               f"full_top1/incr_top1 each have P={P} entries (one per position)",
               f"top-1 lists empty or length != positions: "
               f"len(full_top1)={len(ft) if isinstance(ft, list) else ft}, "
               f"len(incr_top1)={len(it) if isinstance(it, list) else it}, P={P}")

        # (2) range: every id is an int in [0, vocab_size)
        def _ids_in_vocab(lst):
            return isinstance(lst, list) and all(
                isinstance(x, int) and not isinstance(x, bool) and 0 <= x < vocab
                for x in lst)
        v.gate(_ids_in_vocab(ft) and _ids_in_vocab(it), "top1_range",
               f"all top-1 ids are ints in [0,{vocab})",
               "a top-1 id is non-int / out of [0, vocab_size)")

        # (3) TRUTHFULNESS: teacher-forced top-1 must be the argmax of its OWN
        #     raw logits row, checked row-by-row. Rejects empty and fabricated
        #     (identical-but-wrong) top-1 lists that used to pass.
        top1_argmax_ok, _ = verify_top1_argmax(logits_pairs, ft, it, P, v)

        # (4) CONCLUSION per the existing comparison kind & frozen tolerance.
        if have and cnt_ok:
            if is_c1:
                frac = sum(1 for a, b in zip(ft, it) if a == b) / max(1, len(ft))
                v.gate(frac >= th["comparison_kind_gate"]["top1_agreement_min"],
                       "top1_agreement_c1", f"agreement={frac:.4f}",
                       f"agreement={frac:.4f} < "
                       f"{th['comparison_kind_gate']['top1_agreement_min']}")
            else:
                v.gate(ft == it, "top1_exact",
                       f"full_top1 == incr_top1 ({len(ft)} positions)",
                       f"TOP-1 DIVERGENCE: full={ft} incr={it}")

    # greedy_ids is OPTIONAL. Clear semantics: emitted/generated token ids from
    # the incremental path. Continuous (autoregressive) generation correctness is
    # validated INDEPENDENTLY by check_output.py against the request/output
    # contract; this KV checker must NOT conflate teacher-forced top-1 (argmax at
    # each frozen-prefix position) with a generation trace. If present we only
    # require a well-formed in-vocab token-id list; if absent report as optional.
    if gi is None:
        v.add("greedy_ids", UNMEASURED,
              "greedy_ids absent; continuous generation is gated by "
              "check_output.py, not by the KV-consistency checker",
              optional=True)
    else:
        gi_ok = (isinstance(gi, list) and all(
            isinstance(x, int) and not isinstance(x, bool) and 0 <= x < vocab
            for x in gi))
        v.gate(gi_ok, "greedy_ids_wellformed",
               f"greedy_ids: {len(gi) if isinstance(gi, list) else '?'} in-vocab "
               f"int token ids (generation correctness -> check_output.py)",
               "greedy_ids is not a list of in-vocab int token ids")

    # ---- boundary positions: required set from the REAL prefix length ------
    # ALL frozen boundary positions that fall WITHIN the declared prefix are
    # required. The set is derived from len(prefix_input_ids), NEVER from
    # max(positions): the old `reached = max(pos_list)` self-certification let a
    # real 512-token artifact pass after its five positions were relabelled to
    # [0,1,2,3,4]. A genuinely short real prefix (e.g. 300) requires only the
    # boundaries that exist in it, [0,1,127,255] -- 511 is excluded because it
    # is >= the declared prefix length.
    required = th["required_boundary_positions"]
    pos_list = positions if isinstance(positions, list) else []
    if prefix_len is not None and pos_list and all(
            isinstance(p, int) and not isinstance(p, bool) for p in pos_list):
        required_here = [p for p in required if p < prefix_len and p < max_context]
        missing = [p for p in required_here if p not in pos_list]
        v.gate(not missing, "boundary_positions_covered",
               f"declared prefix length {prefix_len}: positions cover ALL "
               f"required boundaries {required_here} that fall within the prefix",
               f"declared prefix length {prefix_len}: missing required boundary "
               f"positions {missing} from {pos_list} "
               f"(all boundaries within prefix = {required_here}); coverage is "
               f"derived from len(prefix_input_ids), not max(positions)")
    else:
        v.gate(False, "boundary_positions_covered", "ok",
               "no valid declared prefix length / absolute positions to check "
               "boundary coverage against")

    # ---- reconcile layer_errors -------------------------------------------
    le = art.get("layer_errors", [])
    if le:
        le_ok = True; le_detail = []
        for e in le:
            key = (e.get("layer", -1), e.get("name"))
            m = recomputed.get(key)
            if m is None:
                le_detail.append(f"{key}: no matching pair (cannot reconcile)")
                le_ok = False
                continue
            for field in ("max_abs", "mean_abs", "rel_l2", "cosine"):
                if field in e:
                    match = close_reported(m[field], e[field], rtol, atol)
                    le_ok &= match
                    le_detail.append(f"{key}.{field}:{'ok' if match else 'STALE/TAMPERED'}")
            if "first_bad_position" in e and e["first_bad_position"] != m["first_bad_position"]:
                le_ok = False
                le_detail.append(f"{key}.first_bad_position: reported={e['first_bad_position']} "
                                 f"recomputed={m['first_bad_position']} MISMATCH")
            if "worst_position" in e and e["worst_position"] != m["worst_position"]:
                le_ok = False
                le_detail.append(f"{key}.worst_position: reported={e['worst_position']} "
                                 f"recomputed={m['worst_position']} MISMATCH")
        v.gate(le_ok, "layer_errors_reconcile", "; ".join(le_detail) if le_detail else "reconciled",
               "; ".join(le_detail))

    # per-position indices are ROW indices into meta.positions; map to absolute
    # positions so the reviewer sees the real context position of the divergence.
    def abs_pos(idx):
        if idx is None or not positions or not (0 <= idx < len(positions)):
            return None
        return positions[idx]

    extra = {
        "artifact_path": args.artifact,
        "artifact_sha256": sha256_file(args.artifact),
        "dtype": dtype, "comparison_kind": kind,
        "numeric_tolerance_used": tol,
        "n_pairs": len(pairs),
        "n_positions": P,
        "declared_prefix_len": prefix_len,
        "required_boundaries_within_prefix": (
            [p for p in th["required_boundary_positions"]
             if prefix_len is not None and p < prefix_len and p < max_context]
            if prefix_len is not None else None),
        "vocab_size": vocab,
        "max_context": max_context,
        "top1_argmax_verified": top1_argmax_ok,
        "meta_positions": positions,
        "first_bad_tensor": first_bad_tensor,
        "first_bad_position_rowidx": first_bad_pos,
        "first_bad_absolute_position": abs_pos(first_bad_pos),
        "first_bad_position": first_bad_pos,  # kept for selftest assertions (row index)
        "worst_tensor": worst_tensor,
        "worst_position_rowidx": worst_pos,
        "worst_absolute_position": abs_pos(worst_pos),
        "worst_position": worst_pos,
        "worst_max_abs": worst_abs if worst_abs >= 0 else None,
        "position_index_note": "first_bad_position/worst_position are ROW indices into "
                               "meta.positions; absolute context position = "
                               "meta.positions[idx] (also reported as *_absolute_position)",
        "selection_note": "meta.positions = ABSOLUTE context positions (0-based into the "
                          "512-token context), not row labels; full_top1/incr_top1 are "
                          "teacher-forced and verified row-by-row against the raw "
                          "full/incr logits argmax. greedy_ids is OPTIONAL emitted token "
                          "ids; continuous/autoregressive generation correctness is gated "
                          "INDEPENDENTLY by check_output.py (not conflated with top-1).",
        "error_method": "max_abs/mean_abs/rel_l2/cosine/argmax recomputed from raw pairs "
                        "(see results/thresholds_freeze.md)",
    }
    return v.emit(args.result, extra)


if __name__ == "__main__":
    sys.exit(main())
