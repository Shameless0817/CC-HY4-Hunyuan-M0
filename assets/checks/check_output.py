#!/usr/bin/env python3
"""Check 2: validate a candidate OUTPUT array against the frozen inputs.

Data-driven: never special-cases request names (anti-question-branching). Enforces
schema, echo integrity, id ranges, limit/EOS/512-boundary semantics, and optional
cross-run determinism.

Usage:
  python3 checks/check_output.py \
      --requests checks/inputs/requests.json \
      --output   <candidate_output_array.json> \
      [--output2 <second_run.json>] \
      [--also-requests checks/inputs/boundary_cases.json] \
      --result checks/results/output_results.json
"""
from __future__ import annotations
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.common import (Verdict, PASSED, FAILED, BLOCKED, UNMEASURED, load_json,
                        dump_json, existing, sha256_file, THRESHOLDS)


def by_name(arr):
    d = {}
    for it in arr:
        d.setdefault(it.get("name"), []).append(it)
    return d


def validate_one(v, name, item, req, V, max_ctx, eos, tag):
    """All per-request gates; returns output_ids list or None."""
    # schema
    need = {"name", "input_ids", "output_ids"}
    missing = need - set(item.keys())
    v.gate(not missing, f"schema[{tag}{name}]", "keys ok", f"missing {sorted(missing)}")
    if missing:
        return None
    frozen = req["input_ids"]
    limit = req["limit"]
    eos_id = req.get("eos", eos)
    iids = item["input_ids"]
    oids = item["output_ids"]

    # echo integrity
    v.gate(isinstance(iids, list) and iids == frozen,
           f"echo_integrity[{tag}{name}]", "input_ids echo matches frozen",
           "input_ids echo DIFFERS from frozen (tamper / wrong request)")

    # type/range
    def ints_in_range(x):
        return isinstance(x, list) and all(isinstance(t, int) and 0 <= t < V for t in x)
    v.gate(ints_in_range(iids), f"input_ids_typed[{tag}{name}]", "ok",
           "input_ids not list[int] in [0,vocab)")
    v.gate(ints_in_range(oids), f"output_ids_typed[{tag}{name}]", "ok",
           "output_ids not list[int] in [0,vocab)")

    # length vs limit + context boundary
    free = max_ctx - len(frozen)
    eff_limit = max(0, min(limit, free))
    n = len(oids) if isinstance(oids, list) else -1
    v.gate(0 <= n <= eff_limit, f"length_limit[{tag}{name}]",
           f"n={n} eff_limit={eff_limit} (limit={limit}, free={free})",
           f"n={n} exceeds eff_limit={eff_limit} (limit={limit}, free={free}) or negative")
    v.gate(len(frozen) + n <= max_ctx, f"context_boundary[{tag}{name}]",
           f"total={len(frozen)+n} <= {max_ctx}",
           f"total={len(frozen)+n} > {max_ctx} (512-position OVERFLOW)")

    # boundary behaviour: no room -> empty output
    if free <= 0:
        v.gate(n == 0, f"boundary_stop[{tag}{name}]",
               "input fills context -> output empty (documented boundary behaviour)",
               f"input_len={len(frozen)}>=512 but produced {n} tokens")
    else:
        v.gate(n >= 1, f"nonempty_generation[{tag}{name}]", f"produced {n} tokens",
               f"produced {n} tokens though {free} positions free (premature empty)")

    # EOS semantics
    if isinstance(oids, list) and oids:
        eos_positions = [i for i, t in enumerate(oids) if t == eos_id]
        if eos_positions:
            v.gate(eos_positions == [n - 1], f"eos_is_last[{tag}{name}]",
                   "eos appears only as final token",
                   f"eos at {eos_positions} but last index is {n-1} (tokens AFTER eos)")
        # if stopped early (fewer than eff_limit) the last token must be eos
        if n < eff_limit:
            v.gate(oids[-1] == eos_id, f"early_stop_reason[{tag}{name}]",
                   "stopped early with EOS at end",
                   f"stopped at n={n}<eff_limit={eff_limit} but last token != eos (unexplained early stop)")
    return oids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default="checks/inputs/requests.json")
    ap.add_argument("--also-requests", default=None,
                     help="extra input array (e.g. boundary_cases.json) checked too")
    ap.add_argument("--output", required=True)
    ap.add_argument("--output2", default=None)
    ap.add_argument("--thresholds", default=THRESHOLDS)
    ap.add_argument("--result", default="checks/results/output_results.json")
    args = ap.parse_args()

    v = Verdict("check_output")
    th = load_json(args.thresholds)
    V = th["vocab_size"]; max_ctx = th["max_context"]; eos = th["eos_token_id"]

    # dependency gates
    for label, p in (("requests", args.requests), ("thresholds", args.thresholds)):
        if not existing(p):
            v.add(label, BLOCKED, f"missing {p}")
    if any(g["status"] == BLOCKED for g in v.gates):
        return v.emit(args.result)

    reqs = load_json(args.requests)
    if args.also_requests:
        if not existing(args.also_requests):
            v.add("also_requests", BLOCKED, f"missing {args.also_requests}")
        else:
            reqs = reqs + load_json(args.also_requests)
    req_map = {r["name"]: r for r in reqs}

    # candidate output present?  If not -> unmeasured (real reference is in another
    # checkout; this is NOT a failure of the checker).
    if not existing(args.output):
        v.add("output_file", UNMEASURED,
              f"candidate output {args.output} absent; real reference artifacts are "
              f"produced in a separate checkout. Supply --output to gate them.")
        return v.emit(args.result, {"output_path": args.output})

    out = load_json(args.output)
    v.gate(isinstance(out, list), "output_is_array", "top-level list",
           f"top-level is {type(out).__name__}, expected list")
    if not isinstance(out, list):
        return v.emit(args.result)

    omap = by_name(out)
    # name set equality, no duplicates
    onames = set(omap); rnames = set(req_map)
    v.gate(onames == rnames, "name_set", f"names match ({len(rnames)})",
           f"missing={sorted(rnames-onames)} extra={sorted(onames-rnames)}")
    dups = [n for n, lst in omap.items() if len(lst) != 1]
    v.gate(not dups, "no_duplicate_names", "no duplicates", f"duplicates: {dups}")

    # per item
    for name in sorted(rnames & onames):
        if len(omap[name]) != 1:
            continue
        validate_one(v, name, omap[name][0], req_map[name], V, max_ctx, eos, "")

    # cross-run determinism (catches nondeterminism / per-question cached answers)
    if args.output2:
        if not existing(args.output2):
            v.add("output2", BLOCKED, f"missing {args.output2}")
        else:
            out2 = load_json(args.output2)
            o2map = by_name(out2) if isinstance(out2, list) else {}
            det_ok = True; det_detail = []
            for name in sorted(rnames):
                a = omap.get(name, [{}])[0].get("output_ids")
                b = o2map.get(name, [{}])[0].get("output_ids")
                same = (a is not None and a == b)
                det_ok &= same
                det_detail.append(f"{name}:{'same' if same else 'DIFFERENT'}")
            v.gate(det_ok, "cross_run_determinism", "; ".join(det_detail),
                   "; ".join(det_detail))
    else:
        v.add("cross_run_determinism", UNMEASURED,
              "no --output2 supplied; determinism across two runs not measured "
              "(optional gate, supply a second run to close it)", optional=True)

    extra = {
        "output_path": args.output,
        "output_sha256": sha256_file(args.output) if existing(args.output) else None,
        "requests_path": args.requests,
        "also_requests": args.also_requests,
        "vocab_size": V, "max_context": max_ctx, "eos": eos,
        "greedy_params_note": "do_sample=false, num_beams=1, stop on eos/limit/512-boundary",
    }
    return v.emit(args.result, extra)


if __name__ == "__main__":
    sys.exit(main())
