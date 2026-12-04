#!/usr/bin/env python3
"""Mutation-test harness: prove the checkers are NON-VACUOUS.

Runs each checker against synthetic artifacts produced by gen_synthetic.py and
asserts the verdict:
  * clean artifacts          -> passed (exit 0)
  * deliberately injected errors -> failed (exit 1)
  * absent artifact          -> unmeasured (exit 3)
  * absent dependency        -> blocked (exit 2)

If the checker accepted an injected error, or rejected a clean artifact, this
harness FAILS. That is the proof that the checker can actually detect the kinds of
errors the M0 review cares about (tamper, KV divergence, top-1 flip, boundary
overflow, bad EOS, nondeterminism).

Usage (repo root):  python3 checks/selftest/run_selftest.py
"""
from __future__ import annotations
import json, os, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ART = "checks/selftest/artifacts"
TMP = "/tmp/hy_selftest_results"
os.makedirs(TMP, exist_ok=True)

EXIT = {"passed": 0, "failed": 1, "blocked": 2, "unmeasured": 3}
PY = sys.executable
KV = "checks/check_kv_consistency.py"
OUT = "checks/check_output.py"
TPL = "checks/check_input_template.py"
THR = "checks/thresholds.json"
REQ = "checks/inputs/requests.json"
BND = "checks/inputs/boundary_cases.json"


SCOPE = "checks/check_real_scope.py"


def kv(artifact, thresholds=THR):
    return [PY, KV, "--artifact", artifact, "--thresholds", thresholds,
            "--result", os.path.join(TMP, "kv_" + os.path.basename(artifact) + ".json")]


def scope(artifact, model="/model"):
    return [PY, SCOPE, "--artifact", artifact, "--model", model,
            "--thresholds", THR,
            "--result", os.path.join(TMP, "scope_" + os.path.basename(artifact) + ".json")]


def out(output, output2=None, also=BND, requests=REQ):
    cmd = [PY, OUT, "--requests", requests, "--output", output]
    if also:
        cmd += ["--also-requests", also]
    if output2:
        cmd += ["--output2", output2]
    cmd += ["--result", os.path.join(TMP, "out_" + os.path.basename(output) + ".json")]
    return cmd


def tpl(requests, result_name="tpl.json"):
    return [PY, TPL, "--requests", requests, "--result", os.path.join(TMP, result_name)]


def A(name):
    return os.path.join(ART, name)


CASES = []
def case(cid, cmd, expected, assertions=None):
    CASES.append({"id": cid, "cmd": cmd, "expected": expected,
                  "assertions": assertions or {}})

# ---- KV / full-prefix consistency ------------------------------------------
case("kv_clean",            kv(A("clean.json")), "passed")
case("kv_clean_hw",         kv(A("clean_hw.json")), "passed")
case("kv_clean_c1",         kv(A("clean_c1.json")), "passed")
case("kv_err_kv_position",  kv(A("err_kv_position.json")), "failed",
     {"first_bad_position": 2, "first_bad_tensor": "layer0.output",
      "first_bad_absolute_position": 127})
case("kv_err_top1",         kv(A("err_top1_divergence.json")), "failed")
case("kv_err_c1_top1",      kv(A("err_c1_top1.json")), "failed")
case("kv_err_self_report",  kv(A("err_self_report_tamper.json")), "failed")
case("kv_err_layer_errors", kv(A("err_layer_errors_tamper.json")), "failed")
case("kv_err_scalars_only", kv(A("err_scalars_only.json")), "failed")
case("kv_err_boundary",     kv(A("err_boundary_missing.json")), "failed")
case("kv_err_hw_exceeds",   kv(A("err_hw_exceeds.json")), "failed")
case("kv_err_bad_schema",   kv(A("err_bad_schema.json")), "failed")
# M0-checks-repair regressions (used to pass vacuously -> must now fail)
case("kv_err_empty_top1",      kv(A("err_empty_top1.json")), "failed")
case("kv_err_position_labels", kv(A("err_position_labels.json")), "failed")
case("kv_err_fake_top1",       kv(A("err_fake_top1.json")), "failed")
# M0 integration regressions: two measured false positives (must now fail) and
# one legal short real prefix (must pass). Coverage/sampling derived from the
# declared prefix_input_ids length, not from max(positions).
case("kv_err_relabel_positions", kv(A("err_relabel_positions.json")), "failed",
     {"declared_prefix_len": 512})
case("kv_err_truncated_prefix",  kv(A("err_truncated_prefix.json")), "failed")
case("kv_clean_short_prefix",    kv(A("clean_short_prefix.json")), "passed",
     {"declared_prefix_len": 300,
      "required_boundaries_within_prefix": [0, 1, 127, 255]})
case("kv_missing_artifact", kv(A("does_not_exist.json")), "unmeasured")
case("kv_missing_thresholds", kv(A("clean.json"), "checks/nope.json"), "blocked")

# ---- Real-model-scope checker (FULL acceptance gate) ----------------------
# Non-vacuous proof: a tiny synthetic artifact is NOT real model scope and is
# rejected; an absent artifact is unmeasured. The positive proof (real 73-pair
# full-vocab / 24-layer artifact passes) is the FULL integration run.
case("scope_rejects_toy",     scope(A("clean.json")), "failed")
case("scope_rejects_missing", scope(A("does_not_exist.json")), "unmeasured")

# ---- Output array ----------------------------------------------------------
case("out_clean_determinism",
     out(A("clean_output.json"), A("clean_output2.json")), "passed")
case("out_clean_optional_unmeasured",
     out(A("clean_output.json")), "passed",
     {"_unmeasured_optional_contains": "cross_run_determinism"})
for nm in ["err_wrong_echo", "err_extra_name", "err_missing_name",
           "err_out_of_vocab", "err_token_after_eos", "err_overflow_512",
           "err_exceeds_limit", "err_empty_generation", "err_early_stop_no_eos",
           "err_duplicate_name", "err_not_a_list"]:
    case("out_" + nm, out(A(nm + ".json")), "failed")
case("out_err_nondeterminism",
     out(A("clean_output.json"), A("err_nondeterminism_output2.json")), "failed")
case("out_missing_output", out(A("does_not_exist.json")), "unmeasured")

# ---- Independent input template -------------------------------------------
case("tpl_public", tpl(REQ, "tpl_public.json"), "passed")
case("tpl_cn_en_holdout", tpl("checks/inputs/cn_en_cases.json", "tpl_cn_en.json"), "passed")
case("tpl_missing_requests", tpl("checks/inputs/nope.json", "tpl_missing.json"), "blocked")


def run(cmd):
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    verdict = None
    try:
        verdict = json.loads(p.stdout)
    except Exception:
        pass
    return p.returncode, verdict, p.stdout, p.stderr


def main():
    rows = []
    all_ok = True
    for c in CASES:
        rc, v, so, se = run(c["cmd"])
        got = v.get("status") if isinstance(v, dict) else None
        ok = (got == c["expected"]) and (rc == EXIT[c["expected"]])
        detail = []
        if not ok:
            detail.append(f"status got={got} rc={rc} expected={c['expected']}/"
                          f"{EXIT[c['expected']]}")
        # per-field assertions on the verdict extra
        if ok and isinstance(v, dict):
            for field, want in c["assertions"].items():
                if field == "_unmeasured_optional_contains":
                    match = want in v.get("unmeasured_optional", [])
                else:
                    match = v.get(field) == want
                if not match:
                    ok = False
                    detail.append(f"assert {field}: got={v.get(field)!r} want={want!r}")
        if v is None:
            ok = False
            detail.append("no JSON verdict on stdout; stderr=" + se[-300:])
        all_ok &= ok
        rows.append({
            "id": c["id"], "checker": os.path.basename(c["cmd"][1]),
            "expected": c["expected"], "got": got, "exit_code": rc,
            "verdict_ok": ok, "detail": detail,
            "first_bad_position": (v or {}).get("first_bad_position"),
            "first_bad_tensor": (v or {}).get("first_bad_tensor"),
            "worst_position": (v or {}).get("worst_position"),
        })
        flag = "OK " if ok else "XX "
        print(f"{flag}{c['id']:32s} exp={c['expected']:10s} got={str(got):10s} "
              f"rc={rc} {'; '.join(detail)}")

    summary = {
        "checker_under_test": "M0 verify checks/ (check_input_template, check_output, "
                              "check_kv_consistency)",
        "n_cases": len(rows),
        "n_pass": sum(1 for r in rows if r["verdict_ok"]),
        "n_fail": sum(1 for r in rows if not r["verdict_ok"]),
        "all_ok": all_ok,
        "proof": "clean -> passed; injected errors -> failed; absent -> unmeasured; "
                 "missing dep -> blocked. A checker that accepted an injected error "
                 "or rejected clean data would set all_ok=false.",
        "rows": rows,
    }
    os.makedirs("checks/results", exist_ok=True)
    json.dump(summary, open("checks/results/selftest_results.json", "w"),
              ensure_ascii=False, indent=2)
    print("\n=== SUMMARY ===")
    print(f"cases={summary['n_cases']} pass={summary['n_pass']} "
          f"fail={summary['n_fail']} all_ok={all_ok}")
    print("results -> checks/results/selftest_results.json")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
