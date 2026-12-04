#!/usr/bin/env python3
"""Orchestrator: run all M0 verify checks and aggregate ONE acceptance verdict.

From the repo root:

  # FULL acceptance (default). Signs passed/exit 0 ONLY when EVERY required item
  # is present, freshly produced by THIS run, EVERY subprocess exited 0, and
  # EVERY verdict -- including the output-array and KV-consistency sub-results --
  # is 'passed'. Any failure, missing item, stale file, or non-zero exit vetoes it.
  python3 checks/run_checks.py \
      --output   <candidate_output_array.json> \
      --output2  <second_run.json> \
      --artifact <consistency_artifact.json>

  # FOUR-PUBLIC acceptance. Use when only the four public requests' outputs are
  # available: gate just that subset (boundary cases are omitted unless
  # --boundary is passed explicitly). Out-of-scope dimensions are reported as
  # pending; a genuine abnormal result still vetoes a pass. This scope NEVER
  # signs a FULL acceptance verdict: full_acceptance_status is recorded
  # 'unmeasured' (the full output set was not checked); only the four-public
  # verdict / exit 0 may succeed. Run without --four-public for full sign-off.
  python3 checks/run_checks.py --four-public --output <four_public_outputs.json>

  # Selectable inputs (defaults shown):
  #   --requests   checks/inputs/requests.json           (the four public)
  #   --cn-en      checks/inputs/cn_en_cases.json         (holdout)
  #   --boundary   None                                   (extra output cases;
  #                FULL -> checks/inputs/boundary_cases.json; FOUR-PUBLIC ->
  #                only added when given explicitly, i.e. --boundary PATH)
  #   --model /model   --thresholds checks/thresholds.json
  #   --parent-commit  <hash recorded in the report>

Repair (round M0-checks-repair, role aggregate):
  The old aggregator computed statuses for all five checks but fed only the two
  input-template statuses into the overall decision. It silently dropped the
  output-array and KV-consistency (sub-)results, ignored every subprocess exit
  code, and read verdict files from fixed paths without checking they were
  written by THIS run. A stale 'passed' file from an earlier round (these result
  files are committed) could therefore be reused to sign a broken/absent
  candidate as passed/exit 0. Full acceptance now requires ALL required items,
  THIS round's fresh result files, and ALL subprocess return codes.

Integration (round M0, role model):
  A real 12-request output array plus the SMALL synthetic selftest artifact
  (4 pairs, 32-wide logits) made all five checks green and signed
  full_acceptance_status=passed/exit0. A sixth required FULL step
  (check_real_scope.py) now gates the artifact's REAL M0 scope: full 512-token
  prefix, all frozen boundary positions, full-vocab (120818) logits, and all 24
  layers' hidden/K/V with real widths (73 pairs total). Small synthetic
  artifacts remain valid inputs to check_kv_consistency.py and the mutation
  selftest; they are rejected only by this FULL-scope gate. FULL_REQUIRED is now
  all six steps; FOUR_PUBLIC_REQUIRED is unchanged (the scope and KV steps are
  out of scope there, reported pending).
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time, datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RDIR = "checks/results"
PY = sys.executable

DECLARED_PARENT = "781181da4b3c8ecaa09a92c3f3feefe848f46e34"
PLACEHOLDER_OUTPUT = os.path.join(RDIR, "__no_candidate_output__.json")
PLACEHOLDER_ARTIFACT = os.path.join(RDIR, "__no_candidate_artifact__.json")

# Result files each checker is expected to (re)write during THIS run.
RESULT_FILES = {
    "input_template_public":        os.path.join(RDIR, "input_template_results.json"),
    "input_template_cn_en_holdout": os.path.join(RDIR, "input_template_cn_en_results.json"),
    "output_array":                 os.path.join(RDIR, "output_results.json"),
    "kv_full_prefix_consistency":   os.path.join(RDIR, "kv_consistency_results.json"),
    "real_model_scope":             os.path.join(RDIR, "real_scope_results.json"),
    "mutation_selftest":            os.path.join(RDIR, "selftest_results.json"),
}
FULL_REQUIRED = list(RESULT_FILES)                       # all six are required
FOUR_PUBLIC_REQUIRED = ["input_template_public", "output_array", "mutation_selftest"]


def run(cmd):
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def read_json(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def git_head():
    rc, so, _ = run(["git", "rev-parse", "HEAD"])
    return so.strip() if rc == 0 else None


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def evaluate_step(name, s, required):
    """Veto problems for one step ([] => clean). Consults the subprocess exit
    code, the verdict's sub-results (gates), and the freshness of this round's
    result file. In FULL scope every step must be passed/exit0/fresh; in the
    four-public scope out-of-scope steps may be pending (unmeasured/exit 3) but
    an abnormal subprocess termination still vetoes."""
    problems = []
    status, exit = s["status"], s["exit"]
    if required:
        if exit != 0:
            problems.append("exit:%s" % exit)
        if not s["exists"]:
            problems.append("missing_result_file")
        elif not s["fresh"]:
            problems.append("stale_result_file")
        if status != "passed":
            problems.append("status:%s" % status)
        for g in s["bad_gates"]:
            problems.append("sub_result:%s" % g)   # output/KV sub-results matter
    else:
        if exit < 0 or exit > 3:                    # signal / not-found / crash
            problems.append("abnormal_exit:%s" % exit)
        if exit == 0 and (not s["exists"] or not s["fresh"]):
            problems.append("passed_without_fresh_file")
    return problems


def aggregate(step_states, required):
    """Return (overall, findings). passed/exit0 ONLY if no required step has any
    problem; a failed/blocked verdict, failed sub-result, non-zero exit, or
    missing/stale file anywhere required vetoes it."""
    findings = {n: evaluate_step(n, s, n in required)
                for n, s in step_states.items()}
    problems = [p for ps in findings.values() for p in ps]
    if not problems:
        return "passed", findings
    # A genuine failure (failed/blocked verdict, failed sub-result, non-zero or
    # abnormal exit) anywhere -- including out-of-scope steps -- is 'failed';
    # a merely pending/missing/stale required item is 'blocked'. exit:3 is the
    # expected 'unmeasured/pending' code, not a hard failure.
    hard = any(
        p.startswith(("status:failed", "status:blocked", "sub_result:",
                      "abnormal_exit:"))
        or (p.startswith("exit:") and p != "exit:3")
        for ps in findings.values() for p in ps
    )
    return ("failed" if hard else "blocked"), findings


def sign_full_status(raw_full_status, full_scope_executed):
    """A FULL acceptance verdict is signed ONLY when the FULL scope was actually
    executed. In a --four-public run the output-array check covers just the four
    public requests (no cn/en holdout, no boundary), so the raw aggregate over
    all six required FULL steps must NOT be reused as a full pass. The unexecuted
    full scope is recorded 'unmeasured'; the active (four-public) scope
    verdict/exit is unaffected. Keeps the default FULL-scope behaviour intact."""
    return raw_full_status if full_scope_executed else "unmeasured"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default="checks/inputs/requests.json")
    ap.add_argument("--cn-en", default="checks/inputs/cn_en_cases.json")
    ap.add_argument("--boundary", default=None,
                    help="extra input array for the output check; FULL -> "
                         "checks/inputs/boundary_cases.json, FOUR-PUBLIC -> only "
                         "added when given explicitly")
    ap.add_argument("--output", default=None)
    ap.add_argument("--output2", default=None)
    ap.add_argument("--artifact", default=None)
    ap.add_argument("--model", default=os.environ.get("HY_MODEL_DIR", "/model"))
    ap.add_argument("--thresholds", default="checks/thresholds.json")
    ap.add_argument("--four-public", action="store_true",
                    help="separate four-public acceptance instead of FULL")
    ap.add_argument("--parent-commit", default=DECLARED_PARENT)
    args = ap.parse_args()

    res_dir = os.path.join(ROOT, RDIR)
    os.makedirs(res_dir, exist_ok=True)
    scope = "four_public" if args.four_public else "full"
    required = FOUR_PUBLIC_REQUIRED if args.four_public else FULL_REQUIRED
    # boundary selection: FULL always uses it; FOUR-PUBLIC only if explicitly given
    boundary = args.boundary
    if boundary is None and not args.four_public:
        boundary = "checks/inputs/boundary_cases.json"

    # Freshness guard: remove stale/committed result files and absent-candidate
    # placeholders BEFORE running, so a crashed/absent checker can never make us
    # fall back on an earlier round's 'passed' verdict. Every required verdict
    # must be a NEW file with a matching timestamp from THIS run.
    run_start = time.time() - 1.0
    run_start_utc = utc_now()
    for rel in list(RESULT_FILES.values()) + [PLACEHOLDER_OUTPUT, PLACEHOLDER_ARTIFACT]:
        try:
            os.remove(os.path.join(ROOT, rel))
        except OSError:
            pass

    steps = []

    def add_step(step, rc, se):
        step["exit"] = rc
        if rc != 0 and se:
            step["stderr_tail"] = se[-300:]   # per-step, not the last run's stderr
        steps.append(step)

    # 1. independent input template (public frozen inputs)
    r1 = RESULT_FILES["input_template_public"]
    rc, so, se = run([PY, "checks/check_input_template.py", "--requests",
                      args.requests, "--model", args.model, "--result", r1])
    add_step({"step": "input_template_public", "cmd_result": r1}, rc, se)
    # 2. independent input template (CN/EN + holdout)
    r2 = RESULT_FILES["input_template_cn_en_holdout"]
    rc, so, se = run([PY, "checks/check_input_template.py", "--requests",
                      args.cn_en, "--model", args.model, "--result", r2])
    add_step({"step": "input_template_cn_en_holdout", "cmd_result": r2}, rc, se)
    # 3. output-array check (candidate or pending); boundary only when selected
    r3 = RESULT_FILES["output_array"]
    cmd = [PY, "checks/check_output.py", "--requests", args.requests,
           "--thresholds", args.thresholds, "--result", r3]
    if boundary:
        cmd += ["--also-requests", boundary]
    cmd += ["--output", args.output or PLACEHOLDER_OUTPUT]
    if args.output2:
        cmd += ["--output2", args.output2]
    rc, so, se = run(cmd)
    add_step({"step": "output_array", "cmd_result": r3, "candidate": args.output,
              "also_requests": boundary}, rc, se)
    # 4. KV / full-prefix consistency check (candidate or pending)
    r4 = RESULT_FILES["kv_full_prefix_consistency"]
    cmd = [PY, "checks/check_kv_consistency.py", "--thresholds", args.thresholds,
           "--result", r4, "--artifact", args.artifact or PLACEHOLDER_ARTIFACT]
    rc, so, se = run(cmd)
    add_step({"step": "kv_full_prefix_consistency", "cmd_result": r4,
              "candidate": args.artifact}, rc, se)
    # 5. REAL model-scope gate (FULL only): the artifact must be the real 24-layer,
    #    full-vocab, full-512-token M0 scope, NOT the small synthetic selftest toy.
    #    Small synthetic artifacts stay valid for check_kv_consistency.py and the
    #    mutation selftest; this gate is what stops a toy from signing FULL pass.
    r5 = RESULT_FILES["real_model_scope"]
    cmd = [PY, "checks/check_real_scope.py", "--thresholds", args.thresholds,
           "--model", args.model, "--result", r5,
           "--artifact", args.artifact or PLACEHOLDER_ARTIFACT]
    rc, so, se = run(cmd)
    add_step({"step": "real_model_scope", "cmd_result": r5,
              "candidate": args.artifact}, rc, se)
    # 6. mutation selftest (proof the checkers are non-vacuous)
    rc, so, se = run([PY, "checks/selftest/run_selftest.py"])
    add_step({"step": "mutation_selftest",
              "cmd_result": RESULT_FILES["mutation_selftest"]}, rc, se)

    # Collect signals for EVERY step: exit code, verdict status, sub-results,
    # optional-unmeasured gates, and freshness of this round's result file.
    step_states = {}
    selftest_summary = {}
    for s in steps:
        name = s["step"]
        path = os.path.join(ROOT, s["cmd_result"])
        exists = os.path.isfile(path)
        v = read_json(path) if exists else None
        fresh = False
        if exists:
            created = (v or {}).get("created_utc")
            fresh = (os.path.getmtime(path) >= run_start
                     and (created is None or created >= run_start_utc))
        if name == "mutation_selftest":
            selftest_summary = v or {}
            ok = bool(selftest_summary.get("all_ok"))
            status = "passed" if ok else "failed"
            bad_gates = [] if ok else ["all_ok=false"]
            unmeasured_optional = []
        else:
            v = v or {}
            status = v.get("status", "unmeasured")
            bad_gates = [g.get("name", "?") for g in v.get("gates", [])
                         if g.get("status") in ("failed", "blocked")]
            unmeasured_optional = v.get("unmeasured_optional", [])
        s.update({"status": status, "exists": exists, "fresh": fresh,
                  "bad_gates": bad_gates, "unmeasured_optional": unmeasured_optional,
                  "n_gates": len((v or {}).get("gates", []))})
        step_states[name] = {"status": status, "exit": s["exit"],
                             "exists": exists, "fresh": fresh,
                             "bad_gates": bad_gates}

    selftest_ok = bool(selftest_summary.get("all_ok"))
    # Both scopes are always computed for step-level evidence; the active scope
    # gates the signed verdict / process exit code. A FULL acceptance verdict is
    # signed ONLY when the FULL scope was actually executed. In a --four-public
    # run the output-array check covers just the four public requests (no cn/en
    # holdout, no boundary), so aggregating those partial results as FULL would
    # falsely reuse a partial run as a full pass (active_scope=four_public yet
    # full_acceptance_status=passed). Record the unexecuted full scope as
    # 'unmeasured'; the active four-public scope may still pass / exit 0.
    raw_full_status, full_findings = aggregate(step_states, FULL_REQUIRED)
    fp_status, fp_findings = aggregate(step_states, FOUR_PUBLIC_REQUIRED)
    full_scope_executed = not args.four_public
    full_status = sign_full_status(raw_full_status, full_scope_executed)
    overall, findings = (full_status, full_findings) if full_scope_executed \
        else (fp_status, fp_findings)

    statuses = {n: step_states[n]["status"] for n in step_states}
    pending = [n for n in step_states if n not in required
               and step_states[n]["status"] == "unmeasured"]
    report = {
        "orchestrator": "checks/run_checks.py",
        "round": "M0", "repair_round": "M0-checks-repair", "role": "aggregate",
        "parent_commit": args.parent_commit,
        "git_head": git_head(),
        "acceptance_scope": scope,
        "required_steps": required,
        "overall_status": overall,
        "overall_measured_status": overall,   # backward-compatible alias
        "full_acceptance_status": full_status,
        "full_scope_executed": full_scope_executed,
        "full_acceptance_note": (
            "signed from the FULL scope executed this run"
            if full_scope_executed else
            "unmeasured: only the four-public scope was executed (no cn/en "
            "holdout / boundary output check); run FULL for full sign-off"),
        "full_acceptance_raw_aggregate": raw_full_status,
        "full_acceptance_raw_note": "diagnostic aggregation over all six required FULL steps; "
            "NOT a signed verdict unless the FULL scope was executed",
        "four_public_acceptance_status": fp_status,
        "status_vocabulary": "passed|failed|blocked|unmeasured (M0 step 4)",
        "acceptance_rule": "passed/exit0 ONLY if ALL required items are present, "
            "fresh (this run), all subprocess exits 0, and all verdicts "
            "(incl. output/KV sub-results) passed; any failure/missing/stale "
            "vetoes it. A FULL acceptance verdict is signed ONLY when the FULL "
            "scope was executed; a --four-public run records "
            "full_acceptance_status='unmeasured' (full scope not executed) "
            "while its own four-public verdict / exit 0 may still succeed",
        "selftest_all_ok": selftest_ok,
        "selftest_cases": selftest_summary.get("n_cases"),
        "selftest_pass": selftest_summary.get("n_pass"),
        "checker_statuses": statuses,
        "step_findings": findings,
        "step_exits": {n: step_states[n]["exit"] for n in step_states},
        "step_fresh": {n: step_states[n]["fresh"] for n in step_states},
        "pending_candidate_dimensions": pending,
        "pending_note": "In FULL acceptance a pending/missing output-array or KV "
            "dimension is a FAILURE (missing required item) and vetoes passed. "
            "In FOUR-PUBLIC acceptance the cn/en holdout and KV dimensions are "
            "out of scope and reported pending; a four-public run leaves "
            "full_acceptance_status='unmeasured' (full scope not executed) "
            "while its own verdict/exit 0 may still pass; supply --output/"
            "--artifact and drop --four-public for full sign-off.",
        "steps": steps,
        "reproduce_full": "python3 checks/run_checks.py --output OUT.json "
            "[--output2 OUT2.json] --artifact ART.json [--boundary B.json]",
        "reproduce_four_public": "python3 checks/run_checks.py --four-public "
            "--output FOUR_PUBLIC.json [--boundary B.json]",
    }
    json.dump(report, open(os.path.join(res_dir, "run_report.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if overall == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
