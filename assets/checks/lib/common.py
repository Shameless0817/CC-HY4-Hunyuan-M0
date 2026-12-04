"""Common helpers: IO, verdict recording, status/exit-code convention.

Pure stdlib. No dependency on the reference implementation.
"""
from __future__ import annotations
import json, sys, hashlib, datetime, os

# status vocabulary (M0 step 4)
PASSED, FAILED, BLOCKED, UNMEASURED = "passed", "failed", "blocked", "unmeasured"

# exit codes (contract.md section 4)
EXIT = {PASSED: 0, FAILED: 1, BLOCKED: 2, UNMEASURED: 3}

MODEL_DIR = os.environ.get("HY_MODEL_DIR", "/model")
BRIEF_REQUESTS = "brief/requests.json"
INPUTS_REQUESTS = "checks/inputs/requests.json"
THRESHOLDS = "checks/thresholds.json"


def utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def existing(path: str) -> bool:
    return bool(path) and os.path.isfile(path)


class Verdict:
    """Accumulates named gates with statuses and produces an aggregate verdict.

    Aggregate rule: if any gate is FAILED -> failed; elif any BLOCKED -> blocked;
    elif any UNMEASURED -> unmeasured (unless there is at least one passed gate, in
    which case unmeasured gates that are explicitly optional may remain); else passed.
    Simpler: worst status wins, with order failed > blocked > unmeasured > passed.
    """
    _rank = {PASSED: 0, UNMEASURED: 1, BLOCKED: 2, FAILED: 3}

    def __init__(self, checker: str):
        self.checker = checker
        self.gates = []  # list of {name, status, detail, optional}
        self.created_utc = utcnow()

    def add(self, name: str, status: str, detail="", optional=False):
        assert status in self._rank, status
        self.gates.append({"name": name, "status": status,
                           "detail": str(detail), "optional": bool(optional)})

    def gate(self, cond: bool, name: str, ok_detail="ok", fail_detail="",
             status_on_fail=FAILED, optional=False):
        self.add(name, PASSED if cond else status_on_fail,
                 ok_detail if cond else (fail_detail or "check failed"),
                 optional=optional)

    @property
    def status(self) -> str:
        # Optional gates that are UNMEASURED ("this dimension not measured") are
        # reported but do NOT downgrade an otherwise-passing verdict. All other
        # gates participate in the worst-status-wins rule.
        effective = [g for g in self.gates
                     if not (g.get("optional") and g["status"] == UNMEASURED)]
        if not effective:
            # only optional-unmeasured or no gates -> unmeasured
            if any(g["status"] == UNMEASURED for g in self.gates):
                return UNMEASURED
            return UNMEASURED
        return max((g["status"] for g in effective), key=lambda s: self._rank[s])

    @property
    def unmeasured_optional(self):
        return [g["name"] for g in self.gates
                if g.get("optional") and g["status"] == UNMEASURED]

    def as_dict(self) -> dict:
        return {
            "checker": self.checker,
            "created_utc": self.created_utc,
            "status": self.status,
            "unmeasured_optional": self.unmeasured_optional,
            "gates": self.gates,
        }

    def emit(self, result_path: str | None = None, extra: dict | None = None) -> int:
        d = self.as_dict()
        if extra:
            d.update(extra)
        print(json.dumps(d, ensure_ascii=False, indent=2))
        if result_path:
            dump_json(result_path, d)
        code = EXIT[self.status]
        print(f"[verdict] {self.checker}: {self.status} (exit {code})", file=sys.stderr)
        return code
