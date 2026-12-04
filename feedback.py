"""Print machine findings for a new Claude Code + HY4 attempt."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score_directory", type=Path)
    folder = parser.parse_args().score_directory
    report = json.loads((folder / "score.json").read_text())
    findings = {key: report[key] for key in (
        "candidate", "numeric_and_FULL", "exits", "FULL",
        "matched_12_generation_outputs", "selftests",
    )}
    findings["numeric_failures"] = {
        name: details for name, details in report["numerics"].items()
        if not details.get("passed")
    }
    checks = folder / "checker/checks/results"
    labels = []
    for path in sorted(checks.glob("*_results.json")):
        if path.name.startswith("integration_"):
            continue
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            continue
        for item in data.get("gates", []):
            if item.get("status") in {"failed", "blocked"}:
                labels.append({key: item.get(key) for key in ("name", "status", "detail")})
    findings["failed_checks"] = labels[:20]
    for command in ("all12", "eight", "public", "natural"):
        if report["exits"][command]:
            path = folder / (command + ".log")
            findings.setdefault("errors", {})[command] = path.read_text(errors="replace")[-1200:]
    print(json.dumps(findings, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
