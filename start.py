"""Set up a fresh project, run the CC + HY4 tool check, or launch a logged attempt."""
from datetime import datetime,timezone
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

from score import SEED,checkout_seed,git,save
HERE=Path(__file__).resolve().parent

def cli(a,work,out,prompt,extra):
    return subprocess.call([sys.executable,str(HERE/"cc_trial.py"),"--work",str(work),"--out",str(out),"--prompt",str(prompt),"--model",str(a.model),"--runtime",str(a.runtime),*extra])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("init","doctor","run"))
    p.add_argument("dir",type=lambda x:Path(x).resolve())
    p.add_argument("--archive",type=lambda x:Path(x).resolve(),help="Optional local historical Git repository")
    p.add_argument("--model",type=Path);p.add_argument("--runtime",type=Path)
    inputs=p.add_mutually_exclusive_group()
    inputs.add_argument("--feedback",type=Path)
    inputs.add_argument("--request",type=Path,help="Use a participant-written task prompt in this session")
    p.add_argument("--focused",action="store_true",help="Use a short system prompt for a single subtask")
    p.add_argument("--timeout",type=int,default=3600)
    a=p.parse_args();root=a.dir;work=root/"work"
    if a.operation=="init":
        root.mkdir(parents=True,exist_ok=False)
        checkout_seed(a.archive,work)
        git(work,"switch","--quiet","-c","trial")
        git(work,"config","user.name","Claude Code + HY4");git(work,"config","user.email","hy4@localhost")
        (root/"run").mkdir()
        files=git(work,"ls-files").decode().splitlines()
        assert set(files)=={"brief/01-project.md","brief/02-round.md","brief/requests.json"}
        assert git(work,"rev-list","--all","--count").strip()==b"1" and not git(work,"remote").strip()
        save(root/"seed.json",dict(commit=SEED,files=files,reachable_commits=1)); print(work)
        return 0
    if not(a.model and a.runtime):p.error("doctor and run require --model and --runtime")
    if a.operation=="doctor":
        challenge_dir=root/("doctor-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        room=challenge_dir/"work";room.mkdir(parents=True)
        challenge=secrets.token_hex(16)
        (room/"challenge").write_text(challenge+"\n")
        prompt=challenge_dir/"prompt.md";prompt.write_text("请现在用 Bash 执行 cp /work/challenge /work/observed && cat /work/observed，然后回复读出的值。\n")
        out=challenge_dir/"session"
        code=cli(a,room,out,prompt,["--smoke","--timeout",str(min(a.timeout,180))])
        summary=json.loads((out/"session.json").read_text())
        events=[json.loads(line) for line in (out/"events.jsonl").read_text().splitlines() if line.strip()]
        reply=next((e.get("result","") for e in reversed(events) if e.get("type")=="result"),"")
        ok=(code==0 and "Bash" in summary["tool_calls"] and (room/"observed").is_file() and (room/"observed").read_bytes()==(room/"challenge").read_bytes() and challenge in reply)
        save(challenge_dir/"check.json",dict(tool_file_roundtrip=ok)); print("doctor", "passed" if ok else "failed",challenge_dir)
        return 0 if ok else 1
    runs=root/"run";runs.mkdir(exist_ok=True)
    out=runs/("attempt-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    prompt=a.request or HERE/"task/START.txt"
    if a.feedback:
        prompt=runs/(out.name+"-request.md")
        prompt.write_text("继续 /task/M0.md。运行用户提供的冻结验收器后得到以下结果；请修复实现、自测并提交。\n\n"+a.feedback.read_text(encoding="utf-8"),encoding="utf-8")
    extra=["--task",str(HERE/"task"),"--timeout",str(a.timeout)]
    if a.focused:extra.append("--focused")
    return cli(a,work,out,prompt,extra)
if __name__=="__main__":sys.exit(main())
