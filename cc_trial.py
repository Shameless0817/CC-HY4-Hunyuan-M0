"""Run a single CC + HY4 session in a project-only Linux filesystem."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def write_json(p,data):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    tmp.replace(p)

def cli_path():
    if os.environ.get("CLAUDE_BIN"): return Path(os.environ["CLAUDE_BIN"]).resolve()
    if shutil.which("claude"): return Path(shutil.which("claude")).resolve()
    matches=list((Path.home()/".vscode-server/extensions").glob("anthropic.claude-code-*/resources/native-binary/claude"))
    if not matches: raise SystemExit("Set CLAUDE_BIN to the Claude Code executable.")
    return max(matches,key=lambda p:p.stat().st_mtime).resolve()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("work","model","runtime","prompt","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--task",type=Path)
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--focused",action="store_true",help="Use a short system prompt for one bounded project task")
    ap.add_argument("--timeout",type=int,default=2400)
    a=ap.parse_args()
    work=a.work.resolve();out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    prompt=a.prompt.read_bytes()
    (out/"prompt.md").write_bytes(prompt)
    base=os.getenv("ANTHROPIC_BASE_URL");key=os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")
    if not (base and key):
        settings=Path(os.getenv("HY4_CC_SETTINGS",str(Path.home()/".config/hy4-vscode-remote/settings.json")))
        cfg=json.loads(settings.read_text())["env"];base=cfg["ANTHROPIC_BASE_URL"];key=cfg.get("ANTHROPIC_AUTH_TOKEN") or cfg["ANTHROPIC_API_KEY"]
    cmd=["bwrap","--die-with-parent","--new-session","--unshare-user","--unshare-pid","--unshare-ipc","--unshare-uts"]
    for p in ["/usr","/bin","/sbin","/lib","/lib64","/etc/ld.so.cache","/etc/alternatives","/etc/resolv.conf","/etc/hosts","/etc/nsswitch.conf","/etc/ssl/certs","/etc/localtime"]:
        if Path(p).exists():cmd+=["--ro-bind",p,p]
    cmd+=["--proc","/proc","--dev","/dev","--tmpfs","/tmp","--dir","/home/worker","--ro-bind",str(cli_path()),"/agent/claude","--ro-bind",str(a.runtime.resolve()),"/opt/runtime","--ro-bind",str(a.model.resolve()),"/model","--bind",str(work),"/work","--chdir","/work"]
    if a.task:cmd+=["--ro-bind",str(a.task.resolve()),"/task"]
    names=["Bash"] if a.smoke else ["Read","Write","Edit","Bash","Glob","Grep"]
    cmd+=["/agent/claude","-p","--bare","--restricted","--model","hy4","--tools",",".join(names),"--allowedTools",*names,"--permission-mode","dontAsk","--no-session-persistence","--strict-mcp-config","--mcp-config",'{"mcpServers":{}}',"--verbose","--output-format","stream-json"]
    if a.smoke:cmd+=["--system-prompt","Run the requested Bash command once and report its output concisely."]
    elif a.focused:
        cmd+=["--system-prompt","You are Claude Code in a Linux project. Execute this one small user task with the available tools. Make the smallest working change, run the requested check, commit in /work, and finish. Use short tool calls and concise replies."]
    env=dict(HOME="/home/worker",PATH="/opt/runtime/bin:/usr/local/bin:/usr/bin:/bin",LANG="C.UTF-8",GIT_CONFIG_NOSYSTEM="1",GIT_CONFIG_GLOBAL="/dev/null",GIT_CEILING_DIRECTORIES="/work",CLAUDE_CONFIG_DIR="/home/worker/cc",ANTHROPIC_BASE_URL=base,ANTHROPIC_API_KEY=key,ANTHROPIC_MODEL="hy4",CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",ENABLE_TOOL_SEARCH="false",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_PROGRESS_BARS="1",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
    if a.focused:
        env.update(API_TIMEOUT_MS="1200000", API_FORCE_IDLE_TIMEOUT="0", CLAUDE_STREAM_IDLE_TIMEOUT_MS="900000", CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS="900000", CLAUDE_CODE_MAX_OUTPUT_TOKENS="6144")
    def head():
        p=subprocess.run(["git","-C",str(work),"rev-parse","--verify","HEAD"],text=True,capture_output=True)
        return p.stdout.strip() or None
    info=dict(start=stamp(),model="hy4",frontend="Claude Code",version=subprocess.check_output([str(cli_path()),"--version"],text=True).strip(),before=head(),prompt_sha256=hashlib.sha256(prompt).hexdigest(),state="running")
    write_json(out/"session.json",info)
    try:
        with (out/"events.jsonl").open("xb") as events,(out/"stderr.log").open("xb") as err:
            p=subprocess.run(cmd,input=prompt,stdout=events,stderr=err,env=env,timeout=a.timeout)
        rc=p.returncode
    except subprocess.TimeoutExpired:rc=124
    tool_calls=[];result={};errors=[]
    for line in (out/"events.jsonl").read_text(errors="replace").splitlines():
        try:e=json.loads(line)
        except ValueError:continue
        if e.get("type")=="result":result=e
        if e.get("type")=="assistant":
            for block in e.get("message",{}).get("content",[]):
                if isinstance(block,dict) and block.get("type")=="tool_use":tool_calls.append(block.get("name"))
            if e.get("error"):errors.append(str(e["error"])[:100])
    ok=rc==0 and result.get("subtype")=="success" and not result.get("is_error")
    info.update(end=stamp(),exit=rc,state="completed" if ok else "failed",after=head(),tool_calls=tool_calls,errors=errors,stop_reason=result.get("stop_reason"))
    write_json(out/"session.json",info)
    print(json.dumps({k:info[k] for k in ["state","exit","before","after","errors"]}),flush=True)
    return 0 if ok else 1

if __name__=="__main__":
    sys.exit(main())
