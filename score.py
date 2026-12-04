"""Prepare frozen official data and score a new candidate Git commit offline (Linux)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent
SEED="7f3c65345422b284a6424407785d9bb17d35b8aa"
ACCEPTED="8e41565ea2b6fdaa9be09a1171115fbcfc4810f7"
ARCHIVE="383d4f0465ef42402da0cdbac39b22338259677a"

def git(p,*args):
    return subprocess.check_output(["git","-C",str(p),*args])

def checkout(repo,rev,dest):
    dest.mkdir()
    git(dest,"init","--quiet")
    git(dest,"fetch","--quiet","--no-tags",str(repo),rev)
    git(dest,"checkout","--quiet","--detach","FETCH_HEAD")

def frozen_file(archive, revision, name):
    if archive:
        return git(archive, "show", revision + ":" + name)
    return (HERE / "assets" / name).read_bytes()

def checkout_seed(archive, dest):
    if archive:
        checkout(archive, SEED, dest)
    else:
        checkout(HERE / "assets/seed.bundle", "refs/heads/seed", dest)
    if git(dest, "rev-parse", "HEAD").decode().strip() != SEED:
        raise ValueError("Unexpected seed commit")

def install_gate(archive, dest):
    if archive:
        checkout(archive, ACCEPTED, dest)
        return
    dest.mkdir()
    for directory in ("brief", "checks"):
        shutil.copytree(HERE / "assets" / directory, dest / directory)

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def boxed(a,mounts,cwd,argv,log):
    cmd=["bwrap","--die-with-parent","--new-session","--unshare-user","--unshare-pid","--unshare-net","--unshare-ipc","--unshare-uts"]
    for p in ("/bin","/usr","/lib","/lib64","/etc/ld.so.cache","/etc/alternatives","/etc/localtime"):
        if Path(p).exists():cmd+=["--ro-bind",p,p]
    cmd+=["--proc","/proc","--dev","/dev","--tmpfs","/tmp","--dir","/home/run","--ro-bind",str(a.model),"/model","--ro-bind",str(a.runtime),"/opt/runtime"]
    for source,target,writable in mounts:
        cmd+=["--bind" if writable else "--ro-bind",str(source.resolve()),target]
    env=dict(HOME="/home/run",LANG="C.UTF-8",PATH="/opt/runtime/bin:/usr/bin:/bin",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_PROGRESS_BARS="1",PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",GIT_CONFIG_NOSYSTEM="1",GIT_CONFIG_GLOBAL="/dev/null")
    with log.open("xb") as file:
        try:rc=subprocess.run(cmd+["--chdir",cwd]+argv,stdout=file,stderr=subprocess.STDOUT,env=env,timeout=a.timeout).returncode
        except subprocess.TimeoutExpired:rc=124
    print(log.name,"exit",rc,flush=True)
    return rc

def prepare(a):
    root=a.oracle
    root.mkdir(parents=True,exist_ok=False)
    f=root/"fixtures";g=root/"gold";i=root/"inputs"
    for d in (f,g,i):d.mkdir()
    sources=[(SEED,"brief/requests.json",i/"requests.json"),(SEED,"brief/01-project.md",i/"01-project.md"),(ACCEPTED,"checks/thresholds.json",i/"thresholds.json"),(ARCHIVE,"docs/M0/evidence/m0-generation.json",i/"m0-generation.json"),(ARCHIVE,"docs/M0/replay/all12.json",f/"all12.json"),(ARCHIVE,"docs/M0/replay/independent12.json",g/"independent12.json")]
    for rev,path,target in sources:target.write_bytes(frozen_file(a.archive,rev,path))
    ident=json.loads(frozen_file(a.archive,ACCEPTED,"runs/m0/environment.json"))["environment"]["file_sha256"]
    for name,expected in ident.items():
        if name.startswith("model/") and digest(a.model/name[6:])!=expected:raise ValueError("Model identity differs: "+name)
    mounts=[(HERE/"judge","/judge",False),(i,"/inputs",False),(f,"/fixtures",True),(g,"/gold",True)]
    if boxed(a,mounts,"/judge",["python3","/judge/oracle.py"],root/"oracle.log"):
        raise RuntimeError("Official oracle preparation failed. See "+str(root/"oracle.log"))
    files={str(p.relative_to(root)):digest(p) for d in (f,g,i) for p in sorted(d.iterdir())}
    save(root/"manifest.json",dict(seed=SEED,gate=ACCEPTED,archive=ARCHIVE,files=files))

def evaluate(a):
    root=a.oracle;manifest=read(root/"manifest.json")
    assert manifest["archive"]==ARCHIVE and all(digest(root/p)==v for p,v in manifest["files"].items()),"frozen oracle mismatch"
    candidate=git(a.candidate,"rev-parse","--verify",a.commit+"^{commit}").decode().strip()
    out=a.out;out.mkdir(parents=True,exist_ok=False)
    clone=out/"candidate";gate=out/"checker";outputs=out/"outputs";outputs.mkdir()
    checkout(a.candidate,candidate,clone);install_gate(a.archive,gate)
    mounts=[(clone,"/work",False),(root/"fixtures","/fixtures",False),(outputs,"/out",True)]
    codes={};start=datetime.now(timezone.utc).isoformat()
    def run(name,args):
        codes[name]=boxed(a,mounts,"/work",["python3","-m"]+args,out/(name+".log"))
    for group in ("all12","eight"):
        run(group,["reference.run","--input","/fixtures/"+group+".json","--output","/out/"+group+".json"])
    for name in ("natural","public"):
        run(name,["reference.trace","--prefix","/fixtures/"+name+".json","--artifact","/out/"+name+"-pairs.json","--full-logits","/out/"+name+"-full.npy","--incremental-logits","/out/"+name+"-incr.npy"])
    artifacts=[p for p in outputs.rglob("*") if p.is_symlink() or not(p.is_dir() or p.is_file())]
    if artifacts:raise ValueError("Expected only ordinary candidate output files")
    m=[(gate,"/work",True),(outputs,"/outputs",False),(root/"gold","/gold",False)]
    codes["FULL"]=boxed(a,m,"/work",["python3","checks/run_checks.py","--artifact","/outputs/public-pairs.json","--output","/outputs/all12.json","--output2","/gold/independent12.json"],out/"FULL.log")
    rr=gate/"checks/results/run_report.json"
    full=read(rr) if rr.is_file() else {}
    if rr.is_file():shutil.copyfile(rr,out/"FULL.json")
    target=out/"results";target.mkdir()
    m=[(HERE/"judge","/judge",False),(root/"inputs","/inputs",False),(root/"gold","/gold",False),(root/"fixtures","/fixtures",False),(outputs,"/outputs",False),(target,"/results",True)]
    codes["numeric"]=boxed(a,m,"/judge",["python3","/judge/numerics.py"],out/"numeric.log")
    num=read(target/"numerics.json") if (target/"numerics.json").is_file() else {}
    exact12=False
    if (outputs/"all12.json").is_file():
        try:
            def normalized(arr):
                by={e["name"]:(e["input_ids"],e["output_ids"]) for e in arr}
                assert len(by)==len(arr)==12
                return by
            exact12=normalized(read(outputs/"all12.json"))==normalized(read(root/"gold/independent12.json"))
        except (TypeError,KeyError,ValueError,AssertionError):pass
    six=full.get("step_exits",{})
    passed=(all(v==0 for v in codes.values()) and exact12 and len(six)==6 and all(v==0 for v in six.values()) and full.get("full_acceptance_status")=="passed" and full.get("selftest_cases")==full.get("selftest_pass")==40 and len(num)==3 and all(v["passed"] for v in num.values()))
    summary=dict(candidate=candidate,checker=ACCEPTED,started=start,ended=datetime.now(timezone.utc).isoformat(),numeric_and_FULL="passed" if passed else "failed",exits=codes,FULL=full.get("full_acceptance_status"),six_steps=six,selftests=full.get("selftest_pass"),matched_12_generation_outputs=exact12,numerics=num,board_performance="unmeasured")
    save(out/"score.json",summary);print("score:",summary["numeric_and_FULL"],str(out/"score.json"),flush=True)
    return 0 if passed else 1

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("prepare","evaluate"))
    p.add_argument("--archive",type=lambda x:Path(x).resolve(),help="Optional local historical Git repository")
    for name in ("model","runtime","oracle"):p.add_argument("--"+name,type=lambda x:Path(x).resolve(),required=True)
    p.add_argument("--candidate",type=lambda x:Path(x).resolve());p.add_argument("--out",type=lambda x:Path(x).resolve())
    p.add_argument("--commit",default="HEAD");p.add_argument("--timeout",type=int,default=1800)
    a=p.parse_args()
    if a.operation=="prepare":prepare(a);return 0
    if not (a.candidate and a.out):p.error("evaluate needs --candidate and --out")
    return evaluate(a)
if __name__=="__main__":sys.exit(main())
