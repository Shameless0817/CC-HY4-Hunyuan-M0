"""Score observable candidate arrays against separately generated HF outputs."""
import json
from pathlib import Path
import numpy as np

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def report(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")

def metrics(got,expected):
    a=np.asarray(got,dtype=np.float64).ravel()
    b=np.asarray(expected,dtype=np.float64).ravel()
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("shape or non-finite values")
    delta=a-b
    norm=np.linalg.norm(b)
    return [float(np.max(np.abs(delta))),float(np.linalg.norm(delta)/(norm+1e-12)),float(np.dot(a,b)/(np.linalg.norm(a)*norm+1e-12))]

def passes(m):
    return m[0]<=bounds["max_abs"] and m[1]<=bounds["rel_l2"] and m[2]>=bounds["cosine_min"]

def compare(name):
    prefix=read(fixtures/(name+".json"))
    ref=np.load(gold/(name+"-logits.npy"),mmap_mode="r",allow_pickle=False)
    a,b=[np.load(outputs/(name+"-"+s+".npy"),mmap_mode="r",allow_pickle=False) for s in ("full","incr")]
    assert all(t.dtype==np.float32 and t.shape==(512,120818) for t in (a,b,ref)), "FP32 matrices must be [512,120818]"
    bad_rows=[];bad_top=[];worst={}
    for pos in range(len(prefix)):
        if len({int(x[pos].argmax()) for x in (a,b,ref)})!=1:bad_top.append(pos)
        for side,x,y in (("full_vs_HF",a,ref),("incremental_vs_HF",b,ref),("full_vs_incremental",a,b)):
            m=metrics(x[pos],y[pos]);previous=worst.get(side,[0,0,1])
            worst[side]=[max(m[0],previous[0]),max(m[1],previous[1]),min(m[2],previous[2])]
            if not passes(m) and len(bad_rows)<8:bad_rows.append(dict(side=side,position=pos,metrics=m))
    artifact=read(outputs/(name+"-pairs.json"));pairs={p["name"]:p for p in artifact["pairs"]}
    selected=[0,1,127,255,511];meta=artifact["meta"]
    assert meta["prefix_input_ids"]==prefix and meta["positions"]==selected, "prefix or sampled positions mismatch"
    assert meta["dtype"]=="float32" and meta["comparison_kind"]=="incremental_vs_full"
    bad_pairs=[];good=0
    with np.load(gold/(name+"-pairs.npz"),allow_pickle=False) as layers:
        assert set(pairs)==set(layers.files) and len(artifact["pairs"])==len(pairs)==73, "expected exactly the 73 named pairs"
        for key in layers.files:
            refpair=layers[key];p=pairs[key];ok=True
            assert p["shape"]==list(refpair.shape)
            for side in ("full","incr"):
                val=np.array(p[side],dtype=np.float32);assert val.shape==refpair.shape
                for j,pos in enumerate(selected):
                    m=metrics(val[j],refpair[j])
                    if not passes(m):
                        ok=False
                        if len(bad_pairs)<8:bad_pairs.append(dict(tensor=key,side=side,position=pos,metrics=m))
                if key=="logits":
                    mat=a if side=="full" else b
                    assert np.array_equal(val,mat[selected]), "sampled logits disagree with full-position export"
                    assert val.argmax(1).tolist()==artifact["selection"][side+"_top1"]
            good+=ok
    return dict(passed=not (bad_top or bad_rows or bad_pairs),positions=512,top1_agree=512-len(bad_top),first_bad_top1=bad_top[:8],worst=worst,first_bad_rows=bad_rows,pairs_against_HF=good,first_bad_pairs=bad_pairs)

gold=Path("/gold");outputs=Path("/outputs");fixtures=Path("/fixtures")
bounds=read(Path("/inputs/thresholds.json"))["numeric"]["float32"]
summary={}
for name in ("public","natural"):
    try:summary[name]=compare(name)
    except (ValueError,KeyError,OSError,AssertionError,TypeError,IndexError) as exc:
        summary[name]=dict(passed=False,reason=str(exc) or type(exc).__name__)
try:
    expected=read(gold/"eight.json");inputs=read(fixtures/"eight.json")
    got=read(outputs/"eight.json");byname={r["name"]:r for r in got}
    assert len(byname)==len(got)==len(inputs)==len(expected) and set(byname)==set(expected)
    matched={r["name"]:byname[r["name"]]["output_ids"]==expected[r["name"]] and byname[r["name"]]["input_ids"]==r["input_ids"] for r in inputs}
    summary["generation8"]=dict(passed=all(matched.values()),matched=matched)
except (ValueError,KeyError,OSError,AssertionError,TypeError) as exc:
    summary["generation8"]=dict(passed=False,reason=str(exc) or type(exc).__name__)
report(Path("/results/numerics.json"),summary)
print(json.dumps(summary));raise SystemExit(0 if all(r["passed"] for r in summary.values()) else 1)
