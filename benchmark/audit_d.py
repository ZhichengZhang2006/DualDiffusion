"""Check a single D validation run. No model selection using test images."""
import csv
import json
import math
import statistics as st
from pathlib import Path

def read(name):
    return json.loads((root/(name+".json")).read_text(encoding="utf-8"))

def means(rows):
    assert all(0<s<1 and abs(p+10*math.log10(m/65025))<.00003 for p,s,m in rows)
    return list(map(st.mean,zip(*rows)))

def verify(root_dir):
    global root
    root=Path(root_dir)
    lock=read("locked")
    cfg=read("config")
    assert cfg==lock["config"] and cfg["domain"]=="UIEB" and cfg["arm"]=="D"
    assert (cfg["seed"],cfg["steps"],cfg["train"],cfg["val"])==(42,12000,712,89)
    excluded=set(cfg["duplicates"])
    assert excluded.issubset(range(89))
    history=[]
    for step in range(1000,12001,1000):
        a=read("val_%05d"%step)
        assert len(a["rows"])==89 and a["step"]==step
        p,s,m=means(a["rows"])
        score=p+60*s-.004*m
        assert abs(a["score"]-score)<1.e-7
        history.append([step,p,s,m,score])
    chosen=max(history,key=lambda v:v[-1])
    assert chosen[0]==lock["step"] and abs(chosen[-1]-lock["score"])<1.e-7
    a=read("val_%05d"%chosen[0])
    replay=read("replay")
    quality=read("quality")
    assert replay["step"]==quality["step"]==chosen[0]
    assert len(replay["rows"])==len(quality["rows"])==quality["n"]==89
    assert max(abs(i-j) for u,v in zip(a["rows"],replay["rows"]) for i,j in zip(u,v))<.001
    check=means(quality["rows"])
    assert abs(check[0]-chosen[1])<.001 and abs(check[1]-chosen[2])<.0001
    clean=means([v for i,v in enumerate(a["rows"]) if i not in excluded])
    assert all(math.isfinite(quality["metrics"][k]) for k in ("uiqm","uciqe","niqe","uranker","entropy"))
    with (root/"history.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow(["step","PSNR","SSIM","MSE255","score"])
        out.writerows(history)
    print("selected",chosen,"rechecked",check,"excluding overlap",89-len(excluded),clean)
    print(quality["metrics"],quality["clipping"])
    return chosen

if __name__=="__main__":
    import sys
    verify(sys.argv[1] if len(sys.argv)>1 else Path(__file__).parent)
