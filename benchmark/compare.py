"""Compare two complete, separately locked UIEB validation runs."""
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev
from math import sqrt
from audit_d import verify


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))


def compare(old, new):
    cfg = read(new, "config")
    assert cfg.pop("decay") == 7000 and cfg == read(old, "config")
    assert read(old, "quality")["ids"] == read(new, "quality")["ids"]
    runs = []
    for d in (old, new):
        lock = read(d, "locked")
        result = read(d, "val_%05d" % lock["step"])
        assert abs(lock["score"] - result["score"]) < 1e-7
        runs.append(result)
    assert len(runs[0]["rows"]) == len(runs[1]["rows"]) == cfg["val"]
    print("Selected steps", [r["step"] for r in runs])
    for key in ("psnr", "ssim", "mse", "score"):
        x, y = [r[key] for r in runs]
        print(key, x, y, y-x)
    rows = []
    for j, (a,b) in enumerate(zip(runs[0]["rows"], runs[1]["rows"])):
        rows.append([j, j in cfg["duplicates"], *(v-u for u,v in zip(a,b))])
    with (new/"paired_delta.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index","overlap","delta_psnr","delta_ssim","delta_mse"])
        writer.writerows(rows)
    for group in [rows, [r for r in rows if not r[1]]]:
        ds = [r[2] for r in group]
        radius = 1.96*stdev(ds)/sqrt(len(ds))
        print("n, wins, mean, median, nominal interval",len(ds),sum(x>0 for x in ds),
              mean(ds),median(ds), mean(ds)-radius,mean(ds)+radius)
    for d, result in zip((old,new),runs):
        last = read(d,"val_12000")
        print(d.name, "final PSNR, drop", last["psnr"], result["psnr"]-last["psnr"])
        print(d.name, "NR proxy", read(d, "quality")["metrics"])
    with (new/"matched_steps.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step","old_psnr","new_psnr","delta_psnr","delta_score"])
        for i in range(1000,12001,1000):
            x,y=[read(d,"val_%05d" % i) for d in (old,new)]
            writer.writerow([i,x["psnr"],y["psnr"],y["psnr"]-x["psnr"],y["score"]-x["score"]])


if __name__=="__main__":
    import sys
    old,new=map(Path,sys.argv[1:])
    verify(new)
    compare(old,new)
