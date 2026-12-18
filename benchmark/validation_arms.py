"""Check independent validation selection for each arm and a shared-step comparison."""
import math
import statistics
from pathlib import Path
from check_locked_rows import read, check

def validate(record, step, n):
    if record["step"] != step or record["n"] != n:
        raise ValueError("Invalid validation step or count")
    p, s, m = check(record, n)
    if abs(record["score"] - (p + 60*s - .004*m)) > 1.e-6:
        raise ValueError("Score mismatch")

def audit(folder, arms, domain, n, steps):
    folder = Path(folder)
    records = []
    for i in sorted(steps):
        a = read(folder / f"val_{i:05d}.json")
        if set(a) != set(arms):
            raise ValueError("Incorrect set of arms")
        for r in a.values():
            validate(r, i, n)
        records.append(a)
    best = read(folder / "locked.json")
    shared = max(records, key=lambda a: a[arms[0]]["score"])
    for key in arms:
        r = best[key]
        if r != max((a[key] for a in records), key=lambda v: v["score"]):
            raise ValueError("Incorrect checkpoint for " + key)
        repeat = read(folder / (key + ".json"))
        validate(repeat, r["step"], n)
        if abs(repeat["score"] - r["score"]) >= .001:
            raise ValueError("Replay mismatch")
        quality = read(folder / (key + "_quality.json"))
        if (quality["step"] != r["step"] or quality["domain"] != domain
                or quality["arm"] != key or quality["split"] != "val"
                or quality["n"] != n or len(quality["rows"]) != n):
            raise ValueError("Incorrect validation quality data")
        for field in ("uiqm", "uciqe", "niqe", "uranker", "entropy", "black", "white"):
            value = statistics.mean(item[field] for item in quality["rows"])
            if not math.isfinite(value) or not math.isclose(value, quality["mean"][field], abs_tol=1.e-8):
                raise ValueError("Quality mismatch for " + field)
    return best, shared
