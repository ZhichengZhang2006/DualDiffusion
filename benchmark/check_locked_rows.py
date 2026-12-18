"""Audit paired per-image metrics and validation locks for one submitted version."""
import json
import math
import statistics
from pathlib import Path

def read(file):
    return json.loads(Path(file).read_text(encoding="utf-8"))

def check(record, n):
    rows = record["rows"]
    if len(rows) != n or n <= 0:
        raise ValueError("Incomplete image set")
    for p, s, m in rows:
        if not (-1 <= s <= 1 and 0 < m <= 65025 and math.isfinite(p)
                and abs(p + 10 * math.log10(m / 65025)) < 0.00003):
            raise ValueError("Invalid paired metrics")
    means = list(map(statistics.mean, zip(*rows)))
    for key, value in zip(("psnr", "ssim", "mse"), means):
        if not math.isclose(value, record[key], rel_tol=0, abs_tol=1e-6):
            raise ValueError("Inconsistent mean for " + key)
    return means

def audit(folder, domain, sizes, steps):
    """Validate the selection and report sensitivity to exact input overlap."""
    folder = Path(folder)
    train, val, test = sizes
    lock = read(folder / "locked.json")
    cfg = read(folder / "config.json")
    if (cfg != lock["config"] or cfg["domain"] != domain
            or (cfg["train"], cfg["val"]) != (train, val)):
        raise ValueError("Mismatched configuration")
    scores = {}
    for step in sorted(steps):
        v = read(folder / f"val_{step:05d}.json")
        p, s, m = check(v, val)
        if v["step"] != step or not math.isclose(p + 60*s - 0.004*m, v["score"], abs_tol=1e-7):
            raise ValueError("Invalid validation record")
        scores[step] = v["score"]
    best = max(scores, key=scores.get)
    replay = read(folder / "replay.json")
    p, s, m = check(replay, val)
    t = read(folder / "test.json")
    if not (best == lock["step"] == replay["step"] == t["step"]
            and scores[best] == lock["score"]
            and abs(p + 60*s - 0.004*m - scores[best]) < 0.001
            and t["domain"] == domain and t["seed"] == cfg["seed"]
            and t["split"] == "test" and t["hw"] == [256, 256] and t["n"] == test):
        raise ValueError("Selection or evaluation metadata mismatch")
    full = check(t, test)
    omit = set(t["duplicates"]["train"] + t["duplicates"]["val"])
    if not omit < set(range(test)):
        raise ValueError("Invalid overlap indices")
    keep = [r for i, r in enumerate(t["rows"]) if i not in omit]
    return best, full, len(keep), list(map(statistics.mean, zip(*keep)))
