"""Check original-list counts, all validation rows and cross-fitted calibration."""
import math
import statistics
from pathlib import Path
from check_locked_rows import read, check

def verify_scale(alpha, n):
    stats = alpha["stats"]
    if len(stats) != n or not all(math.isfinite(a) and math.isfinite(b) and b >= 0 for a, b in stats):
        raise ValueError("Invalid calibration statistics")
    def fit(fold):
        a, b = zip(*(row for i, row in enumerate(stats) if i % 5 != fold))
        return min(1., max(0., sum(a) / max(sum(b), 1.e-12)))
    if alpha["folds"] != [fit(f) for f in range(5)] or alpha["deploy"] != fit(-1):
        raise ValueError("Incorrect calibration")

def audit_original(folder, domain, sizes):
    folder = Path(folder)
    train, val, test = sizes
    cfg = read(folder / "config.json")
    lock = read(folder / "locked.json")
    if (cfg != lock["config"] or cfg["domain"] != domain or cfg["protocol"] != "original-all"
            or (cfg["train"], cfg["val"]) != (train, val) or cfg["sel"] != list(range(val))):
        raise ValueError("Original split mismatch")
    records = []
    for step in range(1000, cfg["steps"] + 1, 1000):
        r = read(folder / f"val_{step:05d}.json")
        p, s, m = check(r, val)
        verify_scale(r["alpha"], val)
        if (r["step"] != step or r["n"] != val
                or not math.isclose(r["score"], p + 60*s - 0.004*m, abs_tol=1.e-7)):
            raise ValueError("Validation mismatch")
        records.append(r)
    best = max(records, key=lambda r: r["score"])
    replay = read(folder / "replay.json")
    p, s, m = check(replay, val)
    if not (best["step"] == lock["step"] == replay["step"]
            and best["score"] == lock["score"]
            and best["alpha"] == lock["alpha"] == replay["alpha"]
            and abs(p + 60*s - 0.004*m - best["score"]) < 0.001):
        raise ValueError("Selection mismatch")
    t = read(folder / "test.json")
    if not (t["domain"] == domain and t["n"] == test and t["step"] == best["step"]
            and t["seed"] == cfg["seed"] and t["hw"] == [256, 256]
            and t["alpha"] == lock["alpha"]["deploy"] and t["split"] == "test"):
        raise ValueError("Test metadata mismatch")
    return best["step"], check(t, test)
