"""Validate isolated train/validation runs against the same declared protocol."""
import math
from pathlib import Path
from validation_arms import audit
from check_locked_rows import read

def independent(folder, arms, domain, train, val, version, steps=12000):
    folder = Path(folder)
    grid = range(1000, steps+1, 1000)
    best, shared = audit(folder, arms, domain, val, grid)
    for key in arms:
        cfg = read(folder / key / "config.json")
        if cfg != dict(domain=domain, arm=key, train=train, val=val, seed=42,
                       steps=steps, batch=8, version=version, decay=7000):
            raise ValueError("Unexpected run configuration")
        if read(folder / key / "locked.json") != best[key]:
            raise ValueError("Selection mismatch")
    for i in grid:
        name = f"val_{i:05d}.json"
        merged = read(folder / name)
        for key in arms:
            r = read(folder / key / name)
            if r != merged[key]:
                raise ValueError("Export mismatch")
            errors = r.get("chroma_mae", [])
            if len(errors) != (0 if key == "rgb" else val) or any(
                    not math.isfinite(v) or v < 0 for v in errors):
                raise ValueError("Invalid auxiliary measurements")
    return best, shared
