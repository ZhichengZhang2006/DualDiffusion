"""Verify a single completed student submission before comparing methods."""
import csv
import sys
from scorecard import FIELDS

def verify(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError("Invalid columns")
        rows = list(reader)
    if len(rows) != 27:
        raise ValueError("Expected 27 results")
    from scorecard import COUNTS, CELLS, PAIRED, LOWER
    import math
    seen, locks, metadata = set(), {}, set()
    for row in rows:
        if set(row) != set(FIELDS) or any(not v or v != v.strip() for v in row.values()):
            raise ValueError("Malformed input")
        method, version, checkpoint, protocol, split, d, m, n, value = (
            row[k] for k in FIELDS)
        metadata.add((method, version, protocol))
        if split != "test" or (d,m) in seen or (d,m) not in CELLS or int(n) != COUNTS[d]:
            raise ValueError("Invalid split, duplicate, metric or sample count")
        seen.add((d,m))
        v = float(value)
        if not math.isfinite(v) or (m in LOWER and v < 0) or (m == "SSIM" and abs(v)>1):
            raise ValueError("Invalid score")
        source = d if d in PAIRED else "UIEB"
        if locks.setdefault(source,checkpoint) != checkpoint:
            raise ValueError("Inconsistent checkpoint")
    if len(metadata) != 1 or set(CELLS) != seen:
        raise ValueError("Mixed or incomplete submission")
    print("All 27 entries present. No ranking inferred.")

if __name__ == "__main__":
    verify(sys.argv[1])
