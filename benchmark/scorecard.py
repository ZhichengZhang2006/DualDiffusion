"""Audit a final, protocol-matched table. No training or checkpoint selection."""
import argparse
import csv
import json
import math
from collections import defaultdict

PAIRED = ("UIEB", "UFO-120", "LSUI", "EUVP-s", "EUVP-d")
UNPAIRED = ("C60", "EUVP", "U45")
COUNTS = dict(zip(PAIRED + UNPAIRED, (89, 120, 428, 219, 555, 60, 330, 45)))
FR = ("PSNR", "SSIM", "MSE")
NR = ("UIQM", "UCIQE", "NIQE", "URanker")
LOWER = {"MSE", "NIQE"}
CELLS = [(d, m) for domains, metrics in [(PAIRED, FR), (UNPAIRED, NR)]
         for d in domains for m in metrics]
FIELDS = "method version checkpoint protocol split dataset metric n value".split()
# Minimum FR wins, worst FR rank, minimum NR top-3, minimum NR wins, worst NR rank.
TARGETS = {"stage": (13, 2, 9, 5, 5), "expected": (14, 2, 11, 6, 4),
           "ideal": (15, 1, 12, 9, 3)}


def targets(fr, nr):
    if len(fr) != 15 or len(nr) != 12 or any(
            type(x) is not int or x < 1 for x in fr + nr):
        raise ValueError("Expected 15 paired and 12 unpaired positive ranks")
    top3 = sum(x <= 3 for x in nr)
    levels = {}
    for label, (fw, fm, nt, nw, nm) in TARGETS.items():
        paired = fr.count(1) >= fw and max(fr) <= fm
        unpaired = top3 >= nt and nr.count(1) >= nw and max(nr) <= nm
        levels[label] = dict(paired=paired, unpaired=unpaired, both=paired and unpaired)
    return dict(paired_wins=fr.count(1), paired_worst=max(fr), unpaired_top3=top3,
                unpaired_wins=nr.count(1), unpaired_worst=max(nr), targets=levels)


def evaluate(rows, candidate, roster):
    if (len(roster) < 6 or len(set(roster)) != len(roster)
            or candidate not in roster or any(not m.strip() for m in roster)):
        raise ValueError("List the candidate and at least five distinct controls")
    values = defaultdict(dict)
    metadata = {}

    def consistent(key, value):
        if metadata.setdefault(key, value) != value:
            raise ValueError("Inconsistent " + str(key))

    for i, row in enumerate(rows, 2):
        if set(row) != set(FIELDS) or any(not row[k] or not row[k].strip() for k in FIELDS):
            raise ValueError(f"Invalid columns or blank at line {i}")
        method, version, ckpt, protocol, split, d, metric, n, v = (
            row[k].strip() for k in FIELDS)
        key = (d, metric)
        if split != "test" or method not in roster or key not in CELLS or method in values[key]:
            raise ValueError(f"Unexpected or duplicate observation at line {i}")
        n, v = int(n), float(v)
        if n != COUNTS[d] or not math.isfinite(v) or (metric in LOWER and v < 0) or (
                metric == "SSIM" and not -1 <= v <= 1):
            raise ValueError(f"Invalid value or sample count at line {i}")
        consistent("protocol", protocol)
        consistent(("n", d), n)
        consistent(("version", method), version)
        source = d if d in PAIRED else "UIEB"
        consistent(("checkpoint", method, source), ckpt)
        values[key][method] = v
    ranks = {}
    for key in CELLS:
        cell = values[key]
        if set(cell) != set(roster):
            raise ValueError(f"Incomplete comparison for {key}")
        sign = -1 if key[1] in LOWER else 1
        # Give a tied method the last position in its tie group.
        ranks["/".join(key)] = sum(sign * v >= sign * cell[candidate] for v in cell.values())
    ordered = list(ranks.values())
    return dict(candidate=candidate, version=metadata[("version", candidate)],
                protocol=metadata["protocol"], roster=roster, ranks=ranks,
                **targets(ordered[:15], ordered[15:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("candidate")
    parser.add_argument("roster", nargs="+", help="Include the candidate")
    args = parser.parse_args()
    with open(args.csv, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            parser.error("Expected " + ",".join(FIELDS))
        print(json.dumps(evaluate(reader, args.candidate, args.roster), indent=2))
