"""Recalculate the comparison of paired development starts from the trial table."""
import csv
from itertools import permutations
from math import prod
from pathlib import Path
from statistics import mean


TABLE = Path(__file__).resolve().parents[1] / "docs" / "optimized-tilt.csv"
LABELS = ("focus", "time", "orientation")


def factors(row):
    if row["error"] or int(row["over"]) or int(row["damage"]) or float(row["offset_fraction"]) > .25:
        raise ValueError("Three-factor analysis requires successful, camera-safe runs")
    return (
        max(0., 1 - abs(float(row["defocus_error_nm"])) / 100),
        1 / (1 + float(row["seconds"]) / 1800),
        max(0., 1 - float(row["error_mrad"]) / 10),
    )


def changes(before, after):
    """Average marginal points over all six orders of factor replacement."""
    result = dict.fromkeys(LABELS, 0.)
    old, new = factors(before), factors(after)
    for order in permutations(range(len(old))):
        values = list(old)
        for i in order:
            prev = prod(values)
            values[i] = new[i]
            result[LABELS[i]] += (prod(values) - prev) * 100 / 6
    return result


def paired(rows):
    def batch(label):
        data = [r for r in rows if r["run_group"] == label]
        indexed = {(r["sample"], r["seed"], r["beta_z_um"], r["fast"]): r for r in data}
        if not data or len(indexed) != len(data):
            raise ValueError("Missing batch or duplicate starts")
        return indexed

    before, after = batch("baseline"), batch("optimized")
    if before.keys() != after.keys():
        raise ValueError("Starts differ between batches")
    return [(before[k], after[k]) for k in before]


if __name__ == "__main__":
    with TABLE.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    pairs = paired(rows)
    for label in ("baseline", "first_pass", "optimized", "new_seeds", "recheck"):
        batch = [r for r in rows if r["run_group"] == label]
        if not batch:
            continue
        score = mean(float(r["score_100"]) for r in batch)
        print(f"{label:16} {len(batch)} runs  {sum(bool(r['error']) for r in batch)} stops  {score:.2f} points")
    diffs = [changes(a, b) for a, b in pairs]
    print("Estimated change in points using the rounded factors")
    for label in LABELS:
        print(f"{label:16} {mean(d[label] for d in diffs):+.2f}")
    same = [a["sample"] for a, b in pairs if a["first_xy"] and a["first_xy"] == b["first_xy"]]
    print(f"Matching crystals across paired starts  {len(same)}/{len(pairs)}")
