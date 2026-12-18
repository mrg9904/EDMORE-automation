"""Generate an offline comparison of the recorded runs, with no server or network."""
import argparse
from collections import Counter
import json
from pathlib import Path

if __package__:
    from .compare_generalization import (current_pairs, followups, harmonic_atomic, harmonic_study,
                                         interval, pairs, records, study)
else:
    from compare_generalization import (current_pairs, followups, harmonic_atomic, harmonic_study,
                                        interval, pairs, records, study)

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("generalization.template.html")
OUTPUT = ROOT / "outputs" / "zone-axis-comparison.html"
VERSIONS = {
    "matched": ("baseline", "candidate"),
    "detail": ("baseline", "candidate"),
    "replication": ("baseline", "candidate"),
    "direct": ("baseline", "guarded"),
    "fresh": ("candidate", "guarded"),
    "offset": (None, "candidate"),
    "new": (None, "experimental"),
    "new_auto": (None, "experimental"),
    "current": ("baseline", "experimental"),
}


def payload(rows):
    """Preserve the signed measurements and attach intervals for complete panels."""
    if not rows:
        raise ValueError("No records")
    if any(r["cohort"] not in VERSIONS for r in rows):
        raise ValueError("Unrecognized experiment")
    intervals = {}
    for group, versions in VERSIONS.items():
        subset = [r for r in rows if r["cohort"] == group]
        if not subset:
            continue
        if versions[0] is None:
            keys = {(r["sample"], int(r["seed"]), float(r["beta_z_um"])) for r in subset}
            if len(keys) != len(subset) or any(r["controller"] != versions[1] for r in subset):
                raise ValueError(f"Unexpected stress or validation trial in {group}")
            continue
        matched = pairs(subset, versions=versions)
        for height in ["all", *sorted({float(a["beta_z_um"]) for a, _ in matched})]:
            selected = [(a, b) for a, b in matched
                        if height == "all" or float(a["beta_z_um"]) == height]
            counts = Counter((float(a["beta_z_um"]), int(a["base_seed"])) for a, _ in selected)
            if set(counts.values()) != {8}:
                raise ValueError("Missing specimen within a seed")
            if group in ("matched", "direct", "fresh") and min(Counter(h for h, seed in counts).values()) >= 2:
                label = height if height == "all" else f"{height:g}"
                intervals[group + "/" + label] = [round(v, 3) for v in interval(selected)]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    return dict(fields=fields, rows=[[r.get(k, "") for k in fields] for r in rows], intervals=intervals,
                versions=VERSIONS.copy())


def render(rows):
    template = TEMPLATE.read_text(encoding="utf-8")
    assert template.count("{{analysis_json}}") == 1
    encoded = json.dumps(payload(rows), separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return template.replace("{{analysis_json}}", encoded.replace("<", r"\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Use a custom CSV in place of the checked studies")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.data:
        rows = records(args.data)
    else:
        rows = study()
        for group in followups(rows).values():
            rows.extend(r for pair in group for r in pair)
        rows.extend(harmonic_study()["new"])
        rows.extend(harmonic_atomic()["new_auto"])
        rows.extend(r for pair in current_pairs() for r in pair)
    page = render(rows)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(page, encoding="utf-8")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
