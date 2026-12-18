"""Recompute the out-of-sample comparisons from the recorded trial table."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import fmean, median

if __package__:
    from .compare_tilts import changes
else:
    from compare_tilts import changes

TABLE = Path(__file__).resolve().parents[1] / "docs" / "generalization.csv"
PLAN_SHA256 = "fcd7ec0400885004b809f2cf16b6c8e7a272b0a3b7a774eb8fc9fef7bfa0b4ab"
REPLICATION = TABLE.with_name("atomic-replication.csv")
REPLICATION_SHA256 = "c8779e8f7044994e6d8d10a4ad6f9638c9da4e3013738dc5930558a13f82205f"
DIRECT_SHA256 = "fbfaa35930fc1131a4fb08facb7ca5ef5eb81c6b11e3b1e174574e6b7f61faa2"
FRESH_SHA256 = "4f75e33beab786fd7b55e2f673980a34aa59c67daac173965d4d67846756f1f0"
GUARDED = "a50718b42c7d780e5af41cec0935cca0175919dec837f0efe4344907d78dcd49"
HARMONICS = "c8fb7438e18018c3154a0dc8cb3c0c249e61e75649bb39d26c4a2178da3cf746"
HARMONIC_SHA256 = "b441741ae15ec3b48da842edfd93101768aa11189c3058974795a662882f7e02"
HARMONIC_ATOMIC_SHA256 = "f77af470deef9087131afb85acd67f01fb7c1ddec20f03b321c3ca651f8565cf"
CURRENT_SHA256 = "b9c5d79086b105d2f4e8e2e3a7f370fb6168f028f1433f6b56fbe8dd42439aac"
CONTROLLERS = {
    "baseline": "88e8a178f17430f091cbafbd3911466d8ae2f0464bc736e65eec43f525fd33c1",
    "candidate": "08989ada499aa9f052e44626f8ace6ea170dcaa9293ba022ab5b8ffe05f22983",
}


def records(path=TABLE):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plan_hash(rows):
    """Recreate the ordered test plan using only inputs and controller labels."""
    plan = []
    for r in rows:
        if r["mode"] not in ("meso", "auto"):
            raise ValueError("Unrecognized simulation mode")
        if int(r["base_seed"]) + int(r["sample_id"]) != int(r["seed"]):
            raise ValueError("Inconsistent specimen seed")
        spec = f"{int(r['sample_id'])},{int(r['seed'])},{float(r['beta_z_um']):g}"
        plan.append(dict(group=r["cohort"], role=r["controller"], draw=str(r["draw"]),
                         port=int(r["trial"]), spec=spec, fast=r["mode"] == "meso"))
    return hashlib.sha256((json.dumps(plan, indent=1) + "\n").encode()).hexdigest()


def study(primary=TABLE, replication=REPLICATION):
    """Check both declarations separately before combining the two tables."""
    main = records(primary)
    extra = records(replication)
    if plan_hash(main) != PLAN_SHA256 or plan_hash(extra) != REPLICATION_SHA256:
        raise ValueError("Trial inputs or order differ from the reserved comparisons")
    if {r["seed"] for r in main} & {r["seed"] for r in extra}:
        raise ValueError("Repeated specimen seeds in the replication")
    if list(main[0]) != list(extra[0]):
        raise ValueError("Incompatible trial columns")
    rows = main + extra
    if any(r["sources_sha256"] != CONTROLLERS[r["controller"]] for r in rows):
        raise ValueError("Unexpected controller snapshot")
    return rows


def pairs(rows, *, versions=("baseline", "candidate")):
    """Match on experimental input. Particle selection is a controller output."""
    before, after = versions
    if before == after:
        raise ValueError("Expected two different controllers")
    matched = defaultdict(dict)
    for r in rows:
        key = (r["cohort"], r["mode"], r["sample"], int(r["seed"]), float(r["beta_z_um"]))
        side = r["controller"]
        if side not in versions or side in matched[key]:
            raise ValueError(f"Unexpected controller or duplicate trial for {key}")
        matched[key][side] = r
    for key, trial in matched.items():
        if len(trial) != 2:
            raise ValueError(f"Unpaired trial for {key}")
    return [(t[before], t[after]) for t in matched.values()]


def followups(original):
    """Load new starts only. Keep targeted repeats and replay checks separate."""
    fresh = [r for r in records(TABLE.with_name("pole-validation.csv")) if r["cohort"] == "fresh"]
    direct = records(TABLE.with_name("direct-comparison.csv"))
    seen = {r["seed"] for r in original}
    expected = {**CONTROLLERS, "guarded": GUARDED}
    comparisons = {}
    for data, digest, first in ((fresh, FRESH_SHA256, "candidate"), (direct, DIRECT_SHA256, "baseline")):
        if plan_hash(data) != digest:
            raise ValueError("Input mismatch in follow-up study")
        if any(r["sources_sha256"] != expected[r["controller"]] for r in data):
            raise ValueError("Changed controller in follow-up study")
        starts = {r["seed"] for r in data}
        if seen & starts or len(starts) * 2 != len(data):
            raise ValueError("Repeated seeds in follow-up comparisons")
        seen.update(starts)
        comparisons[first] = pairs(data, versions=(first, "guarded"))
    return comparisons


def success(r):
    return float(r["score_100"]) > 0


def harmonic_study():
    """Check the v70 inputs and keep selected repeats out of the new-seed result."""
    rows = records(TABLE.with_name("harmonic-validation.csv"))
    if plan_hash(rows) != HARMONIC_SHA256:
        raise ValueError("Changed input to the single-row comparison")
    if any(r["sources_sha256"] != HARMONICS for r in rows):
        raise ValueError("Changed single-row controller")
    return {k: [r for r in rows if r["cohort"] == k] for k in ("new", "selected")}


def harmonic_atomic():
    """Keep the targeted atomic repeat separate from the eight new starts."""
    rows = records(TABLE.with_name("harmonic-atomic.csv"))
    if plan_hash(rows) != HARMONIC_ATOMIC_SHA256:
        raise ValueError("Changed inputs to the atomic check")
    if any(r["sources_sha256"] != HARMONICS for r in rows):
        raise ValueError("Changed atomic controller")
    return {k: [r for r in rows if r["cohort"] == k] for k in ("new_auto", "repeat_auto")}


def current_pairs():
    """Two separate base seeds for the baseline and the final controller."""
    rows = records(TABLE.with_name("current-comparison.csv"))
    if plan_hash(rows) != CURRENT_SHA256:
        raise ValueError("Changed inputs to the final comparison")
    expected = {"baseline": CONTROLLERS["baseline"], "experimental": HARMONICS}
    if any(r["sources_sha256"] != expected.get(r["controller"]) for r in rows):
        raise ValueError("Changed controller in the final comparison")
    return pairs(rows, versions=("baseline", "experimental"))


def metrics(rows):
    """All scores include zeroes. Diagnostic errors use positive scores."""
    completed = [r for r in rows if success(r)]
    result = dict(n=len(rows), completed=len(completed),
                  score=fmean(float(r["score_100"]) for r in rows))
    for field in ("error_mrad", "defocus_error_nm", "saved_distance_nm", "offset_fraction",
                  "seconds", "tilt_s", "survey_frames", "diffraction_frames", "wide_frames"):
        values = [abs(float(r[field])) for r in completed if r[field] not in ("", None)]
        result[field] = fmean(values) if values else None
        result["median_" + field] = median(values) if values else None
    return result


def score_change(pair):
    a, b = pair
    return float(b["score_100"]) - float(a["score_100"])


def contributions(comparison):
    """Separate newly positive or lost runs from factor changes on shared successes.

    Each sum uses the denominator of the complete comparison. The three
    physical factors come from the existing six-order decomposition. Keep
    rounding of the published defocus and wall time visible as a residual.
    """
    result = dict.fromkeys(("recovered", "lost", "time", "orientation", "focus",
                            "camera_affected", "rounding"), 0.)
    for a, b in comparison:
        delta = score_change((a, b))
        if not success(a) or not success(b):
            result["recovered" if success(b) else "lost"] += delta
        elif any(int(r["over"]) or int(r["damage"]) for r in (a, b)):
            result["camera_affected"] += delta
        else:
            effect = changes(a, b)
            for label, value in effect.items():
                result[label] += value
            result["rounding"] += delta - sum(effect.values())
    return {label: value / len(comparison) for label, value in result.items()}


def interval(comparison, *, repetitions=10000):
    """Paired percentile bootstrap. Keep eight specimens together in each draw."""
    by_start = defaultdict(dict)
    specimens = {a["sample"] for a, _ in comparison}
    for a, b in comparison:
        if a["base_seed"] != b["base_seed"]:
            raise ValueError("Unequal base seeds")
        group = by_start[(float(a["beta_z_um"]), int(a["base_seed"]))]
        if a["sample"] != b["sample"] or a["sample"] in group:
            raise ValueError("Unequal or duplicate specimens in seed group")
        group[a["sample"]] = score_change((a, b))
    strata = defaultdict(list)
    for (height, _), scores in by_start.items():
        if len(scores) != 8 or scores.keys() != specimens:
            raise ValueError("Each seed must cover all eight specimens")
        strata[height].append(fmean(scores.values()))
    if not strata or min(map(len, strata.values())) < 2:
        raise ValueError("At least two base seeds per height are needed")
    # Preserve the number of seeds at each height and retain paired differences.
    rng = Random(20261217)
    resampled = sorted(fmean(rng.choice(v) for v in strata.values() for _ in v)
                       for _ in range(repetitions))
    return resampled[int(.025 * repetitions)], resampled[int(.975 * repetitions)]


def comparison_summary(comparison):
    same = [(a, b) for a, b in comparison if a["initial_target"]
            and a["initial_target"] == b["initial_target"]]
    both = [(a, b) for a, b in comparison if success(a) and success(b)]
    return dict(n=len(comparison), wins=sum(score_change(p) > 0 for p in comparison),
                change=fmean(map(score_change, comparison)),
                same=len(same), same_change=fmean(map(score_change, same)) if same else None,
                both=len(both), both_change=fmean(map(score_change, both)) if both else None)


def report(rows):
    for group in ("matched", "offset", "detail", "replication"):
        data = [r for r in rows if r["cohort"] == group]
        if not data:
            continue
        print(group)
        for side in ("baseline", "candidate"):
            trials = [r for r in data if r["controller"] == side]
            if not trials:
                continue
            scores = metrics(trials)
            print(f"  {side:10} {scores['completed']}/{scores['n']} positive"
                  f"  mean {scores['score']:.2f}/100")
        if group == "offset":
            for h in sorted({float(r["beta_z_um"]) for r in data}):
                group_rows = [r for r in data if float(r["beta_z_um"]) == h]
                scores = metrics(group_rows)
                print(f"  {h:+5g} um  {scores['completed']}/{scores['n']} positive"
                      f"  mean {scores['score']:.2f}/100")
            continue
        matched = pairs(data)
        results = comparison_summary(matched)
        print(f"  delta {results['change']:+.2f} points"
              f"  {results['wins']}/{len(matched)} higher"
              f"  {results['same']} matching initial targets")
        print("  Mean point contributions over all pairs")
        for label, value in contributions(matched).items():
            print(f"    {label:16} {value:+.4f}")
        if group == "matched":
            lo, hi = interval(matched)
            print(f"  95% paired seed bootstrap interval  [{lo:+.2f}, {hi:+.2f}]")
            for height in sorted({float(x["beta_z_um"]) for x in data}):
                subset = [(a, b) for a, b in matched if float(a["beta_z_um"]) == height]
                diff = fmean(map(score_change, subset))
                lo, hi = interval(subset)
                print(f"  beta height {height:+g} um  {len(subset)} pairs  {diff:+.2f} points"
                      f"  95% interval [{lo:+.2f}, {hi:+.2f}]")
            for sample in sorted({a["sample"] for a, _ in matched}):
                subset = [(a, b) for a, b in matched if a["sample"] == sample]
                before, after = (metrics(v) for v in zip(*subset))
                print(f"  {sample:24} {before['completed']:2}/{len(subset)}"
                      f" {before['score']:6.2f}  ->  {after['completed']:2}/{len(subset)}"
                      f" {after['score']:6.2f}")
    auto = [r for r in rows if r["mode"] == "auto"]
    if {r["cohort"] for r in auto} == {"detail", "replication"}:
        print("Combined automatic resolution, descriptive")
        for h in [None, *sorted({float(r["beta_z_um"]) for r in auto})]:
            selected = [r for r in auto if h is None or float(r["beta_z_um"]) == h]
            matched = pairs(selected)
            before, after = (metrics(v) for v in zip(*matched))
            label = "all" if h is None else f"{h:+g} um"
            print(f"  {label:7} {len(matched)} pairs  {before['score']:6.2f} -> {after['score']:6.2f}"
                  f"  {after['score']-before['score']:+.2f} points")
    print("BM-Ceta totals")
    for field in ("ceta_acquisitions", "native_frames", "over", "damage"):
        print(f"  {field:20} {sum(int(r[field]) for r in rows)}")


if __name__ == "__main__":
    primary = study()
    report(primary)
    for earlier, matched in followups(primary).items():
        before, after = (metrics(v) for v in zip(*matched))
        lo, hi = interval(matched)
        delta = after["score"] - before["score"]
        print(f"Separate {earlier} vs guarded comparison, {len(matched)} pairs")
        print(f"  {before['score']:.2f} -> {after['score']:.2f}  {delta:+.2f}"
              f"  95% interval [{lo:+.2f}, {hi:+.2f}]")
        print(f"  Positive runs {before['completed']} -> {after['completed']}")
    print("Baseline vs v70, descriptive comparison with one base seed per height")
    comparison = current_pairs()
    for h in (None, 0, 10):
        selected = [(a, b) for a, b in comparison if h is None or float(a["beta_z_um"]) == h]
        before, after = (metrics(v) for v in zip(*selected))
        label = "all" if h is None else f"{h:+g} um"
        print(f"  {label:7} {len(selected)} pairs  {before['score']:.2f} -> {after['score']:.2f}"
              f"  {after['score']-before['score']:+.2f} points"
              f"  {before['completed']} -> {after['completed']} positive")
    for title, group in {**harmonic_study(), **harmonic_atomic()}.items():
        m = metrics(group)
        attempted = [r for r in group if r["signed_attempt"] == "True"]
        confirmed = sum(r["signed_verified"] == "True" for r in attempted)
        print(f"Separate v70 runs, {title}")
        print(f"  {m['completed']}/{len(group)} positive  mean {m['score']:.2f}/100")
        if attempted:
            print(f"  {confirmed}/{len(attempted)} additional checks confirmed")
        else:
            print("  Additional check not triggered")
