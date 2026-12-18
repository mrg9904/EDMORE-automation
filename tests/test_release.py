"""Verify the controller snapshot and the published local evaluation table."""
import csv
import hashlib
from collections import Counter
from pathlib import Path
from statistics import mean, median

import cv2

ROOT = Path(__file__).resolve().parents[1]


def test_controller_bytes():
    lines = (ROOT / "SOURCES.sha256").read_text(encoding="utf-8").splitlines()
    expected = {name: digest for digest, name in (line.split() for line in lines)}
    assert len(expected) == 26
    assert {"solution.py", "illumination.py", "probe_lock.py", "alpha_index.py", "axis_balance.py", "tracked_zones.py", "screen_focus.py",
            "tilt_tracking.py"} <= set(expected)
    assert {p.name for p in ROOT.glob("*.py")} == set(expected)
    for name, digest in expected.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


def test_v70r_validation_and_entry_point():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert hashlib.sha256((ROOT / "SOURCES.sha256").read_bytes()).hexdigest() in readme
    assert "EDMORE-automation/solution.py" in readme
    with (ROOT / "docs/v70r-validation.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    starts = {(r["sample"], r["seed"]) for r in rows}
    assert len(starts) == 24 and len(rows) == 72
    assert len({r["sample"] for r in rows}) == 8
    for offset, score, positives in [(0, 84.38, 24), (-10, 79.28, 23), (10, 84.01, 24)]:
        group = [r for r in rows if int(r["beta_z_um"]) == offset]
        assert len(group) == 24 and {(r["sample"], r["seed"]) for r in group} == starts
        assert round(mean(float(r["score_100"]) for r in group), 2) == score
        assert sum(float(r["score_100"]) > 0 for r in group) == positives
    assert round(mean(float(r["score_100"]) for r in rows), 2) == 82.56
    assert sum(float(r["angle_mrad"]) <= 1 and float(r["defocus_error_nm"]) <= 10 for r in rows) == 69
    assert Counter(r["fields"] for r in rows) == {"1": 68, "2": 4}
    assert all(r["images"] == "1" and r["overexposed"] == r["damage_risk"] == "0" for r in rows)


def test_published_benchmark():
    with (ROOT / "docs/benchmark.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    samples = Counter(r["sample"] for r in rows)
    assert len(samples) == 8 and set(samples.values()) == {16}
    assert len({(r["sample"], r["base_seed"]) for r in rows}) == 128
    assert len({r["base_seed"] for r in rows}) == 16
    assert all(0 < float(r["score_100"]) <= 100 for r in rows)
    assert round(mean(float(r["score_100"]) for r in rows), 2) == 91.25
    assert round(median(float(r["optical_error_mrad"]) for r in rows), 4) == 0.0119
    assert all(r["overexposed"] == r["damage_risk"] == "0" for r in rows)
    examples = [r["sample"] for r in rows if r["example"] == "1"]
    assert Counter(examples) == Counter(samples.keys())
    for sample in examples:
        path = ROOT / "docs/images" / (sample + ".png")
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        assert image is not None and image.shape == (512, 512)


def test_tracking_batch_is_complete_and_separate_from_pilots():
    with (ROOT / "docs/tracked-tilt.csv").open(encoding="utf-8", newline="") as stream:
        trials = list(csv.DictReader(stream))
    batch = [t for t in trials if t["run_group"] == "uniform"]
    assert len({t["sample"] for t in batch}) == len(batch) == 8
    assert sorted(int(t["seed"]) for t in batch) == list(range(17400, 17408))
    for t in batch:
        assert float(t["beta_z_um"]) == 10 and t["fast"] == "True"
        assert float(t["max_beta_step_deg"]) <= 1.25
        assert int(t["wide_frames"]) >= int(t["beta_steps"])
        if t["error"]:
            assert float(t["score_100"]) == 0
        else:
            assert t["same_crystal"] == t["final_same"] == "True"
            assert t["over"] == t["damage"] == "0"
            assert float(t["max_wide_offset_pct"]) < 50


def test_optimization_batches_and_factor_analysis():
    from math import prod
    from experiments.compare_tilts import TABLE, changes, factors, paired

    with TABLE.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len({r["trial"] for r in rows}) == len(rows)
    for label, start in (("baseline", 17400), ("first_pass", 17400),
                         ("optimized", 17400), ("new_seeds", 21500), ("recheck", 21500)):
        batch = [r for r in rows if r["run_group"] == label]
        assert len({r["sample"] for r in batch}) == len(batch) == 8
        assert sorted(int(r["seed"]) for r in batch) == list(range(start, start + 8))
        for r in batch:
            assert float(r["beta_z_um"]) == 10 and r["fast"] == "True"
            assert int(r["survey_frames"]) <= int(r["diffraction_frames"])
            assert int(r["independent_pair"]) <= int(r["diffraction_frames"]) - int(r["survey_frames"])
            assert int(r["wide_consensus"]) <= int(r["beta_steps"])
            assert int(r["predictive_moves"]) <= int(r["beta_steps"]) + int(r["rollbacks"])
            assert int(r["wide_frames"]) >= int(r["beta_steps"])
            assert float(r["max_beta_step_deg"]) <= 1.25
            assert r["over"] == r["damage"] == "0"
            if r["error"]:
                assert float(r["score_100"]) == 0
                continue
            assert r["same_crystal"] == r["final_same"] == "True"
            # The scorer rounds focus to 0.1 nm, and timings here are profiled.
            assert abs(prod(factors(r)) * 100 - float(r["score_100"])) < .07
    for a, b in paired(rows):
        delta = (prod(factors(b)) - prod(factors(a))) * 100
        assert abs(sum(changes(a, b).values()) - delta) < 1.e-8
