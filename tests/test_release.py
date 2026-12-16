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
    assert len(expected) == 20
    assert {"illumination.py", "probe_lock.py"} <= set(expected)
    assert {p.name for p in ROOT.glob("*.py")} == set(expected)
    for name, digest in expected.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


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
