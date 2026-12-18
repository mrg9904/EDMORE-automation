"""Check the recorded experiments and the score independently of the controller."""
from collections import Counter
from math import isclose, prod
import re

from experiments.compare_generalization import (
    CONTROLLERS, GUARDED, HARMONICS, TABLE, contributions, current_pairs, followups, harmonic_atomic,
    harmonic_study, pairs,
    records, score_change, study, success,
)
from experiments.compare_tilts import factors


SAMPLES = ("Au_on_holey_carbon", "MgO_cubes_on_lacey", "MgO_small_cubes",
           "FeOx_core_shell", "nanotubes_on_lacey", "needles_on_holey",
           "Ag_nanoprisms", "MgO_Au_ZnO_powder")


def test_held_out_design_and_all_input_pairs():
    rows = study()
    assert len({r["trial"] for r in rows}) == len(rows) == 576
    assert len({r["seed"] for r in rows}) == 320
    assert len({r["base_seed"] for r in rows}) == 40
    assert all(r["sample"] == SAMPLES[int(r["sample_id"])] for r in rows)
    for cohort, n in (("matched", 192), ("detail", 16), ("replication", 48)):
        data = [r for r in rows if r["cohort"] == cohort]
        compared = pairs(data)
        assert len(compared) == n
        assert Counter(a["sample"] for a, b in compared) == dict.fromkeys(SAMPLES, n // 8)
        assert Counter(float(a["beta_z_um"]) for a, b in compared) == {0.: n // 2, 10.: n // 2}
        expected = sum(map(score_change, compared)) / n
        assert isclose(sum(contributions(compared).values()), expected, abs_tol=1.e-7)
    extra = [r for r in rows if r["cohort"] == "offset"]
    assert len(extra) == 64 and all(r["controller"] == "candidate" for r in extra)
    assert Counter(float(r["beta_z_um"]) for r in extra) == dict.fromkeys(
        (-20., -15., -10., -5., 2.5, 5., 15., 20.), 8)


def check_record(r):
    assert 0 <= float(r["score_100"]) <= 100
    assert bool(r["error"]) != success(r)
    assert int(r["survey_frames"]) <= int(r["diffraction_frames"])
    assert float(r["max_beta_step_deg"]) <= 1.250001
    assert int(r["beta_steps"]) + int(r["fine_beta_steps"]) == int(r["observed_steps"])
    assert int(r["beta_steps"]) == int(r["steps_render_matched"])
    assert int(r["beta_steps"]) == int(r["linked_wide_steps"])
    assert int(r["fine_beta_steps"]) == int(r["linked_direct_steps"])
    assert int(r["beta_readback_changes"]) >= int(r["observed_steps"])
    assert float(r["max_abs_beta_deg"]) <= 29.000001
    assert float(r["max_readback_step_deg"]) <= 1.25065
    assert int(r["wide_frames"]) == int(r["wide_renders_matched"])
    assert int(r["native_frames"]) >= int(r["ceta_acquisitions"])
    assert r["over"] == r["damage"] == "0"
    assert float(r["max_full_well_fraction"]) <= 1
    assert float(r["peak_rate"]) <= 100000
    if r["height_beta_span_deg"]:
        assert float(r["height_beta_span_deg"]) < 1.e-7
    if int(r["images"]):
        assert int(r["images"]) == 1
        assert re.fullmatch("[0-9a-f]{64}", r["hrtem_sha256"])
        assert 0. < float(r["pixel_nm"]) < .2 and float(r["hrtem_std"]) > 0
        assert r["image_lod"] == ("atomic" if r["mode"] == "auto" else "meso")
        assert float(r["hrtem_render_overlap_s"]) <= float(r["hrtem_span_s"])
        assert float(r["render_overlap_s"]) <= float(r["event_span_s"]) <= float(r["seconds"]) + .055
    else:
        assert not r["hrtem_sha256"] and not success(r)
    if success(r):
        assert r["evaluator_found"] == "True" and float(r["offset_fraction"]) <= .25
        # The evaluator prints focus and elapsed time with one decimal place.
        assert abs(100 * prod(factors(r)) - float(r["score_100"])) < .055
        if r["validated_identity"] == "True" and r["target_error_mrad"]:
            assert abs(float(r["target_error_mrad"]) - float(r["error_mrad"])) < 1.e-6
            assert abs(float(r["final_target_fraction"]) - float(r["offset_fraction"])) < 1.e-6
    if r["nearest_uvw"]:
        for name, flag in (("nearest_uvw", "official_nearest_inside_safe_set"),
                           ("invariant_uvw", None), ("chosen_uvw", "chosen_invariant")):
            u, v, w = map(int, r[name].split())
            assert 1 <= max(abs(u), abs(v), abs(w)) <= 3
            invariant = r["hexagonal_basis"] == "False" or abs(u-v) <= 3
            assert invariant == (r[flag] == "True" if flag else True)
        gap = float(r["invariant_nearest_mrad"]) - float(r["initial_nearest_mrad"])
        assert gap >= -1.e-6
        assert abs(float(r["chosen_axis_extra_mrad"]) - float(r["invariant_gap_mrad"]) - gap) < 1.e-6


def test_held_out_measurements():
    for r in study():
        try:
            check_record(r)
        except (AssertionError, ValueError, KeyError) as error:
            raise AssertionError(f"Check trial {r['trial']}") from error


def test_separate_official_cli_comparisons():
    rows = records(TABLE.with_name("official-comparison.csv"))
    groups = {(r["mode"], int(r["base_seed"]), float(r["beta_z_um"])) for r in rows}
    assert {("meso", 2026, 0.), ("meso", 2026, 10.), ("auto", 2026, 0.)} <= groups
    assert len(rows) == 16 * len(groups)
    assert len({r["experiment"] for r in rows}) == 2 * len(groups)
    assert {r["seed"] for r in study()}.isdisjoint(r["seed"] for r in rows)
    for mode, start, height in groups:
        for role, digest in CONTROLLERS.items():
            block = [r for r in rows if r["mode"] == mode and int(r["base_seed"]) == start
                     and float(r["beta_z_um"]) == height and r["role"] == role]
            assert len(block) == 8 and len({r["experiment"] for r in block}) == 1
            for i, r in enumerate(block):
                assert r["sample"] == SAMPLES[i] and int(r["seed"]) == start+i
                assert r["sources_sha256"] == digest
                assert 0 <= float(r["score_100"]) <= 100
                assert r["over"] == r["damage"] == "0"
                if not success(r):
                    continue
                assert r["found"] == "True" and r["images"] == "1" and not r["error"]
                assert re.fullmatch("[0-9a-f]{64}", r["hrtem_sha256"])
                assert float(r["offset_fraction"]) <= .25
                assert 0 < float(r["pixel_nm"]) < .2
                score = 100 * max(0., 1-float(r["angle_mrad"])/10)
                score *= max(0., 1-abs(float(r["focus_error_nm"]))/100)
                score /= 1 + float(r["seconds"])/1800
                assert abs(score - float(r["score_100"])) < .055


def test_distinct_pole_comparison_keeps_targeted_checks_separate():
    rows = records(TABLE.with_name("pole-validation.csv"))
    assert len({r["trial"] for r in rows}) == len(rows) == 75
    assert Counter(r["cohort"] for r in rows) == {"targeted": 8, "fresh": 64, "recheck": 3}
    for r in rows:
        assert r["sources_sha256"] == {"guarded": GUARDED, "candidate": CONTROLLERS["candidate"]}[r["controller"]]
        check_record(r)
        if r["ambiguous_views"]:
            assert r["controller"] == "guarded"
            if success(r):
                assert max(map(int, r["ambiguous_views"].split())) < int(r["survey_frames"])
    fresh = [r for r in rows if r["cohort"] == "fresh"]
    assert {r["seed"] for r in fresh}.isdisjoint(r["seed"] for r in study())
    assert len({r["base_seed"] for r in fresh}) == 4
    for role in ("candidate", "guarded"):
        group = [r for r in fresh if r["controller"] == role]
        assert Counter(r["sample"] for r in group) == dict.fromkeys(SAMPLES, 4)
        assert Counter(float(r["beta_z_um"]) for r in group) == {0.: 16, 10.: 16}
    assert len(pairs(fresh, versions=("candidate", "guarded"))) == 32
    targeted = [r for r in rows if r["cohort"] == "targeted" and r["seed"] == "2026"]
    assert len(targeted) == 2 and len({r["initial_target"] for r in targeted}) == 1
    for r in targeted:
        assert r["ambiguous_views"] == "7 9 11 13"
        assert int(r["survey_frames"]) == 15 and int(r["diffraction_frames"]) == 19
        assert r["identity_consistent"] == "True" and float(r["error_mrad"]) < .2


def test_replayed_surveys_have_the_original_estimates():
    actual = {r["trial"]: r for r in study() if r["controller"] == "candidate" and success(r)}
    rows = records(TABLE.with_name("indexing-replay.csv"))
    assert len(rows) == len(actual) and {r["trial"] for r in rows} == set(actual)
    for r in rows:
        original = actual[r["trial"]]
        assert (r["sample"], r["seed"]) == (original["sample"], original["seed"])
        assert r["matches_phase"] == "True" and float(r["error_mrad"]) < 1.e-6
        assert r["decision"] in {"unchanged", "repeat", "different fit"}


def test_paired_followups_do_not_reuse_a_start():
    groups = followups(study())
    for role, size in (("candidate", 32), ("baseline", 64)):
        group = groups[role]
        assert len(group) == size
        assert Counter(old["sample"] for old, new in group) == dict.fromkeys(SAMPLES, size//8)
        assert Counter(float(old["beta_z_um"]) for old, new in group) == {0.: size//2, 10.: size//2}
        assert len({old["base_seed"] for old, new in group}) == size//8
        for old, new in group:
            assert (old["controller"], new["controller"]) == (role, "guarded")
            check_record(old)
            check_record(new)
            assert new["mode"] == old["mode"] == "meso"


def test_updated_controller_official_runs():
    rows = records(TABLE.with_name("pole-command.csv"))
    other = records(TABLE.with_name("official-comparison.csv"))
    def inputs(r):
        return r["mode"], int(r["seed"]), r["sample"], float(r["beta_z_um"])
    assert len(rows) == len(set(map(inputs, rows))) == 32
    assert set(map(inputs, rows)) == set(map(inputs, other))
    assert len(rows) == 8 * len({r["experiment"] for r in rows})
    for block in {r["experiment"] for r in rows}:
        subset = [r for r in rows if r["experiment"] == block]
        assert tuple(x["sample"] for x in subset) == SAMPLES
        assert all(r["sources_sha256"] == GUARDED and r["role"] == "guarded" for r in subset)
        assert all(r["over"] == r["damage"] == "0" for r in subset)
        for r in subset:
            assert 0 <= float(r["score_100"]) <= 100
            if success(r):
                assert r["images"] == "1" and r["found"] == "True"
                assert re.fullmatch("[0-9a-f]{64}", r["hrtem_sha256"])
                score = 100 * max(0., 1-float(r["angle_mrad"])/10)
                score *= max(0., 1-abs(float(r["focus_error_nm"]))/100)
                score /= 1 + float(r["seconds"])/1800
                assert abs(score - float(r["score_100"])) < .055


def test_single_row_validation_keeps_selected_weak_arrivals_separate():
    groups = harmonic_study()
    original = study()
    seen = {r["seed"] for r in original}
    for cases in followups(original).values():
        seen.update(a["seed"] for a, b in cases)
    latest = groups["new"]
    assert len(latest) == len(groups["selected"]) == 16
    assert len({r["seed"] for r in latest}) == 16
    assert seen.isdisjoint(r["seed"] for r in latest)
    assert Counter(r["sample"] for r in latest) == dict.fromkeys(SAMPLES, 2)
    assert Counter(float(r["beta_z_um"]) for r in latest) == {0.: 8, 10.: 8}
    for group in groups.values():
        for row in group:
            check_record(row)
            if row["signed_attempt"] == "False":
                assert row["signed_verified"] == "False" and row["new_frames"] == "0"
                continue
            assert int(row["orders"]) >= 2
            assert float(row["max_new_leg_deg"]) <= 20.001
            assert float(row["beta_span_deg"]) <= .0012
            if row["signed_verified"] != "True":
                assert not success(row)
                continue
            assert int(row["new_frames"]) in (3, 5)
            assert float(row["dominant_min"]) >= 1500.
            assert float(row["max_opposite_ratio"]) <= 1/1.3
            assert row["close_match"] == "True"
            assert float(row["return_error_mrad"]) < .02
            assert abs(float(row["positive_deg"]) - float(row["negative_deg"])) >= .17


def test_atomic_images_with_the_current_controller():
    cases = harmonic_atomic()
    original = study()
    used = {r["seed"] for r in original}
    for group in followups(original).values():
        used.update(a["seed"] for a, b in group)
    used.update(r["seed"] for group in harmonic_study().values() for r in group)
    fresh, repeat = cases["new_auto"], cases["repeat_auto"]
    assert Counter(r["sample"] for r in fresh) == dict.fromkeys(SAMPLES, 1)
    assert len({r["seed"] for r in fresh}) == 8
    assert used.isdisjoint(r["seed"] for r in fresh)
    assert len(repeat) == 1 and repeat[0]["seed"] == "345663"
    for r in fresh + repeat:
        assert r["mode"] == "auto" and float(r["beta_z_um"]) == 10.
        assert r["controller"] == "experimental"
        check_record(r)
        if r["signed_verified"] == "True":
            assert r["signed_attempt"] == "True" and r["close_match"] == "True"
            assert int(r["new_frames"]) in (3, 5)
            assert float(r["beta_span_deg"]) <= .0012
            assert float(r["max_new_leg_deg"]) <= 20.001


def test_single_row_official_run_uses_the_current_controller():
    rows = records(TABLE.with_name("harmonic-command.csv"))
    assert tuple(r["sample"] for r in rows) == SAMPLES
    for i, r in enumerate(rows):
        assert r["sources_sha256"] == HARMONICS
        assert r["mode"] == "meso" and int(r["seed"]) == 2026 + i
        assert float(r["beta_z_um"]) == 0.
        assert r["over"] == r["damage"] == "0"
        if success(r):
            assert r["found"] == "True" and r["images"] == "1"
            assert re.fullmatch("[0-9a-f]{64}", r["hrtem_sha256"])
            score = 100 * max(0., 1-float(r["angle_mrad"])/10)
            score *= max(0., 1-abs(float(r["focus_error_nm"]))/100)
            score /= 1 + float(r["seconds"])/1800
            assert abs(score - float(r["score_100"])) < .055


def test_current_comparison_is_independent_of_earlier_tests():
    original = study()
    used = {r["seed"] for r in original}
    for group in followups(original).values():
        used.update(a["seed"] for a, b in group)
    for groups in (harmonic_study(), harmonic_atomic()):
        used.update(r["seed"] for group in groups.values() for r in group)
    compared = current_pairs()
    assert len(compared) == 16 and len({a["seed"] for a, b in compared}) == 16
    assert used.isdisjoint(a["seed"] for a, b in compared)
    for h in (0, 10):
        subset = [a for a, b in compared if float(a["beta_z_um"]) == h]
        assert Counter(a["sample"] for a in subset) == dict.fromkeys(SAMPLES, 1)
        assert len({a["base_seed"] for a in subset}) == 1
    for a, b in compared:
        assert (a["controller"], b["controller"]) == ("baseline", "experimental")
        assert a["mode"] == b["mode"] == "meso"
        check_record(a)
        check_record(b)
