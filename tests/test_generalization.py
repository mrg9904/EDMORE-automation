"""Reproducibility checks for the post-run comparison, outside the solver."""
import pytest

from experiments.compare_generalization import (comparison_summary, contributions, interval, metrics,
                                                pairs, score_change)


def panel():
    rows = []
    for height, base, gain in [(0, 300, 0), (0, 310, 4), (10, 320, 8), (10, 330, 12)]:
        for i in range(8):
            for side in ["baseline", "candidate"]:
                rows.append(dict(cohort="matched", mode="meso", sample=str(i), seed=base+i,
                                 base_seed=base, beta_z_um=height, controller=side,
                                 initial_target="a", score_100=75 if side == "baseline" else 75+gain))
    return rows


def test_pairing_retains_stops_and_changes_of_particle():
    rows = panel()
    rows[1].update(score_100=0, initial_target="")
    rows[3].update(initial_target="b")
    compared = pairs(rows[::-1])
    assert len(compared) == 32
    summary = comparison_summary(compared)
    assert summary["same"] == 30 and summary["both"] == 31
    assert summary["change"] == pytest.approx(6 - 75/32)
    assert min(map(score_change, compared)) == -75


def test_reject_mismatched_keys_and_partial_seed_groups():
    rows = panel()
    with pytest.raises(ValueError, match="duplicate"):
        pairs(rows+rows[:1])
    with pytest.raises(ValueError, match="Unpaired"):
        pairs(rows[:-1])
    with pytest.raises(ValueError, match="eight"):
        interval(pairs(rows[:-2]))
    rows[1]["mode"] = "auto"
    with pytest.raises(ValueError, match="Unpaired"):
        pairs(rows)


def test_bootstrap_uses_whole_seed_groups_at_each_height():
    # Five distinct strata means are possible. The two extremes each occur
    # with probability 1/16 and therefore lie in the percentile interval.
    assert interval(pairs(panel())) == (4., 8.)


def test_zero_score_only_excluded_from_diagnostic_averages():
    valid = dict(error_mrad=.2, defocus_error_nm=-1.5, saved_distance_nm=1., offset_fraction=.1,
                 seconds=123., tilt_s=58., survey_frames=9, diffraction_frames=14,
                 wide_frames=7, score_100=90.)
    out = metrics([valid, dict(score_100=0.)])
    assert out["n"] == 2 and out["completed"] == 1 and out["score"] == 45.
    assert out["error_mrad"] == .2 and out["defocus_error_nm"] == 1.5
    out = metrics([valid, dict(valid, error_mrad=0., defocus_error_nm=0.)])
    assert out["error_mrad"] == .1 and out["defocus_error_nm"] == .75


def test_contributions_separate_failed_pairs_and_keep_all_denominators():
    row = dict(score_100=75., error="", error_mrad=0., defocus_error_nm=0.,
               seconds=600., offset_fraction=.05, over=0, damage=0)
    stop = dict(score_100=0.)
    cases = [(stop, row), (row, stop), (stop, stop), (row, dict(row, score_100=90., seconds=200.)),
             (row, dict(row, score_100=67.5, error_mrad=1.)),
             (row, dict(row, score_100=37.5, over=1))]
    values = contributions(cases)
    assert values["time"] == pytest.approx(2.5)
    assert values["orientation"] == pytest.approx(-1.25)
    assert values["recovered"] == -values["lost"] == 12.5
    assert values["camera_affected"] == -6.25
    assert values["rounding"] == pytest.approx(0.)
    assert sum(values.values()) == pytest.approx(sum(map(score_change, cases))/len(cases))


def test_duplicate_seed_specimen_is_not_an_eight_sample_comparison():
    compared = pairs(panel())
    compared[7] = compared[0]
    with pytest.raises(ValueError, match="duplicate"):
        interval(compared)


def test_plan_is_independent_of_results_and_binds_the_order():
    from experiments.compare_generalization import plan_hash
    rows = [dict(r, sample_id=r['sample'], trial=100+i, draw=1) for i,r in enumerate(panel())]
    before = plan_hash(rows)
    rows[2]["score_100"] = 0.
    assert plan_hash(rows) == before
    assert plan_hash(rows[::-1]) != before
    for key,value in [("controller","candidate"),("mode","auto"),("beta_z_um",-10)]:
        assert plan_hash([dict(rows[0], **{key:value})] + rows[1:]) != before
    rows[0]["base_seed"] += 1
    with pytest.raises(ValueError, match="Inconsistent"):
        plan_hash(rows)


def test_offline_report_keeps_all_rows_and_valid_intervals():
    from experiments.review_generalization import payload
    rows = panel()
    # One cluster per setting in the slower comparison cannot give a
    # seed-level confidence interval.
    detail = [dict(r, cohort="detail", mode="auto") for r in rows if r["base_seed"] in (300, 320)]
    offset = [dict(r, cohort="offset", beta_z_um=-15) for r in rows if r["controller"]=="candidate"]
    combined = rows + detail + offset
    result = payload(combined)
    assert result["intervals"] == {"matched/all":[4., 8.], "matched/0":[0., 4.],
                                   "matched/10":[8., 12.]}
    assert [dict(zip(result["fields"], values)) for values in result["rows"]] == combined


def test_offline_report_rejects_incomplete_and_duplicate_stress_records():
    from experiments.review_generalization import payload
    with pytest.raises(ValueError, match="No records"):
        payload([])
    with pytest.raises(ValueError, match="Missing specimen"):
        payload(panel()[2:])
    one=dict(panel()[1],cohort="offset")
    for bad in [[one,one],[dict(one,controller="baseline")]]:
        with pytest.raises(ValueError, match="stress"):
            payload(bad)


@pytest.mark.parametrize("group", ["new", "new_auto"])
def test_current_panels_show_only_fresh_starts_and_keep_zero_scores(group):
    from experiments.review_generalization import payload
    row = dict(panel()[1], cohort=group, controller="experimental", score_100=0,
               mode="auto" if group == "new_auto" else "meso")
    data = payload([row])
    assert data["versions"][group] == (None, "experimental")
    assert not data["intervals"]
    assert dict(zip(data["fields"], data["rows"][0])) == row
    for bad in ([row, row], [dict(row, controller="candidate")], [dict(row, cohort="selected")]):
        with pytest.raises(ValueError):
            payload(bad)


def test_followup_panels_compare_the_intended_controllers():
    from experiments.review_generalization import payload
    cohorts = {}
    for name, earlier in (("fresh", "candidate"), ("direct", "baseline")):
        cohort = [dict(r, cohort=name, controller=earlier if r["controller"] == "baseline" else "guarded")
                  for r in panel()]
        cohorts[name] = cohort
        assert payload(cohort)["versions"][name] == (earlier, "guarded")
        assert payload(cohort)["intervals"][name+"/all"] == [4., 8.]
        with pytest.raises(ValueError, match="Unexpected"):
            payload([dict(x, controller=earlier) for x in cohort])
    combined = panel() + cohorts["fresh"] + cohorts["direct"]
    combined[-1]["ambiguous_views"] = "7 9"
    data = payload(combined)
    assert "ambiguous_views" in data["fields"]
    assert len(data["rows"]) == len(combined)
    assert len(data["intervals"]) == 9


def test_pairing_requires_two_distinct_controllers():
    with pytest.raises(ValueError, match="two different"):
        pairs(panel(), versions=("baseline", "baseline"))


def test_html_embedding_cannot_end_the_data_element():
    from experiments.review_generalization import render
    row = dict(panel()[1], cohort="offset", error="</script><script>BAD()</script>")
    html = render([row])
    assert "{{analysis_json}}" not in html
    assert "</script><script>BAD()" not in html
    assert r"\u003c/script>\u003cscript>BAD()" in html
    with pytest.raises(ValueError):
        render([dict(row,score_100=float("nan"))])
