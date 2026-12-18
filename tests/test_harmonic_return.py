"""Validate independent evidence and the return to the original row at held beta."""
import numpy as np
import pytest

import tracked_zones as zones


def trial(case, beta):
    pole = np.radians([3., beta])
    axis = np.array([9., .5, 0.])
    test = np.array([.4, 11., 2.8])
    if case == "parallel":
        test = np.array([10., .55, 0.])
    if case == "too_far":
        test[2] = 5.
    orders = np.array([axis, -axis, 2*axis, -2*axis])
    g = np.vstack((orders, test, -test)) @ zones.rot(*pole)
    indexed = np.c_[g[[0, 2, 4]], [22000., 16000., 20000.]]
    first = np.c_[orders[:, :2], np.full(4, 5600.)]
    settings = dict(matched_views=9, fraction=.81, flux=.92)
    log = dict(fits=[settings], balance=dict(accepted=case != "no_balance"))
    if case == "weak_secondary":
        indexed[2, -1] = 1000.
    elif case == "mismatch":
        indexed[2, 2] += 1.
    elif case == "two_only":
        indexed = indexed[:2]
    elif case == "weak_mate":
        first[3, 2] = 800.
    elif case == "no_mate":
        first = first[:3]
    elif case == "weak_survey":
        settings["fraction"] = .2
    elif case == "low_flux":
        settings["flux"] = .1
    elif case == "few_views":
        settings["matched_views"] = 6
    calls = []

    def acquire(goal, kind):
        calls.append(kind)
        assert goal[1] == pole[1]
        assert abs(goal[0] - pole[0]) <= np.deg2rad(20.)
        actual = goal.copy()
        if kind == "harmonic_return":
            np.testing.assert_allclose(goal, pole)
            if case == "return_moved":
                actual[0] += .0001
            return actual, first[:2] if case == "lost_order" else first
        assert kind == "signed_bragg"
        # A genuinely independent reflection outside the short routine sweep.
        assert abs(goal[0] - pole[0]) > np.deg2rad(12.)
        v = zones.rot(*goal) @ g[4]
        if case == "beta_moved":
            actual[1] += .003
        if case == "missing" and len(calls) > 1:
            return actual, np.empty((0, 3))
        sign = 1. if case == "no_reversal" else -np.sign(v[2])
        pos = sign*v[:2]
        if case == "wrong_location":
            pos[1] += .4
        return actual, np.array([[*pos, 1400. if case == "dim" else 9000.],
                                 [*(-pos), 8900. if case == "flat" else 300.]])

    def run():
        return zones.confirm_harmonics(first, pole, g, indexed, acquire, log)

    return run, log, calls, pole


@pytest.mark.parametrize("beta", [-19., 0., 16.5])
def test_held_beta_uses_two_signed_views_and_rechecks_the_initial_orders(beta):
    run, log, calls, pole = trial(None, beta)
    np.testing.assert_allclose(run(), pole, atol=1.e-8)
    assert calls == ["signed_bragg", "signed_bragg", "harmonic_return"]
    assert log["harmonic_test"]["verified"]
    assert log["harmonic_test"]["orders"] == 2


@pytest.mark.parametrize("case", [
    "parallel", "too_far", "weak_secondary", "mismatch", "two_only",
    "weak_mate", "no_mate", "no_balance", "weak_survey", "low_flux", "few_views",
])
def test_unsupported_geometry_cannot_request_a_longer_leg(case):
    run, log, calls, _ = trial(case, 10.)
    assert run() is None
    assert "harmonic_test" not in log
    assert not calls


@pytest.mark.parametrize("case", [
    "beta_moved", "missing", "no_reversal", "wrong_location",
    "dim", "flat", "lost_order", "return_moved",
])
def test_missing_contradictory_or_changed_frames_stop_the_confirmation(case):
    run, log, calls, _ = trial(case, -4.)
    with pytest.raises(zones.UnreliableZone):
        run()
    assert calls
    assert not log["harmonic_test"]["verified"]
