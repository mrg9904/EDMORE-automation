"""Offline checks for the visible demo. No microscope connection is required."""
from types import SimpleNamespace

import numpy as np
import pytest

from demo_au.narration import Narration
from demo_au.replay import highlights
from experiments.review_illumination import pair_indices


class Trace(Narration):
    def __init__(self, material):
        self.material = material
        self.label = "ZnO needles on holey carbon" if material == "ZnO" else "Au on holey carbon"
        self.lines = []
        self.init_trace()

    def say(self, action, motivation, image=None, label="", extra="", **kw):
        assert action and motivation
        self.lines.append((action, motivation, image, label, extra))

    def log(self, message):
        pass


@pytest.mark.parametrize("name", ["ZnO", "Au"])
def test_guide_uses_selected_specimen(name):
    g = Trace(name)
    g.called("service.autoscript.server.configuration.get_value", ["twin.msample=example"], None, None)
    assert name in g.lines[-1][0]
    g.called("service.autoscript.server.configuration.get_value",
             ['twin.state={"betaZ_um":-10.0}'], None, None)
    assert "-10 um" in g.lines[-1][0]
    obj = SimpleNamespace(xy=np.ones(2), diameter_nm=16.)
    g("particle", target=obj, count=1, usable=1, pixels=4., mid=1, path="wide.png")
    assert name in g.lines[-1][0] and name in g.lines[-1][3]
    if name == "ZnO":
        assert "needle" in g.lines[-1][0] and "Au" not in g.lines[-1][0]
    frame = np.zeros((4, 4))
    g("tracked_field", image=frame, score=.7, distance_nm=5.2, verified_ends=True)
    assert g.lines[-1][2] is frame and "5.2 nm" in g.lines[-1][4]
    g("tracking", record=dict(event="registered", residual_nm=[65, -4], score=.99))
    assert "+65.00" in g.lines[-1][4] and "-4.00" in g.lines[-1][4]


def test_c2_uses_last_complete_measurement_pair():
    def m(label, intensity, scale):
        return dict(label=label, intensity=intensity, px_nm=scale, position_um=[0, 0])

    base = [m("baseline", .49, 12), m("baseline", .51, 12)]
    verify = [m("verify", .49, 4), m("verify", .51, 4)]
    assert pair_indices(base + verify, "baseline") == (0, 1)
    old = [m("prepare", .5, 12)] + base + verify + verify
    assert pair_indices(old, "baseline") == (1, 2)
    assert pair_indices(old, "verify") == (5, 6)
    with pytest.raises(ValueError, match="complete"):
        pair_indices([m("verify", .49, 4), m("verify", .51, 12)], "verify")


def test_xy_reason_uses_the_previous_survey_not_distance():
    g = Trace("ZnO")
    g("search")
    g("particle", target=None, count=0, usable=0, path="wide0.png")
    g("move", dx=0., dy=2011.8)
    assert "new patch" in g.lines[-1][1]
    target = SimpleNamespace(xy=np.zeros(2))
    g("particle", target=target, count=1, usable=1, pixels=4., mid=256, path="wide1.png")
    g("move", dx=615.3, dy=-525.)
    assert "closer" in g.lines[-1][1]


def test_short_replay_takes_the_retry_images_if_the_first_pair_failed():
    actions = ["Capture the coarse image before tilt", "Capture the coarse image after tilt",
               "Reject this measurement.", "Capture the coarse image before tilt",
               "Capture the coarse image after tilt", "Register the tilt pair."]
    events = []
    for s in range(1, 10):
        for action in actions if s == 2 else ["Phase"]:
            frame = "frame.png" if action.startswith("Capture") else None
            events.append(dict(n=len(events)+1, step=s, action=action, frame=frame, label="", extra=""))
    result = highlights(events)
    assert [t["n"] for t in result if t["step"] == 2] == [4, 5, 6, 7]


def test_short_replay_keeps_omitted_exposure_visible_on_summary():
    events = []
    for step in range(1, 10):
        events.append(dict(n=len(events)+1, step=step, action="Start", extra="",
                           frame=None, label=""))
        if step == 6:
            events.append(dict(n=7, step=6, action="Acquire", frame="a.png", label="BM-Ceta", extra=""))
            events.append(dict(n=8, step=6, action="Verify centring after tilt", frame=None,
                               label="", extra=""))
    short = highlights(events)
    assert [e["step"] for e in short] == list(range(1, 10))
    assert short[5]["n"] == 8 and short[5]["frame_n"] == 7
    assert short[5]["frame"] == "a.png" and short[5]["label"] == "BM-Ceta"
    assert events[7]["frame"] is None


def test_short_replay_shows_final_preflight_and_independent_focus_check():
    seq = [(step, "Start") for step in range(1, 8)]
    seq.extend([(8, "Check 7: first estimate"), (8, "Check 8: final estimate"),
                (8, "Save the unmodified detector array"),
                (9, "Compare residual height and defocus errors."),
                (9, "Check crystal orientation and centring.")])
    items = [dict(n=i, step=step, action=action, frame=None, label="", extra="")
             for i, (step, action) in enumerate(seq, 1)]
    assert [e["n"] for e in highlights(items) if e["step"] >= 8] == [9, 10, 11, 12]
