"""Synthetic detector images for held-tilt ZnO registration."""
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import shapes
import targets


PX, ANGLE = 4., 83.7769
GOAL = np.array([.08, .125])
OFFSET = np.array([10., 0.])
EXPECTED = np.array([-20., -40.])
TRUE = np.array([-12., -48.])


def rod(centre, *, initial=False, length=1040., direction=23., width=28.):
    # Rotate a 3D rectangle about the tilt axes, then project on the camera.
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [.5*length, .5*width]
    positions = corners @ targets.matrix(direction).T + centre
    if not initial:
        x, y = positions.T
        z = -.5*width
        a, b = GOAL
        positions = np.column_stack([x*np.cos(b) + (y*np.sin(a) + z*np.cos(a))*np.sin(b),
                                     y*np.cos(a) - z*np.sin(a)])
    pixels = (positions @ targets.matrix(ANGLE)) * [1, -1] / PX + 255.5
    image = np.full((512, 512), 1000, np.float32)
    cv2.fillConvexPoly(image, np.rint(pixels).astype(np.int32), 650 if initial else 935)
    return image


def match(image):
    return targets.needle_relock(rod(OFFSET, initial=True), image, PX, ANGLE, GOAL,
                                 OFFSET, EXPECTED)


def test_survey_rejects_dark_fragment_on_a_needle_crossing_the_frame():
    image = np.ones((512, 512), np.float32)
    image[150:316, 44:52] = .68
    assert len(list(shapes.survey_needles(image, PX))) == 1
    # Only the faint end of the same rod continues past the bottom edge.
    image[316:, 44:52] = .928
    assert len(list(shapes.needles(image, PX))) == 1
    assert not list(shapes.survey_needles(image, PX))


def test_low_contrast_tips_recover_centre():
    after = rod(TRUE)
    assert after.min() > .91*np.median(after)
    tips = match(after)
    assert min(tips['levels']) >= 3
    # Each blurred binary edge can move by about 1.5 survey pixels.
    assert tips['length_nm'] == pytest.approx(1040., abs=3*PX)
    np.testing.assert_allclose(tips['centre_nm'], TRUE, atol=4)
    np.testing.assert_allclose(tips['reference_nm'], OFFSET, atol=4)


def test_two_thresholds_trigger_refinement_but_one_is_insufficient():
    after = rod(TRUE)
    after[after == 935] = 961
    assert len(list(shapes.needle_segments(after, PX))) == 2
    tips = match(after)
    assert tips['levels'][1] >= 3
    np.testing.assert_allclose(tips['centre_nm'], TRUE, atol=4)
    after[after == 961] = 973
    assert len(list(shapes.needle_segments(after, PX))) == 1
    assert match(after) is None


def test_low_contrast_reference_can_be_refined_as_well():
    before = rod(OFFSET, initial=True)
    before[before == 650] = 961
    assert len(list(shapes.needle_segments(before, PX))) == 2
    tips = targets.needle_relock(before, rod(TRUE), PX, ANGLE, GOAL, OFFSET, EXPECTED)
    assert tips['levels'][0] >= 3
    np.testing.assert_allclose(tips['centre_nm'], TRUE, atol=4)


@pytest.mark.parametrize('after', [
    np.zeros((512, 512), np.float32),
    rod(TRUE, length=640),
    rod(TRUE, direction=-30),
    rod(EXPECTED + [54, 0]),
    np.minimum(rod(EXPECTED + [0, 33]), rod(EXPECTED - [0, 33])),
], ids=['empty', 'partial', 'direction', 'outside_gate', 'ambiguous'])
def test_reject_unreliable_tips(after):
    assert match(after) is None


def _fringes(image):
    kernel=np.ones((3,3),np.uint8)
    dark=cv2.dilate(image,kernel)-image
    bright=image-cv2.erode(image,kernel)
    noise=np.random.default_rng(472).normal(0,.004,image.shape).astype('float32')
    return 1+(.035*bright-.027*dark)/65+noise


def _match_fringe(image):
    view=targets.untilt_field(image,GOAL,ANGLE,shear=True)
    return targets.needle_relock(rod(OFFSET,initial=True),image,PX,ANGLE,GOAL,
                                 OFFSET,EXPECTED,profile_view=view)


def test_fringe_profile_recovers_both_tips_after_interior_contrast_disappears():
    after=_fringes(rod(TRUE))
    assert not list(shapes.needle_segments(after,PX))
    assert match(after) is None
    result=_match_fringe(after)
    assert len(result['profile'])==2
    np.testing.assert_allclose(result['centre_nm'],TRUE,atol=PX)


@pytest.mark.parametrize('scene', [
    rod(TRUE,length=640),rod(TRUE,direction=-30),rod(EXPECTED+[54,0]),
    np.minimum(rod(EXPECTED+[0,33]),rod(EXPECTED-[0,33])),
    np.full((512,512),1000,np.float32)
],ids=['short','rotated','far','two_rods','noise'])
def test_fringe_profile_rejects_an_ambiguous_or_missing_end(scene):
    assert _match_fringe(_fringes(scene)) is None


def test_shaft_profile_requires_two_visible_ends():
    ends=np.array([[10.,51.],[199.,51.]])
    a=np.ones((256,256),np.float32)
    a[48:54,:201]=.7
    assert shapes.shaft_location(a,ends,6.,12.) is None
    a.fill(1.)
    ends[0,0]=40
    assert shapes.shaft_location(a,ends,6.,12.) is None


@pytest.mark.parametrize('use_tips,patch,accepted', [
    (True, EXPECTED + [54, 0], True),
    (False, EXPECTED + [54, 0], False),
    (False, TRUE, True),
])
def test_relock_priority_and_fallback(monkeypatch, tmp_path, use_tips, patch, accepted):
    stage = NS(position=NS(a=GOAL[0], b=GOAL[1]))
    m = NS(specimen=NS(stage=stage), optics=NS(deflectors=NS(), focusing=NS(tem=NS())))
    after = rod(TRUE, length=1040 if use_tips else 640)
    monkeypatch.setattr(targets, 'set_mag', lambda *a: None)
    monkeypatch.setattr(targets, 'acquire', lambda *a: (after, PX, {}))
    monkeypatch.setattr(targets, 'register_final', lambda *a: (patch, .38))
    ref = (rod(OFFSET, initial=True), PX, OFFSET, 28500, ANGLE)
    result = dict(alpha_beta_rad=GOAL.tolist(), tilt_mrad=((EXPECTED-OFFSET)/-15.).tolist())
    value = targets.relock(m, ref, -15000, result, tmp_path, hold_tilt=True)
    review = result['relock']
    assert review['accepted'] is accepted
    assert (review['needle'] is not None) == use_tips
    assert review['stage_deg'][0] == review['stage_deg'][1]
    np.testing.assert_allclose(review['patch_nm'], patch)
    np.testing.assert_allclose(value, TRUE if accepted else EXPECTED, atol=4)


def test_drift_uses_tip_midpoints_even_when_search_patch_is_biased(monkeypatch, tmp_path):
    m = NS(specimen=NS(stage=NS(position=NS(a=GOAL[0], b=GOAL[1]))),
           optics=NS(deflectors=NS(), focusing=NS(tem=NS())))
    monkeypatch.setattr(targets, 'set_mag', lambda *a: None)
    monkeypatch.setattr(targets, 'acquire', lambda *a: (rod(TRUE), PX, {}))
    monkeypatch.setattr(targets, 'register_final', lambda *a: (None, .4))
    monkeypatch.setattr(targets, 'time', NS(monotonic=lambda: 150.))
    # The original search coordinate would reverse the inferred drift.
    ref = (rod(OFFSET, initial=True), PX, OFFSET + [12., -12.], 28500, ANGLE)
    result = dict(alpha_beta_rad=GOAL.tolist(), tilt_mrad=((EXPECTED-OFFSET)/-15.).tolist())
    targets.relock(m, ref, -15000, result, tmp_path, hold_tilt=True, reference_time=100.)
    review = result['relock']
    np.testing.assert_allclose(review['needle']['drift_nm'], TRUE-EXPECTED, atol=4)
    dx, dy = review['lead_nm']
    assert dx > 0 > dy
    assert np.hypot(dx, dy) <= 8.00001
