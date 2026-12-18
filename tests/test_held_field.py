"""Fixed-pose registration of the field and the particle must agree."""
import cv2
import numpy as np
import pytest

from lens_drift import held_motion
from targets import held_position
import targets


def frame():
    a=np.random.default_rng(752).normal(size=(256,256)).astype('float32')
    return 1100.+30.*cv2.GaussianBlur(a,(0,0),1.1)


def test_held_motion_survives_a_change_in_gain():
    a=frame()
    b=1.3*np.roll(a,(-4,8),axis=(0,1))
    original=b.copy()
    delta,q=held_motion(a,b)
    np.testing.assert_allclose(delta,[8,-4],atol=.04)
    assert q>.95
    np.testing.assert_array_equal(original,b)
    for bad in (a.T.copy(),a[:128],a*0,np.roll(a,40,axis=0),a*np.nan):
        assert held_motion(a,bad) is None


@pytest.mark.parametrize('fault',[None,'forward','reverse','disagree','outside'])
def test_held_position_needs_reciprocal_agreement(monkeypatch,fault):
    a=frame()
    b=np.roll(a,(1,3),axis=(0,1))
    angle=np.radians([16.,-9.])
    original=np.array([-2.,1.])
    projection=np.array([[np.cos(angle[1]),np.sin(angle[0])*np.sin(angle[1])],
                         [0.,np.cos(angle[0])]])
    px=5. if fault=='outside' else 2.
    delta=np.linalg.solve(projection,targets.matrix(80.)@np.array([3.,-1.])*px)
    def patch(x,y,px,rotation,pos):
        if np.allclose(pos,original):
            return original+delta+([5.,0.] if fault=='disagree' else [0.,0.]),(.3 if fault=='forward' else .8)
        return original+([0.,3.] if fault=='reverse' else [0.,0.]),.9
    monkeypatch.setattr(targets,'register_final',patch)
    result=held_position(a,b,px,80.,angle,original)
    if fault is None:
        np.testing.assert_allclose(result['centre_nm'],original+delta,atol=.04)
        assert result['coherence']>.95
    else:
        assert result is None


@pytest.mark.parametrize('fault',[None,'origin','current','absent'])
def test_weak_held_patch_needs_an_independent_matching_outline(monkeypatch,fault):
    a,b=frame(),frame()
    origin=np.array([2.,3.])
    delta=np.array([1.8,-.6])
    monkeypatch.setattr('lens_drift.held_motion',lambda x,y:(np.array([3.,1.]),.9))
    def patch(x,y,px,angle,pos):
        return (origin+delta if np.allclose(pos,origin) else origin),.22
    monkeypatch.setattr(targets,'register_final',patch)
    def outline(*args):
        if fault=='absent':
            return None
        return dict(reference_nm=(origin+([0.,3.] if fault=='origin' else [0.,0.])).tolist(),
                    centre_nm=(origin+delta+([0.,3.] if fault=='current' else [0.,0.])).tolist())
    monkeypatch.setattr(targets,'outline_registration',outline)
    result=held_position(a,b,.6,0.,np.zeros(2),origin)
    if fault is None:
        np.testing.assert_allclose(result['centre_nm'],origin+delta)
    else:
        assert result is None
