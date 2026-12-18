"""A fresh XY correction needs a direct link back to the wide anchor."""
from types import SimpleNamespace

import numpy as np
import pytest

import lens_drift
import tilt_tracking as travel


@pytest.mark.parametrize('fault',[None,'previous','pose','model','distance','weak',
    'missing','phase','reverse','relative','low','ambiguous','nonfinite'])
def test_an_ambiguous_translation_needs_two_independent_baselines(monkeypatch,fault):
    anchor,before,frame=(np.full((128,128),k,dtype='float32') for k in range(3))
    current=np.zeros(2)
    previous_angle=current.copy()
    prior=np.array([-17.,-1.])
    predicted=np.array([-8.,-1.])
    quality=.9
    step=np.array([2.5,.2])
    if fault=='previous':
        quality=.45
    if fault=='pose':
        previous_angle[1]=.00015
    if fault=='model':
        predicted=None
    if fault=='distance':
        predicted[0]=45.
    if fault=='phase':
        step[1]=3.
    if fault=='nonfinite':
        step[1]=np.nan
    previous=before,previous_angle,prior,quality
    def phase(a,b):
        assert a is before and b is frame
        return None if fault=='missing' else (step,.45 if fault=='weak' else .91)
    def match(a,b,px,rotation,origin,actual,prediction):
        if a is frame:
            assert b is anchor
            if fault=='ambiguous':
                raise travel.TargetLost('no reverse link')
            return np.array([11. if fault=='reverse' else 7.,1.5]),.86
        assert a is before and b is frame
        return np.array([6. if fault=='relative' else 10.,-1.]),.55 if fault=='low' else .89
    monkeypatch.setattr(lens_drift,'held_motion',phase)
    monkeypatch.setattr(travel,'register_wide',match)
    result=travel.verify_translation(anchor,previous,frame,4.,0.,np.zeros(2),current,predicted)
    if fault:
        assert result is None
    else:
        np.testing.assert_allclose(result[0],[-7.,-1.5])
        assert result[1]==.86


@pytest.mark.parametrize('event',['xy','predict_xy','rollback'])
def test_only_direct_images_at_unchanged_tilt_may_support_one_recovery(monkeypatch,tmp_path,event):
    tracker=travel.TiltTracker(SimpleNamespace(out=tmp_path,m=None,angle=lambda:np.zeros(2)))
    tracker.px=2.
    tracker.rotation=83.
    tracker.origin=np.zeros(2)
    tracker.anchor=np.zeros((256,256))
    tracker._wide=lambda:(tracker.anchor.copy(),tracker.px)
    def measure(*args):
        if tracker.history[-1]['event']=='start':
            return np.array([8.,2.]),.85
        raise travel.TargetLost('inconclusive centre')
    calls=[]
    def recover(*args):
        calls.append(args)
        return np.array([1.,.5]),.81
    monkeypatch.setattr(travel,'register_wide',measure)
    monkeypatch.setattr(travel,'verify_translation',recover)
    tracker._measure(np.array([8.,0.]))
    tracker.log(event)
    if event=='xy':
        np.testing.assert_allclose(tracker._measure(np.zeros(2)),[1.,.5])
        assert tracker.history[-1]['reverse_xy']
        tracker.log('xy')
    with pytest.raises(travel.TargetLost):
        tracker._measure(np.zeros(2))
    assert len(calls)==int(event=='xy')
