"""The Twin is not needed to test recovery decisions and registration."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest

import adaptive_zones as az
from eucentric import reliable_coarse
from probe_lock import TargetLost,locate

GOOD=np.array([[6.,-2.,100.],[-6.,2.,110.],[12.,9.,120.],[5.,16.,90.]])
EMPTY=np.empty((0,3))
ANGLE=np.array([.04,-.06])


def test_overlap_aware_height_recheck():
    base=dict(correlation=.62,transverse_px=.37,shift_px=[140,-15],runner_up=.07)
    assert reliable_coarse(base)
    for ch in (dict(correlation=.4),dict(shift_px=[158,4]),dict(transverse_px=2.),
               dict(runner_up=.5),dict(constrained=True),dict(shift_px=[2,1])):
        assert not reliable_coarse(dict(base,**ch))


def test_probe_match_rejects_empty_and_tracks_a_known_translation():
    rng=np.random.default_rng(44)
    a=rng.normal(150,12,(512,512)).astype(np.float32)
    ref=(a,.5,np.array([1.,2.]),190000,0.)
    shifted=np.roll(a,(12,60),axis=(0,1))
    pos,method,score=locate(ref,shifted,np.zeros(2))
    np.testing.assert_allclose(pos,[31.,-4.],atol=.1)
    assert score>.8
    for bad in (np.zeros_like(a),rng.normal(150,12,a.shape),np.roll(a,120,axis=1)):
        with pytest.raises(TargetLost):
            locate(ref,bad,np.zeros(2))


def test_matches_are_unique_and_geometric():
    assert az.shared_spots(GOOD,GOOD[::-1]+[.04,.1,500.])==4
    assert az.shared_spots(GOOD,GOOD+[.55,0.,0.])==0
    assert az.shared_spots(np.repeat(GOOD[:1],4,axis=0),GOOD)==1


def watch_fixture():
    visits=[]
    guard=az.SignalWatch(NS(verify=visits.append),dict(frames=1))
    assert not guard.check(ANGLE,GOOD,None)
    return guard,visits


def test_weak_views_return_to_the_original_angle_before_recentring():
    guard,visits=watch_fixture()
    def read(angle,kind):
        np.testing.assert_allclose(angle,ANGLE)
        assert kind=='reference_check'
        return GOOD
    assert not guard.check(-ANGLE,EMPTY,read)
    assert not guard.check(-ANGLE,EMPTY,read)
    assert guard.check(-ANGLE,EMPTY,read)
    assert not visits and guard.events[0]['action']=='reference_visible'


@pytest.mark.parametrize('replacement,exception',[(GOOD,az.RestartSurvey),(GOOD+[1.,0.,0.],TargetLost),(EMPTY,TargetLost)])
def test_recovery_needs_matching_reflections(replacement,exception):
    guard,visits=watch_fixture()
    def read(angle,kind):
        np.testing.assert_array_equal(angle,ANGLE)
        return EMPTY if kind=='reference_check' else replacement
    with pytest.raises(exception):
        for i in range(3):
            guard.check(-ANGLE,EMPTY,read)
    assert visits==['signal_loss']
    assert guard.events[-1]['verified']==(exception is az.RestartSurvey)


def test_recovery_is_bounded_and_retains_the_reference():
    guard,visits=watch_fixture()
    for exc in (az.RestartSurvey,az.RestartSurvey,TargetLost):
        with pytest.raises(exc):
            for i in range(3):
                guard.check(-ANGLE,EMPTY,lambda a,k:EMPTY if k=='reference_check' else GOOD)
    assert len(visits)==2


def test_unconfirmed_empty_field_never_reports_a_zone():
    calls=[]
    watch=az.SignalWatch(NS(verify=calls.append),dict(frames=0))
    for exc in (az.RestartSurvey,TargetLost):
        with pytest.raises(exc):
            for i in range(6):
                watch.check(ANGLE,EMPTY,None)
    assert calls==['signal_loss']
    assert all(not c['verified'] for c in watch.events)


def test_restart_has_no_stale_fit_and_preserves_frame_ids(tmp_path,monkeypatch):
    stream=iter([GOOD,EMPTY,EMPTY,EMPTY,EMPTY,GOOD,GOOD])
    monkeypatch.setattr(az,'length',lambda m,v:v)
    monkeypatch.setattr(az,'tilt',lambda m,v,*args:v)
    monkeypatch.setattr(az,'flu',lambda *args:(np.ones((8,8)),1.))
    monkeypatch.setattr(az,'measure_spots',lambda *args:next(stream))
    def solve(sample,acquire,tau,log,**kwargs):
        assert not log['fits'] and not log['scan_frames']
        if not log.get('attempts'):
            log['fits'].append(dict(views=4))
            acquire(ANGLE,'survey')
            for i in range(3):
                acquire(-ANGLE,'survey')
            pytest.fail('The old fit was not interrupted')
        _,spots=acquire(ANGLE,'survey')
        log['scan_frames']['0']=log['frames']-1
        return ANGLE,spots,spots,'Au',np.array([1,0,0]),'projection'
    monkeypatch.setattr(az,'solve',solve)
    az.acquire_adaptive(None,tmp_path,np.zeros(2),np.zeros(2),sample='Au',lock=NS(verify=lambda reason:None))
    log=json.loads((tmp_path/'zones.json').read_text())
    assert log['attempts'][0]['fits']==[dict(views=4)]
    assert log['frames']==7 and log['scan_frames']=={'0':6}
    assert len(list((tmp_path/'series').glob('*.npy')))==7


def test_recovery_uses_no_simulator_state():
    source=(Path(__file__).resolve().parents[1]/'probe_lock.py').read_text()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node,ast.Attribute):
            assert node.attr not in {'configuration','get_value','service','truth','mtruth'}
        if isinstance(node,ast.ImportFrom):
            assert not (node.module or '').startswith(('mlm3','tem_twin3'))
