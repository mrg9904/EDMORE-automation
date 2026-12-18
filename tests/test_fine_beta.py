from types import SimpleNamespace
import numpy as np
import pytest

from probe_lock import TargetLost, WeakField
from tilt_tracking import FineStepReverted, TiltTracker
from tracked_zones import verified_correction


def case(tmp_path):
    angle=np.zeros(2)
    last=dict(accepted=True,reason='beta_arrival',method='local+field',
              score=.8,position_nm=[1.,0.])
    lock=SimpleNamespace(angle=lambda:angle.copy(),m=None,out=tmp_path,history=[last],
                         reference=(None,None,np.array([2.,-3.])),radius=18.)
    tracker=TiltTracker(lock)
    tracker.beta_fit=[(-.003,-30.),(-.006,-60.)]
    def move(ab):
        angle[:]=ab
        return angle.copy()
    tracker.move=move
    return tracker


def test_small_step_must_still_image_before_next_diffraction(tmp_path):
    tracker=case(tmp_path)
    recorded=[]
    def verify(reason,**kwargs):
        recorded.append((reason,kwargs,tracker.lock.angle()[1]))
        tracker.lock.history.append(dict(position_nm=[5.,0.]))
    tracker.lock.verify=verify
    ab=tracker.beta(.0004)
    np.testing.assert_allclose(ab,[0.,.0004])
    assert recorded==[('beta_arrival',{},.0004)]
    assert tracker.history[-1]['event']=='fine_beta'
    assert len(tracker.beta_fit)==2


@pytest.mark.parametrize('bad', ['uncertain','short','weak','missing','prior','range','tilt','shift','nan'])
def test_first_and_unreliable_steps_use_the_wide_field(tmp_path,bad):
    tracker=case(tmp_path)
    origin=tracker.lock.angle()
    target=.0004
    assert tracker.fine_prediction(origin,target) is not None
    if bad=='uncertain':tracker.beta_fit[0]=(-.003,-9.)
    if bad=='short':tracker.beta_fit[1]=(.001,10.)
    if bad=='weak':tracker.lock.history[-1]['score']=.16
    if bad=='missing':tracker.beta_fit=[]
    if bad=='prior':tracker.lock.history[-1]['method']='prior_fields'
    if bad=='range':tracker.lock.history[-1]['position_nm']=[13.,2.]
    if bad=='tilt':origin[0]=.003
    if bad=='shift':target=.00075
    if bad=='nan':tracker.beta_fit[0]=(-.003,np.nan)
    assert tracker.fine_prediction(origin,target) is None


def test_inconsistent_fine_step_stops(tmp_path):
    tracker=case(tmp_path)
    tracker.lock.verify=lambda reason:tracker.lock.history.append(dict(position_nm=[-8.,0.]))
    with pytest.raises(TargetLost,match='Unexpected particle motion'):
        tracker.beta(.0004)


@pytest.mark.parametrize('fault',[
    None,'patch','phase','inconsistent','old','scale','pose','indirect','weak','large'])
def test_disputed_step_needs_direct_temporal_motion(monkeypatch,tmp_path,fault):
    tracker=case(tmp_path)
    lock=tracker.lock
    lock.reference=(np.zeros((1024,1024)),3.,np.array([2.,-3.]),17500,83.6)
    pos=np.array([1.,0.])
    lock.anchors=[(np.zeros((512,512)),pos,np.zeros(2))]
    def verify(reason):
        observed=np.array([10.,-7.]) if fault!='large' else np.array([-8.,0.])
        lock.history.append(dict(reason=reason,method='local+field',accepted=True,
                                 position_nm=observed.tolist(),score=.9))
        img=np.zeros((1024,1024)) if fault=='scale' else np.zeros((512,512))
        if fault=='indirect':
            lock.history[-1]['method']='prior_fields'
        if fault=='weak':
            lock.history[-1]['score']=.42
        lock.anchors.append((img,observed+[2.*(fault=='old'),0.],
                             lock.angle()+[0.,.01*(fault=='pose')]))
    def motion(a,b,px,rotation,ab,p):
        assert px==6. and rotation==83.6 and ab==[0.,0.]
        return dict(coherence=.5 if fault=='phase' else .94,score=.35 if fault=='patch' else .8,
                    centre_nm=[10.,-4. if fault=='inconsistent' else -7.])
    lock.verify=verify
    monkeypatch.setattr('tilt_tracking.held_position',motion)
    if fault is None:
        np.testing.assert_allclose(tracker.beta(.0004),[0.,.0004])
        assert tracker.history[-1]['image_motion']['score']==.8
    else:
        with pytest.raises(TargetLost,match='Unexpected particle motion'):
            tracker.beta(.0004)


def test_stale_or_inconsistent_prior_position_needs_wide_tracking(monkeypatch,tmp_path):
    tracker=case(tmp_path)
    monkeypatch.setattr('tilt_tracking.time.monotonic',lambda:100.)
    lock=tracker.lock
    lock.recovered=(78.,[0.,0.])
    assert tracker.fine_prediction(lock.angle(),.0003) is None
    lock.recovered=(89.,[0.,0.])
    assert tracker.fine_prediction(lock.angle(),.0003) is not None
    lock.history[-1]['wide_position_nm']=[-6.,0.]
    assert tracker.fine_prediction(lock.angle(),.0003) is None


@pytest.mark.parametrize('fault',[None,'disagree','unverified','other_particle'])
def test_weak_fine_trial_can_only_keep_a_rechecked_pose(tmp_path,fault):
    tracker=case(tmp_path)
    attempts=[]
    def verify(reason):
        attempts.append(tracker.lock.angle())
        if len(attempts)==1 or fault=='unverified':
            tracker.lock.history.append(dict(accepted=False))
            if fault=='other_particle':
                raise TargetLost('Identity mismatch')
            raise WeakField('No image match')
        tracker.lock.history.append(dict(accepted=True,position_nm=[11. if fault=='disagree' else 2.,0.]))
    tracker.lock.verify=verify
    def measure(trial,kind):
        assert kind=='verify'
        tracker.beta(.0004)
        pytest.fail('No diffraction until the image match is recovered')
    record={}
    def correct():
        return verified_correction(np.zeros(2),np.array([.4,.1]),.05,np.eye(2),
                                   np.ones(2),np.ones(2),measure,record)
    if fault is None:
        np.testing.assert_array_equal(correct(),[0.,0.])
        assert record=={'fine_reverted':True}
        np.testing.assert_allclose(attempts,[[0.,.0004],[0.,0.]])
        assert any(q['event']=='fine_retreat' for q in tracker.history)
    else:
        with pytest.raises(TargetLost) as cause:
            correct()
        assert not isinstance(cause.value,FineStepReverted)
        assert len(attempts)==(1 if fault=='other_particle' else 2)
