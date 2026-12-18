"""A delayed screen reading can require a fresh preflight at the corrected pose."""
from types import SimpleNamespace

import numpy as np
import pytest

from lens_drift import delayed_exposure, drift_position, update_position
import zone_solution as control


def motion(speed=(.21,-.05)):
    return dict(age_s=2.,velocity_nm_s=speed,exposure_lead_nm=drift_position(speed,7.).tolist())


def test_only_adjust_for_substantial_delay_and_measured_walk():
    record=motion()
    for elapsed,screen in [(6.,5.),(40.,5.),(np.nan,30.),(50.,np.inf),(30.,31.)]:
        assert delayed_exposure(record,elapsed,screen) is None
    assert delayed_exposure(motion((.01,0.)),80.,78.) is None
    for speed in [(np.nan,0.),(.1,.33),(0.,)]:
        assert delayed_exposure(dict(record,velocity_nm_s=speed),80.,78.) is None
    pos=delayed_exposure(record,62.,60.)
    np.testing.assert_allclose(pos,drift_position(record['velocity_nm_s'],124.))
    np.testing.assert_allclose(update_position(record,122.,pos),[0.,0.])
    assert np.linalg.norm(delayed_exposure(record,500.,480.))<=22.0001


@pytest.mark.parametrize('time_s,unsafe',[(5.,False),(57.,False),(80.,True)])
def test_check_again_after_a_shift_and_propagate_failed_checks(monkeypatch,time_s,unsafe):
    record=motion()
    operations=[]
    def screen(m,n,dose):
        operations.append('check')
        if unsafe and len(operations)>1:
            raise ValueError('dose exceeded')
        return dict(check=len(operations))
    def move(m,vector):
        assert np.linalg.norm(vector)>3.
        operations.append('shift')
    times=iter([3.,3.+time_s])
    monkeypatch.setattr(control,'time',SimpleNamespace(monotonic=lambda:next(times)))
    monkeypatch.setattr(control,'preflight',screen)
    monkeypatch.setattr(control,'optical_centre',move)
    exposure=control.FinalExposure(record,0.)
    if unsafe:
        with pytest.raises(ValueError,match='dose exceeded'):
            exposure.exposure(None,1024,8.)
        assert operations==['check','shift','check']
        return
    info=exposure.exposure(None,1024,8.)
    if time_s<15.:
        assert info==dict(check=1) and operations==['check']
        assert 'screen_step_nm' not in record
    else:
        assert info==dict(check=3,prior_check=dict(check=1))
        assert operations==['check','shift','check']
        np.testing.assert_allclose(np.add(record['initial_lead_nm'],record['screen_step_nm']),
                                   record['exposure_lead_nm'])
