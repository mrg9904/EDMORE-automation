"""Image-derived stage settling and slower thermal relaxation."""
from types import SimpleNamespace

import numpy as np
import pytest

from lens_drift import drift_components, drift_position, forecast, delayed_exposure
from probe_lock import remember_xy


@pytest.mark.parametrize('step',[(8.,0.),(-22.,0.),(0.,-6.),(8.,6.)])
def test_settling_fit_recovers_motion_from_two_image_positions(step):
    elapsed=15.
    stage=dict(step_nm=step,age_s=8.)
    fast=.19*np.exp(-23./30.)*np.asarray(step)/np.linalg.norm(step)
    slow=np.array([.1,-.2])
    delta=slow*155.*np.expm1(elapsed/155.)-fast*30.*np.expm1(elapsed/30.)
    model=drift_components(delta,elapsed,None,0.,stage)
    np.testing.assert_allclose(model['settling_nm_s'],fast)
    np.testing.assert_allclose(model['thermal_nm_s'],1.08*slow)
    record=dict(components=model,velocity_nm_s=[.1,-.12],forecast_limit_nm=40.)
    for t in [0.,2.,15.,40.,100.]:
        expected=-1.08*slow*155.*np.expm1(-t/155.)+fast*30.*np.expm1(-t/30.)
        np.testing.assert_allclose(forecast(record,t),expected)


def test_forecasts_use_measured_motion_and_are_limited_to_the_field():
    model=drift_components([4.,1.],10.,[15.,-15.],1.,None)
    no_recent=drift_components([4.,1.],10.,None,1.,None)
    assert model==no_recent
    record=dict(components=model,velocity_nm_s=[.21,.1],age_s=3.,
                exposure_lead_nm=[1.,.5],forecast_limit_nm=32.)
    assert np.linalg.norm(delayed_exposure(record,101.,100.))==pytest.approx(32.)
    assert np.linalg.norm(forecast(dict(record,forecast_limit_nm=np.inf),300.))<=22.00001
    invalid=dict(thermal_nm_s=[np.nan,0.],settling_nm_s=[0.,0.])
    np.testing.assert_allclose(forecast(dict(record,components=invalid),90.),
                               drift_position(record['velocity_nm_s'],90.))


def test_no_fit_for_stale_or_inconsistent_stage_motion():
    for step,age in [([0.,0.],1.),([np.nan,0.],2.),([6.,0.],-2.),([7.,1.],np.inf)]:
        assert drift_components([2.,-4.],12.,None,0.,dict(step_nm=step,age_s=age)) is None
    for dt in (0.,4.,100.,np.nan):
        assert drift_components([1.,1.],dt,None,1.,None) is None
    assert drift_components([25.,0.],12.,None,1.,None) is None
    lock=SimpleNamespace(xy_move=None)
    remember_xy(lock,[11.,-3.])
    event=lock.xy_move
    assert event[1]==[11.,-3.]
    for step in ([0.,0.],[np.nan,1.],[.1,0.]):
        remember_xy(lock,step)
        assert lock.xy_move is event
