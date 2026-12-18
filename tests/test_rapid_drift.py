"""Check the two measurements and movement limits required by the v70r drift correction."""
import numpy as np
import pytest
from lens_drift import drift_components,delayed_exposure,update_position


@pytest.mark.parametrize("a",np.linspace(0.,2*np.pi,16,endpoint=False))
def test_high_rates_require_a_second_measurement_in_the_same_direction(a):
    u=np.array([np.sin(a),np.cos(a)])
    shift={"step_nm":25*u,"age_s":4.}
    fit=drift_components(5*u,10.,.4*u,1.,shift)
    assert fit and fit["rapid_confirmed"]
    assert np.linalg.norm(fit["thermal_nm_s"])<=.440001
    assert drift_components(5*u,10.,None,1.,shift) is None
    for v in (-.4*u,.55*np.array([u[1],-u[0]]),.1*u,.8*u,np.full(2,np.nan)):
        assert drift_components(5*u,10.,v,1.,shift) is None
    record=dict(components=fit,age_s=2.,velocity_nm_s=(u*.27).tolist(),
                exposure_lead_nm=u,forecast_limit_nm=40.)
    assert delayed_exposure(record,6.,4.) is None
    lead=delayed_exposure(record,72.,70.)
    assert 0<u@lead and np.linalg.norm(lead)<=40.00001
    record.update(screen_step_nm=lead-u)
    update=update_position(record,210.,lead)
    assert 0<u@update and np.linalg.norm(update)<=12.00001
    assert np.linalg.norm(update_position(record,400.,lead))<=12.00001
