"""Replay the measured angle and feedback contract with synthetic signals."""
import numpy as np
import pytest

from adaptive_fit import weak_response
from orientation import rot
from tracked_zones import verified_correction
from zones_refine import UnreliableZone


def fit_input(error):
    q=np.array([[6.,8.],[-8.,6.],[3.,-4.]])
    jac=q/np.linalg.norm(q,axis=1)[:,None]*.03
    motion=np.array([[0.,0.],[0.,1.2],[0.,-1.2]])
    return q,motion,(motion+error)@jac.T


def test_large_step_requires_bounded_mode():
    args=fit_input([.5,1.7])
    with pytest.raises(UnreliableZone):
        weak_response(*args)
    delta,selected,*_=weak_response(*args,bounded=True)
    np.testing.assert_allclose(delta,[.5,1.7],atol=1.e-8)
    assert len(selected)==3
    with pytest.raises(UnreliableZone):
        weak_response(*fit_input([.5,3.2]),bounded=True)
    with pytest.raises(UnreliableZone):
        weak_response(*fit_input([.1,1.9])[:2],fit_input([.1,1.9])[2]+[0,.05,-.025],bounded=True)


@pytest.mark.parametrize("outcome",["normal","lost","worse","stop","finish","second_worse","conflict"])
def test_keep_only_observed_improvements(outcome):
    error=np.array([1.2,-1.4]) if outcome!="normal" else np.array([.35,.1])
    args=fit_input(error)
    delta,ids,j,s,unc=weak_response(*args,bounded=True)
    pole=np.radians([9.,-4.])
    seen=[]
    def measure(trial,kind):
        previous=seen[-1][0] if seen else pole
        angle=rot(*trial)@rot(*pole)[2]
        dx=1000*angle[:2]/angle[2]
        assert np.linalg.norm(trial-previous)<.00122
        seen.append((trial,kind))
        y=j@(error+dx)
        if outcome=="lost":
            y[0]=np.nan
        elif outcome=="worse" or (outcome=="second_worse" and len(seen)==2):
            y=2*j@error
        elif outcome=="stop":
            y=np.zeros_like(y)
        elif outcome=="conflict":
            y=-y
        return dx,y
    record={}
    best=verified_correction(pole,delta,unc,j,s,args[2][0,ids],measure,record)
    if outcome in ("lost","worse"):
        np.testing.assert_array_equal(best,pole)
        assert record.get('rejected')
    elif outcome in ("normal","stop","conflict"):
        assert len(seen)==1 and record.get('verified')
        np.testing.assert_array_equal(best,seen[0][0])
    else:
        assert [k for a,k in seen]==["verify","verify_residual"]
        np.testing.assert_array_equal(best,seen[int(outcome=="finish")][0])
