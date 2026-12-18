"""Three measured alpha views can still constrain steep rocking responses."""
import numpy as np
import pytest

from adaptive_fit import log_imbalance, weak_response
from orientation import rot
from tracked_zones import local_refine
from zones_refine import UnreliableZone


def example():
    q=np.array([[7.,8.],[-6.,10.],[8.,3.5]])
    u=q/np.linalg.norm(q,axis=1)[:,None]
    j=np.array([.82,-.66,.87])[:,None]*u
    return q,j


def test_log_ratio_gradient_beyond_linear_imbalance():
    q,j=example()
    motion=np.array([[0.,0.],[0.,1.2],[0.,-1.2]])
    expected=np.array([.11,-.53])
    values=np.tanh((motion+expected)@j.T)
    with pytest.raises(UnreliableZone):
        weak_response(q,motion,values)
    step,idx,fit,_,_=weak_response(q,motion,values,log_ratio=True)
    np.testing.assert_allclose(step,expected,atol=1.e-6)
    np.testing.assert_allclose(fit,j[idx])
    assert np.isnan(log_imbalance([1.,-.99,np.nan,np.inf])).all()
    # A saturated or highly curved row cannot be the independent witness.
    values[0,:2]=[.999,-.93]
    with pytest.raises(UnreliableZone):
        weak_response(q,motion,values,log_ratio=True)


@pytest.mark.parametrize('error',['missing','wrong','ok'])
def test_new_exposure_is_required_to_accept_a_log_ratio_correction(error):
    q,j=example()
    g=np.c_[np.vstack([q,-q]),np.zeros(6)]
    pole=np.zeros(2)
    bias=np.array([.13,-.45])
    kinds=[]
    def read(angle,kind):
        kinds.append(kind)
        axis=rot(*angle)@rot(*pole)[2]
        delta=1000*axis[:2]/axis[2]
        y=np.tanh(j@(delta+bias))
        if kind=='verify':
            if error=='missing':
                return angle,np.empty((0,3))
            if error=='wrong':
                y=np.tanh(j@(2*bias))
        pair=np.vstack([np.c_[s*q,35000.*(1+s*y)] for s in (1,-1)])
        return angle,pair
    log={}
    final=local_refine(None,pole,g,read,log)
    assert log['local']['response']=='log_ratio'
    assert kinds==['arrival','alpha_probe','alpha_probe','verify']
    if error=='ok':
        assert log['local']['verified']
        np.testing.assert_allclose((rot(*final)@rot(*pole)[2])[:2]*1000,-bias,atol=.001)
    else:
        assert log['local']['rejected']
        np.testing.assert_array_equal(final,pole)


@pytest.mark.parametrize('dim',[True,False])
def test_large_log_ratio_uses_three_bright_pairs_and_bounded_steps(dim):
    q=np.array([[10.,19.],[2.,21.],[16.,-3.8]])
    u=q/np.linalg.norm(q,axis=1)[:,None]
    j=np.array([.28,.27,.14])[:,None]*u
    g=np.c_[np.vstack([q,-q]),np.zeros(6)]
    pole=np.zeros(2)
    bias=np.array([-.30,-1.65])
    motion=np.array([[0.,0.],[0.,1.2],[0.,-1.2]])
    values=np.tanh((motion+bias)@j.T)
    with pytest.raises(UnreliableZone):
        weak_response(q,motion,values,log_ratio=True)
    with pytest.raises(UnreliableZone):
        weak_response(q[:2],motion,values[:,:2],log_ratio=True,bounded=True)
    fit=weak_response(q,motion,values,log_ratio=True,bounded=True)
    np.testing.assert_allclose(fit[0],bias,atol=1.e-6)
    kinds=[]
    def read(angle,kind):
        kinds.append(kind)
        axis=rot(*angle)@rot(*pole)[2]
        delta=1000*axis[:2]/axis[2]
        y=np.tanh(j@(delta+bias))
        counts=np.full(3,35000.)
        if dim and len(kinds)==2:
            counts[2]=1200.
        pair=np.vstack([np.c_[s*q,counts*(1+s*y)] for s in (1,-1)])
        return angle,pair
    log={}
    final=local_refine(None,pole,g,read,log)
    if dim:
        assert 'local' not in log
        np.testing.assert_array_equal(final,pole)
    else:
        assert log['local']['response']=='bounded_log_ratio'
        assert kinds[-2:]==['verify','verify_residual']
        assert all(np.linalg.norm(r['change_mrad'])<=1.20001 and r['after']<r['before']
                   for r in log['local']['steps'])
        np.testing.assert_allclose((rot(*final)@rot(*pole)[2])[:2]*1000,-bias,atol=.002)
