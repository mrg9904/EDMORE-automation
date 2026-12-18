"""A common weak response has to predict independent pair gradients."""
import numpy as np
import pytest

from adaptive_fit import pair_signal, pooled_response
from orientation import rot
from tracked_zones import local_refine


def model(q):
    return .009*(q/12.)*np.sum((q/12.)**2,axis=1)[:,None]


@pytest.mark.parametrize('case',['clean','weak','missing','wrong_scale','noise','single_axis',
                                 'two','limit','stationary','saturated','nonfinite'])
def test_consistency_geometry_and_noise_bounds(case):
    q=np.array([[11.,-2.],[3.,-12.],[-10.,5.],[7.,9.]])
    if case=='single_axis':
        q[:,0]=0.
    if case=='two':
        q=q[:2]
    motion=np.array([[0.,0.],[0.,1.2],[0.,-1.2]])
    if case=='stationary':
        motion*=0.
    truth=np.array([.45,-.38]) if case!='limit' else np.array([1.,1.5])
    j=model(q)
    values=np.tanh((motion+truth)@j.T)
    total=np.full(len(q),40000.)
    if case=='weak':
        total[2]=650.
    if case=='missing':
        values[0,0]=np.nan
    if case=='wrong_scale':
        values[:,1]*=-1.
    if case=='noise':
        values[0,1]+=.05
    if case=='saturated':
        values[0,1]=.8
    if case=='nonfinite':
        total[1]=np.inf
    result=pooled_response(q,motion,values,total)
    if case=='clean':
        delta,idx,jac,noise,unc=result
        np.testing.assert_allclose(delta,truth,atol=1.e-8)
        np.testing.assert_allclose(jac,j[idx])
        assert np.all(noise>0.) and 0.<unc<.3
    else:
        assert result is None


def test_pair_totals_require_two_signs_in_the_measured_pattern():
    q=np.array([[6.,8.],[-4.,7.]])
    spots=np.array([[6.,8.,1250.],[-6.,-8.,1750.],[-4.,7.,2200.]])
    ratio,strength=pair_signal(spots,q)
    np.testing.assert_allclose(ratio,[-1./6,np.nan])
    np.testing.assert_array_equal(strength,[3000.,0.])


@pytest.mark.parametrize('case',['improved','worse','lost','small'])
def test_pooled_step_requires_a_fresh_improved_diffraction_pattern(case):
    q=np.array([[11.,-2.],[3.,-12.],[-10.,5.],[7.,9.]])
    g=np.c_[np.vstack([q,-q]),np.zeros(8)]
    bias=np.array([.025,.014]) if case=='small' else np.array([.41,-.57])
    pole=np.radians([-8.,4.])
    g=g@rot(*pole)
    stages=[]
    def read(angle,kind):
        stages.append(kind)
        beam=rot(*angle)@rot(*pole)[2]
        error=bias+1000*beam[:2]/beam[2]
        if kind=='verify':
            if case=='lost':
                return angle,np.empty((0,3))
            if case=='worse':
                error=2.*bias
        y=np.tanh(model(q)@error)
        spots=np.vstack([np.c_[s*q,18000.*(1+s*y)] for s in (1,-1)])
        return angle,spots
    log={}
    final=local_refine(None,pole,g,read,log)
    assert log['local']['response']=='pooled'
    assert stages[:3]==['arrival','alpha_probe','alpha_probe']
    if case=='improved':
        assert log['local']['verified'] and stages[3:]==['verify']
        np.testing.assert_allclose((rot(*final)@rot(*pole)[2])[:2]*1000,-bias,atol=.001)
    else:
        assert (len(stages)==3)==(case=='small')
        np.testing.assert_array_equal(final,pole)
