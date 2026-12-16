"""Synthetic tests for the common all-material acquisition policy."""
import numpy as np
import pytest

import adaptive_zones as az
import rocking
from adaptive_fit import fit_projections, refine_pairs, opposite_spots
from orientation import rot, lattice, project
from zone_solution import select_magnification
from zones_refine import UnreliableZone


@pytest.mark.parametrize('error,n',[(0.,3),(.09,5)])
def test_initial_calibration_reuses_first_three(monkeypatch,error,n):
    reads=[]
    def set_length(m,v):
        m['cl']=v
        return v
    monkeypatch.setattr(rocking,'length',set_length)
    monkeypatch.setattr(rocking,'flu',lambda *args:(None,None))
    def beam(_,v):
        reads.append(v)
        return np.array([1.,-1.])/v+np.array([.1+error*(len(reads)==3),.15])
    monkeypatch.setattr(rocking,'centre',beam)
    record={}
    state={}
    rocking.calibrate(state,adaptive_log=record)
    assert len(reads)==len(set(reads))==record['frames']==n
    assert state['cl']==.295


def test_high_mag_requires_verified_margin_and_available_step():
    r=dict(optics_aligned=True,relock=dict(accepted=True,hold_tilt=True,
           measured_nm=[1,3],expected_nm=[1,1],score=.8,lead_nm=[0.,0.]))
    def mag(overview=190000, size=15, available=(660000,830000)):
        return select_magnification(overview,size,r,available)[0]
    assert mag()==830000
    assert mag(17500)==mag(28500)==mag(size=38)==mag(available=[660000])==660000
    r['relock']['lead_nm']=[7,1]
    assert mag()==660000
    r['relock'].update(lead_nm=[0,0],measured_nm=[15.1,1])
    assert mag()==660000
    r['relock'].update(accepted=False,measured_nm=None)
    assert mag()==660000


@pytest.mark.parametrize('material',['Au','Ag','Fe2O3','ZnO','graphite','MgO'])
def test_fit_uses_measured_projections_for_each_lattice(material):
    ab=az.scan_positions('Au_on_holey_carbon')[az.arc_indices(12)]
    R=rot(.04,.06).T
    A,G=lattice(material)
    views=[]
    for a in ab:
        g=G@R.T@rot(*a).T
        q=g[abs(g[:,2]+.0005*(g*g).sum(1))<.65,:2]
        views.append(np.column_stack([q,np.full(len(q),5000.)]))
    rows=project(views,ab,np.zeros(2))
    goal,uvw,_,n,residual=fit_projections(material,rot(.041,.058).T,rows,ab,np.zeros(2))
    # The nearest low-index pole need not be [001] for a long c axis.
    import itertools
    possible=[]
    for h,k,l in itertools.product(range(-3,4),repeat=3):
        if not (h or k or l) or (A[1,0] and abs(h-k)>3):
            continue
        x,y,z=R@A.T@[h,k,l]
        if z>0:
            possible.append([np.arctan2(y,z),-np.arctan2(x,np.hypot(y,z))])
    np.testing.assert_allclose(goal,min(possible,key=np.linalg.norm),atol=1.e-5)
    assert n>12 and residual<1e-5


def test_independent_friedel_response_and_sign():
    true=np.array([.071,-.043])
    tau=np.array([.01,-.03])
    q=np.array([[8.,2.],[-3.,11.],[6.,13.]])
    def acquire(ab,kind):
        axis=rot(*ab)@rot(*true)[2]
        shift=1000*axis[:2]/axis[2]-tau
        signal=q@shift*.01
        return ab,np.column_stack([np.vstack([q,-q]),10000*(1+np.r_[signal,-signal])])
    log={}
    result=refine_pairs(acquire,true+[.0007,.0004],tau,q,log)
    assert len(log['corrections'])>=2
    np.testing.assert_allclose(result,true,atol=5e-6)
    with pytest.raises(UnreliableZone):
        opposite_spots(acquire(true,'initial')[1],q[:1])


def test_fallback_collects_every_angle_exactly_once():
    log=az.new_log()
    def empty(pos,kind):
        log['frames']+=1
        return pos,np.empty((0,3))
    with pytest.raises(ValueError):
        az.solve('Au_on_holey_carbon',empty,np.zeros(2),log)
    assert log['frames']==88
    assert sorted(log['scan_frames'].values())==list(range(88))


def test_lacey_cube_replaces_spurious_corner_target():
    import cv2
    from targets import Particle, whole_cubes
    s=np.ones((512,512),np.float32)
    pts=cv2.boxPoints(((268.,244.),(101.,104.),32.)).astype(np.int32)
    cv2.fillConvexPoly(s,pts,.58)
    cv2.line(s,(196,264),(335,226),.81,4)
    corner=Particle(247.,201.,11.,17.)
    outside=Particle(50.,370.,20.,22.)
    matches=whole_cubes(s,.61,[corner,outside])
    assert corner not in matches and outside in matches
    cube,=[p for p in matches if p is not outside]
    np.testing.assert_allclose(cube.xy,[268.,244.],atol=2.)
    assert 60 < cube.diameter_nm < 67
