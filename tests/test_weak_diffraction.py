"""Background subtraction, signal geometry and ambiguity checks on synthetic data."""
import numpy as np
import pytest

import adaptive_zones as policy
from adaptive_fit import (weak_response, geometric_refine, projection_verified,
                          refine_pairs)
from diffraction_peaks import measure_spots
from orientation import project,rot,lattice
from zones_refine import UnreliableZone


def test_spots_over_radial_halo_are_located_subpixel():
    n,cl=512,.295
    px=20/cl/n
    tau=np.array([.002,-.001])
    proj=np.array([.025,-.014])
    origin=(proj/cl+tau)*[1,-1]/px+(n-1)/2
    y,x=np.indices((n,n))
    r=px*np.hypot(x-origin[0],y-origin[1])
    image=9.+680*np.exp(-r/3.)+150*np.exp(-.5*((r-7.)/.95)**2)
    qs=np.array([[6.02,3.22],[-6.02,-3.22],[-9.32,-2.53]])
    for q in qs:
        a,b=(q+tau)*[1,-1]/px+origin-.5
        image+=120*np.exp(-.5*((x-a)**2+(y-b)**2)/(.49/px)**2)
    found=measure_spots(image,cl,proj,tau)
    assert len(found)==3
    for q in qs:
        j=np.argmin(np.linalg.norm(found[:,:2]-q,axis=1))
        np.testing.assert_allclose(found[j,:2],q,atol=.006)
        assert found[j,2]>1000
    assert measure_spots(np.zeros_like(image),cl,proj,tau).shape==(0,3)


def test_projection_uses_singletons_and_recovers_origin():
    rng=np.random.default_rng(10)
    tau=np.zeros(2)
    angles=policy.scan_positions('nanotubes_on_lacey')[policy.arc_indices(12)]
    _,g=lattice('graphite')
    true=np.array([-.018,.026])
    start=true+np.array([.00075,-.00047])
    g=g[g[:,0]>.5]
    data=[]
    for a in angles:
        projected=g@rot(*true)@rot(*a).T
        q=projected[abs(projected[:,2])<.72,:2]
        q=q+[.0024,-.0036]+rng.normal(0.,.00006,q.shape)
        data.append(np.column_stack([q,np.full(len(q),25000.)]))
    rows=project(data,angles,tau)
    record=dict(support=6,observations=len(rows))
    result,_=geometric_refine(rows,angles,g@rot(*start),start,tau,record)
    np.testing.assert_allclose(result,true,atol=2e-5)
    np.testing.assert_allclose(record['origin_mrad'],[.0024,-.0036],atol=.00005)
    assert len(record['view_checks_mrad'])==3 and projection_verified(record)
    record['view_checks_mrad'][0]=1.
    assert not projection_verified(record)
    with pytest.raises(UnreliableZone):
        geometric_refine(rows[:5],angles,g@rot(*start),start,tau,{})


def test_signed_weak_response_and_degenerate_directions():
    q=np.array([[9.,3.],[-3.,12.],[5.,9.]])
    motion=1.3*np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1]])
    u=q/np.linalg.norm(q,axis=1)[:,None]
    true=np.array([.21,-.18])
    values=((motion+true)@u.T)*[.032,-.006,.00001]
    step,idx,_,_,uncertainty=weak_response(q,motion,values)
    np.testing.assert_allclose(step,true,atol=.001)
    assert idx.tolist()==[0,1] and 0<uncertainty<.20
    with pytest.raises(UnreliableZone):
        weak_response(np.array([[8.,0.],[16.,0.]]),motion,values[:,:2])
    with pytest.raises(UnreliableZone):
        weak_response(q,motion,np.zeros_like(values))


def test_weak_correction_must_be_remeasured():
    true=np.array([.071,-.043])
    tau=np.array([.01,-.03])
    q=np.array([[8.,2.],[-3.,11.]])
    u=q/np.linalg.norm(q,axis=1)[:,None]
    def capture(ab,kind):
        axis=rot(*ab)@rot(*true)[2]
        shift=1000*axis[:2]/axis[2]-tau
        signal=(u@shift)*[.031,-.007]
        return ab,np.column_stack([np.vstack([q,-q]),10000*(1+np.r_[signal,-signal])])
    log={}
    start=true+[.00028,.00019]
    out=refine_pairs(capture,start,tau,q,log,conditional=True)
    assert log['weak_fit']['verified']
    np.testing.assert_allclose(out,true,atol=1e-6)
    def bad_verify(ab,kind):
        ab,data=capture(ab,kind)
        if kind=='verify':
            data[0,2]*=1.5
        return ab,data
    with pytest.raises(UnreliableZone,match='failed verification'):
        refine_pairs(bad_verify,start,tau,q,{},conditional=True)


def test_uncertain_projection_needs_three_verified_pairs():
    from adaptive_fit import redundant_probe_allowed
    record=dict(verified_support=True,support=5,weighted_rms_mrad=.002,
                coverage=dict(span_mrad=2.,fraction=.95),view_checks_mrad=[1.4,.1,.2])
    assert redundant_probe_allowed(record) and not projection_verified(record)
    assert not redundant_probe_allowed(dict(record,view_checks_mrad=[1.,2.1,.2]))
    assert not redundant_probe_allowed(dict(record,coverage=dict(span_mrad=.02,fraction=.99)))
    origin=np.array([.12,-.08])
    q=np.array([[8.,2.],[-3.,11.],[7.,9.]])
    tau=np.array([.01,-.03])
    for count in (2,3):
        subset=q[:count]
        unit=subset/np.linalg.norm(subset,axis=1)[:,None]
        seen=[]
        def capture(ab,kind):
            seen.append(kind)
            axis=rot(*ab)@rot(*origin)[2]
            shift=1000*axis[:2]/axis[2]-tau
            signal=(unit@shift)*np.array([.032,-.007,.010])[:count]
            return ab,np.column_stack([np.vstack([subset,-subset]),10000*(1+np.r_[signal,-signal])])
        start=origin+np.array([.0006,.0003])
        log={}
        if count==2:
            with pytest.raises(UnreliableZone,match='redundant'):
                refine_pairs(capture,start,tau,subset,log,redundant=True)
        else:
            fit=refine_pairs(capture,start,tau,subset,log,redundant=True)
            np.testing.assert_allclose(fit,origin,atol=1.e-6)
            assert log['weak_fit']['verified'] and log['weak_fit']['redundant']
            assert seen==['initial']+['probe']*4+['verify']


@pytest.mark.parametrize('bad_first_check',[False,True])
def test_preferred_direction_fit_reuses_the_probe_and_has_a_checked_fallback(bad_first_check):
    true=np.array([.071,-.043])
    q=np.array([[8.,2.],[-3.,11.],[6.,13.]])
    seen=[]
    def capture(ab,kind):
        seen.append(kind)
        axis=rot(*ab)@rot(*true)[2]
        imbalance=q@(1000*axis[:2]/axis[2])*.006
        if bad_first_check and kind=='verify' and seen.count(kind)==1:
            imbalance[0]+=.05
        return ab,np.column_stack([np.vstack([q,-q]),10000*(1+np.r_[imbalance,-imbalance])])
    log={'prefer_directional':True}
    result=refine_pairs(capture,true+[.0007,.0004],np.zeros(2),q,log,
                        conditional=True,redundant=True)
    np.testing.assert_allclose(result,true,atol=1.e-6)
    assert seen.count('probe')==4 and seen.count('initial')==1
    if bad_first_check:
        assert log['directional_rejection']=='Independent check failed'
        assert not log['weak_fit'].get('verified') and seen.count('verify')>1
    else:
        assert log['weak_fit']['verified'] and seen.count('verify')==1


def test_short_scan_does_not_repeat_missing_data_or_claim_convergence():
    log=policy.new_log()
    log.update(extractor='verified',check_coverage=True,early_check=True)
    ordered=[]
    def capture(target,kind):
        ordered.append(tuple(target))
        log['frames']+=1
        return target,np.empty((0,3))
    with pytest.raises(ValueError):
        policy.solve('Au_on_holey_carbon',capture,np.zeros(2),log)
    assert len(ordered)==len(set(ordered))==88
    assert [x['views'] for x in log['fits']]==[8,12,28,56,88]
    assert not log['accepted']


@pytest.mark.parametrize('spot_found',[False,True])
def test_new_target_requires_28_double_checked_empty_views(spot_found):
    from rocking import NoDiffraction
    log=policy.new_log()
    log.update(extractor='verified',early_check=True,check_empty=True)
    reads=[]
    def acquire(target,kind):
        log['frames']+=1
        return target,np.empty((0,3))
    def verify(k):
        reads.append(k)
        return (np.array([[6.,8.,600.]]) if spot_found and k==20 else np.empty((0,3)))
    with pytest.raises(ValueError) as result:
        policy.solve('Au_on_holey_carbon',acquire,np.zeros(2),log,remeasure=verify)
    assert log['frames']==(88 if spot_found else 28)
    assert isinstance(result.value,NoDiffraction)==(not spot_found)
    assert sorted(reads)==list(range(28))


def test_empty_retry_preserves_frames_and_checks_stage(monkeypatch,tmp_path):
    from types import SimpleNamespace as NS
    import zone_solution as s
    p=NS(a=.14,b=-.045)
    current=NS(specimen=NS(stage=NS(position=p)))
    calls=[np.array([p.a,p.b])]
    moves=[]
    monkeypatch.setattr(s,'tilt',lambda m,q,*args:calls.append(q) or q)
    monkeypatch.setattr(s,'move_nm',lambda m,x,y:moves.append([x,y]))
    (tmp_path/'series').mkdir()
    (tmp_path/'series'/'ab.json').write_text('[]')
    (tmp_path/'height.json').write_text('{}')
    (tmp_path/'zones.json').write_text('{}')
    ref=(np.zeros((512,512)),4.)
    with pytest.raises(ValueError):
        s.next_field(current,ref,tmp_path,{'series'})
    s.next_field(current,ref,tmp_path,{'height.json'})
    assert (tmp_path/'height.json').is_file()
    assert (tmp_path/'no_signal'/'series'/'ab.json').read_text()=='[]'
    assert (tmp_path/'no_signal'/'zones.json').exists()
    assert not (tmp_path/'series').exists()
    assert np.max(np.linalg.norm(np.diff(calls,axis=0),axis=1))<=.03
    np.testing.assert_allclose(calls[-1],0.)
    np.testing.assert_allclose(moves,[[1.12*2048,0.]])


def test_square_projection_overrides_a_spurious_intensity_maximum():
    import numpy as np
    from orientation import rot
    from mgo_templates import R200,square_projection
    pole=np.array([-.035,-.069])
    ab=np.array([[.106,0.],[0.,.106],[-.106,0.],[0.,-.106]])
    hk=np.array([[h,k,0] for h in range(-2,3) for k in range(-2,3) if 0<h*h+k*k<=5])
    angle=.32
    c,s=np.cos(angle),np.sin(angle)
    vectors=R200*hk@np.array([[c,s,0],[-s,c,0],[0,0,1]])@rot(*pole)
    spots=[]
    rng=np.random.default_rng(8)
    for tilt in ab:
        q=(vectors@rot(*tilt).T)[:,:2]+[.001,-.002]
        q+=rng.normal(0,.00015,q.shape)
        spots.append(np.column_stack([q,np.full(len(q),2.e5)]))
    fit=square_projection(ab,spots,pole+[-.009,.012],np.zeros(2))
    np.testing.assert_allclose(fit['pole_rad'],pole,atol=.00015)
    assert 14<fit['change_mrad']<16
    np.testing.assert_allclose(fit['origin_mrad'],[.001,-.002],atol=.00015)
    assert square_projection(ab,spots[:3]+[np.empty((0,3))],pole,np.zeros(2)) is None
    assert square_projection(np.zeros_like(ab),[spots[0]]*4,pole,np.zeros(2)) is None
