import numpy as np
import pytest

from orientation import rot
from tracked_zones import (anticipate_single_row, lattice_support, signed_crossings,
                           verified_orders, verify_lattice, verify_sparse_pole)
from zones_refine import UnreliableZone


def test_angular_diversity_is_invariant_to_harmonic_order():
    g=np.array([[5.,0.,0.],[-5.,0.,0.],[10.,0.,0.],[-10.,0.,0.],
                [20.,0.,0.],[-20.,0.,0.],[3.,4.,-.22]])
    def support():
        return lattice_support(g,np.zeros(2),np.c_[g[:,:2],np.full(len(g),900.)])
    assert support()==set(range(7))
    g[-1]=[3.,.02,.15]
    assert not support()


@pytest.mark.parametrize('case',['valid','centred','different_row','weak_fit','unbalanced','missing_sign',
                                 'wrong_order','only_one','weak_arrival','wrong_beta'])
def test_predicted_single_row_requires_prior_signed_crossings_and_multiple_orders(case):
    pole=np.radians([0.,12.])
    current=np.radians([9.,0.])
    row=np.array([[0.,6.,0.],[0.,-6.,0.],[0.,12.,0.],[0.,-12.,0.]])
    second=np.array([17.,6.,-.23])
    g=np.vstack([row,second,-second])
    if case=='different_row':
        g=np.vstack([g,np.array([10.,1.,.5])@rot(*pole)])
    chosen=np.c_[g,np.full(len(g),50000.)]
    fit=dict(matched_views=8,support=4,fraction=.3 if case=='weak_fit' else .9,flux=.95)
    log=dict(fits=[fit],balance=dict(accepted=case not in ('unbalanced','centred'),
                                     centred=case=='centred',g=row[0]))
    poses=[]
    def capture(angle,kind):
        assert kind=='signed_bragg' and angle[1]==0.
        pos=rot(*angle)@second
        sign=-np.sign(pos[2])
        if case=='missing_sign':
            sign=1.
        poses.append(angle[0])
        spot=np.array([[*(sign*pos[:2]),3500.]])
        return angle+([0.,.01] if case=='wrong_beta' else [0.,0.]),spot
    def run():
        anticipate_single_row(pole,g,chosen,current,capture,log)
    if case in ('missing_sign','wrong_beta'):
        with pytest.raises(UnreliableZone):
            run()
        assert 'before_beta_crossings' not in log
        return
    run()
    initial=np.c_[row[:,:2],np.full(len(row),18000.)]
    if case in ('different_row','weak_fit','unbalanced'):
        assert not poses and not verified_orders(initial,row[:,:2],log)
        return
    assert len(poses)==2 and log['before_beta_crossings']['beta_deg']==0.
    if case=='wrong_order':
        initial[2,0]=.13
    if case=='only_one':
        initial=initial[[0,1,0,1]]
    if case=='weak_arrival':
        initial[2,2]=200.
    assert verified_orders(initial,row[:,:2],log)==(case in ('valid','centred'))


@pytest.mark.parametrize('case',['good','weak','missing','second_row','only_one','switched','lost'])
def test_optional_signed_check_for_an_observed_row_with_other_allowed_directions(case):
    from probe_lock import TargetLost
    pole=np.radians([0.,12.])
    row=np.array([[0.,6.,0.],[0.,-6.,0.],[0.,12.,0.],[0.,-12.,0.]])
    allowed=np.array([[8.,2.,0.],[-8.,-2.,0.],[16.,4.,0.],[-16.,-4.,0.]])
    extra=allowed@rot(*pole)
    second=np.array([17.,6.,-.23])
    g=np.vstack([row,second,-second,extra])
    n=len(g) if case=='second_row' else 6
    chosen=np.c_[g[:n],np.full(n,38000.)]
    if case=='only_one':
        chosen[2:4,3]=500.
    fit=dict(matched_views=17,support=4,fraction=.96,flux=.85 if case=='weak' else .97)
    log=dict(fits=[fit],balance=dict(centred=True,g=row[0]))
    poses=[np.array([a,0.]) for a in np.radians(np.arange(-8,9))]
    patterns=[np.c_[row[:,:2],np.full(4,18000.)] for _ in poses]
    calls=[]
    def capture(ab,kind):
        assert kind=='signed_bragg' and ab[1]==0.
        calls.append(ab[0])
        if case=='lost':
            raise TargetLost('lost during optional check')
        if case=='missing':
            return ab,np.empty((0,3))
        pos=rot(*ab)@second
        return ab,np.array([[*(-np.sign(pos[2])*pos[:2]),6500.]])
    def run():
        anticipate_single_row(pole,g,chosen,poses[-1],capture,log,survey=(poses,patterns))
    if case=='lost':
        with pytest.raises(TargetLost):
            run()
        return
    run()
    if case in ('weak','only_one','second_row'):
        assert not calls
    elif case=='missing':
        assert 'unconfirmed_crossing' in log and 'before_beta_crossings' not in log
    else:
        assert len(calls)==2
    shown=allowed if case=='switched' else row
    initial=np.c_[shown[:,:2],np.full(4,18000.)]
    assert verified_orders(initial,np.vstack([row,allowed])[:,:2],log)==(case=='good')


@pytest.mark.parametrize('case',['good','single','missing','repeat','flat','partial','collinear'])
def test_arrival_pair_predicts_a_stronger_independent_crossing(case):
    direction=np.array([1.,8.,-1.]) if case!='collinear' else np.array([18.,3.,-.45])
    positive=np.array([[6.,0.,0.],[12.,0.,0.],direction])
    g=np.vstack([positive,-positive])
    chosen=np.c_[g,np.full(len(g),4200.)]
    initial=np.c_[g[:,:2],np.tile([3200.,2900.,950.],2)]
    initial[2,1]+=.062
    initial[5,1]-=.062
    if case=='single':
        initial[1,2]=800.
    if case=='missing':
        initial[5,2]=620.
    balanced=direction if case=='repeat' else [5.,6.,1.]
    log=dict(balance=dict(g=balanced,accepted=True))
    poses=[]
    def acquire(angle,kind):
        assert kind=='independent_pair' and not angle[1]
        poses.append(angle[0])
        v=(rot(*angle)@direction)[:2]
        high=case!='flat' and not (case=='partial' and len(poses)==2)
        return angle,np.array([[*v,3100.],[*(-v),2400. if high else 1000.]])
    def check():
        return verify_sparse_pole(initial,np.zeros(2),g,chosen,acquire,log,
                                  mixed=True,additional=True)
    if case=='good':
        assert check() and log['independent_pair']['from_arrival']
        assert poses[0]<np.arctan(1./8.)<poses[1]
    elif case in ('partial','flat'):
        with pytest.raises(UnreliableZone):
            check()
        assert 'independent_pair' not in log
    else:
        assert not check() and not poses


@pytest.mark.parametrize('defect',[None,'no_pair','few','angle','unstable','crowded'])
def test_weak_phase_requires_independent_geometry_and_distinct_spots(defect):
    g=np.array([[4.5,0.,0.],[-4.5,0.,0.],[0.,7.,.21],[0.,-7.,-.21],
                [7.,5.,.5],[-7.,-5.,-.5]])
    pole=np.zeros(2)
    def spots(angle,indices):
        xy=(g@rot(*angle).T)[indices,:2]
        return np.c_[xy,np.full(len(xy),700.)]
    initial=spots(pole,[0,1,2,3,4])
    if defect=='no_pair':
        initial[1,2]=150.
    if defect=='crowded':
        initial=np.vstack([initial,np.full((12,3),22.)])
    def acquire(angle,kind):
        assert kind=='lattice_check' and abs(angle[1])<1.e-8
        which=[0,1,2,3] if defect=='few' else [0,1,2,3,5]
        if defect=='unstable' and angle[0]>0:
            which=[0,1,2,5]
        frame=spots(angle,which)
        if defect=='angle':
            angle=angle+[.001,0.]
        return angle,frame
    log={}
    def run():
        verify_lattice(pole,g,initial,g[:2,:2],acquire,log)
    if defect is None:
        run()
        assert log['lattice_checks']==[4,4] and log['lattice_distinct']==6
    else:
        with pytest.raises(UnreliableZone):
            run()


@pytest.mark.parametrize('drop',[None,1,2])
def test_minority_phase_requires_both_signs_on_both_sides(drop):
    g=np.array([[6.,0.,0.],[-6.,0.,0.],[0.,8.,-1.],[0.,-8.,1.],[7.,5.,.5]])
    chosen=np.column_stack([g,[8000.,8000.,7500.,7500.,5000.]])
    initial=np.vstack([np.c_[g[:,:2],np.full(5,1500.)],[3.,-12.,200000.]])
    poses=[]
    def acquire(angle,kind):
        poses.append(angle[0])
        assert angle[1]==0. and kind=='independent_pair'
        pair=(rot(*angle)@g[2])[:2]
        return angle,np.array([[*pair,5000.],[*(-pair),200. if len(poses)==drop else 4300.]])
    def check():
        return verify_sparse_pole(initial,np.zeros(2),g,chosen,acquire,{},mixed=True)
    if drop:
        with pytest.raises(UnreliableZone):
            check()
    else:
        assert check()
        assert poses[0]<np.arctan(1./8.)<poses[1]


@pytest.mark.parametrize('defect',[None,'validation','unbalanced','weak','repeat'])
def test_sparse_arrival_requires_new_geometry_beyond_the_rocking_zero(defect):
    g=np.array([[6.,0.,0.],[-6.,0.,0.],[0.,8.,-1.],[0.,-8.,1.],[5.,7.,-.4]])
    chosen=np.column_stack([g,[9000.,9000.,8000.,8000.,6000.]])
    initial=np.vstack([np.c_[g[:4,:2],np.full(4,1500.)],np.full((8,3),28.)])
    if defect=='weak':
        initial[0,2]=500.
    if defect=='repeat':
        chosen=chosen[:4]
    log=dict(fits=[dict(validation=dict(new_views=3 if defect=='validation' else 4,distinct=14))],
             balance=dict(accepted=defect!='unbalanced',g=g[2].tolist()))
    def acquire(angle,kind):
        assert defect is None
        assert kind=='independent_pair' and abs(angle[0]-np.arctan(.4/7))<.0011
        pair=(rot(*angle)@g[4])[:2]
        return angle,np.array([[*pair,1800.],[*(-pair),1500.]])
    ok=verify_sparse_pole(initial,np.zeros(2),g,chosen,acquire,log,mixed=True)
    assert ok==(defect is None)
    if ok:
        assert log['independent_pair']['sparse']


@pytest.mark.parametrize('defect',[None,'unbalanced','one_order','weak','few','same_direction'])
def test_single_row_in_a_mixture_requires_independent_crossings(defect):
    pole=np.zeros(2)
    g=np.array([[6.,0.,0.],[-6.,0.,0.],[12.,0.,0.],[-12.,0.,0.],
                [0.,11.,1.],[0.,-11.,-1.]])
    initial=np.vstack([np.c_[g[:4,:2],np.full(4,35000.)],[19.,1.,200000.]])
    if defect=='one_order':
        initial[2,2]=1200.
    chosen=np.c_[g,np.full(len(g),50000.)]
    fit=dict(views=15,matched_views=9 if defect=='few' else 14,support=8,
             flux=.1 if defect=='weak' else .55,fraction=.63,span=[30.,15.,1.1],
             variation_mrad=.46,correction_mrad=1.07)
    bracket=g[4] if defect=='same_direction' else g[0]
    log=dict(fits=[fit],balance=dict(g=bracket,accepted=defect!='unbalanced'))
    calls=[]
    def acquire(angle,kind):
        calls.append(angle)
        q=rot(*angle)@g[4]
        assert kind=='signed_bragg' and not angle[1]
        return angle,np.array([[*(-np.sign(q[2])*q[:2]),12000.]])
    assert signed_crossings(initial,pole,g,chosen,acquire,log)==(defect is None)
    assert len(calls)==(2 if defect is None else 0)


@pytest.mark.parametrize('defect',[None,'missing','weak','sign','wrong_pose','beta',
                                   'mixed','collinear','mismatch','one_order','one_row'])
def test_reuse_two_signed_survey_reversals_only_with_confirmed_arrival(defect):
    from axis_balance import nearest_crossing
    pole=np.zeros(2)
    row=np.array([[6.,0.,0.],[-6.,0.,0.],[12.,0.,0.],[-12.,0.,0.]])
    other=np.array([[9.,10.,-1.],[-7.,8.,1.5]])
    if defect=='collinear':
        other[1]=[9.,10.,1.]
    g=np.vstack([row,other,-other])
    chosen=np.c_[g,np.full(len(g),25000.)]
    start=np.c_[row[:,:2],np.full(4,5000.)]
    poses,patterns=[],[]
    for v in other:
        for sign in (1,-1):
            alpha=nearest_crossing(sign*v,0.,0.,height=-.0005*(v@v))
            pose=np.array([alpha,0.])
            p=(rot(*pose)@(sign*v))[:2]
            poses.append(pose)
            patterns.append(np.array([[*p,28000.],[*(-p),2400.]]))
    if defect=='missing':
        patterns[0]=patterns[0][:1]
    if defect=='weak':
        patterns[1][0,2]=3300.
    if defect=='sign':
        patterns[0][:,2]=[1200.,24000.]
    if defect=='wrong_pose':
        poses[0][0]+=.04
    if defect=='beta':
        poses[-1][1]=.01
    if defect=='one_order':
        start[-1,2]=300.
    if defect=='one_row':
        chosen=chosen[:5]
    if defect=='mismatch':
        start[0,1]=.2
    fit=dict(matched_views=18,support=5,fraction=.98,flux=.75 if defect=='mixed' else .96)
    log=dict(fits=[fit])
    ok=verified_orders(start,row[:,:2],log,survey=(poses,patterns),pole=pole,g=g,chosen=chosen)
    assert ok==(defect is None)
    if ok:
        assert set(log['before_beta_crossings']['survey_views'])==set(range(4))
    else:
        assert 'before_beta_crossings' not in log


@pytest.mark.parametrize('case',['clean','minority','repeat','weak_fit','collinear',
                                 'one_sign','both_similar','off_detector','readback','faint'])
def test_signed_crossings_require_a_nonparallel_pair_with_reversed_asymmetry(case):
    pole=np.radians([8.,-7.])
    g=np.array([[6.,0.,0.],[-6.,0.,0.],[1.,10.,0.],[-1.,-10.,0.]])@rot(*pole)
    initial=np.array([[6.,0.,900.],[-6.,0.,950.],[12.,0.,550.],[-12.,0.,530.]])
    if case=='collinear':
        g[2:]=2*g[:2]
    chosen=np.c_[g,np.full(4,8000.)]
    fit=dict(span=[25.,17.,2.],matched_views=20,fraction=.93,flux=.95)
    log=dict(fits=[fit])
    if case in ('minority','repeat','weak_fit'):
        fit.update(fraction=.2,flux=.12,validation=dict(new_views=4,distinct=12))
        log.update(balance=dict(accepted=case!='weak_fit',g=g[2 if case=='repeat' else 0]))
    seen=[]
    def observe(angle,kind):
        assert kind=='signed_bragg' and angle[1]==pole[1]
        v=rot(*angle)@g[2]
        sign=1 if not seen else -1
        assert sign*v[2]==pytest.approx(-.0005*(v@v),abs=1.e-8)
        if case=='one_sign':
            sign=1
        seen.append(angle[0])
        if case=='off_detector':
            return angle,np.empty((0,3))
        xy=sign*v[:2]
        spots=np.array([[*xy,1100. if case=='faint' else 3000.],
                        [*(-xy),2500. if case=='both_similar' else 900.]])
        return angle+([0.,.001] if case=='readback' else [0.,0.]),spots
    def run():
        return signed_crossings(initial,pole,g,chosen,observe,log)
    if case in ('clean','minority'):
        assert run()
        assert len(seen)==2 and seen[0]<pole[0]<seen[1]
        assert log['signed_crossings']['strengths']==[[3000.,900.]]*2
    elif case in ('repeat','weak_fit','collinear'):
        assert not run() and not seen
    else:
        with pytest.raises(UnreliableZone):
            run()
        assert 'signed_crossings' not in log


@pytest.mark.parametrize('fault',[
    None,'faint','flat','same_sign','outer_flat','outer_asymmetric','missing','stage'])
def test_broad_pairs_need_both_stronger_signs_on_new_exposures(fault):
    from tracked_zones import measure_crossings
    pole=np.radians([-2.,-6.])
    v=np.array([2.,-7.,0.])@rot(*pole)
    g=np.array([v,-v])
    chosen=np.c_[g,np.full(2,95000.)]
    seen=[]
    def observe(angle,kind):
        assert kind=='signed_bragg' and angle[1]==pole[1]
        q=rot(*angle)@v
        sign=1 if len(seen)%2==0 else -1
        outer=len(seen)>=2
        assert sign*q[2]==pytest.approx(-(.001 if outer else .0005)*(v@v),abs=1.e-8)
        seen.append(angle[0])
        weak=40000. if outer else 80000.
        ratio=1.48 if outer else 1.18
        if fault=='faint':
            weak=4000.
        if fault=='flat' or fault=='outer_flat' and outer:
            ratio=1.04
        if fault=='same_sign' and len(seen)==2:
            ratio=.84
        if fault=='outer_asymmetric' and len(seen)==4:
            ratio=1.22
        xy=q[:2]*sign
        peaks=np.array([[*xy,ratio*weak],[*(-xy),weak]])
        if outer and fault=='missing':
            peaks=peaks[:1]
        if outer and fault=='stage':
            angle=angle+[.00015,0.]
        return angle,peaks
    def run():
        return measure_crossings(np.array([6.,7.]),pole,g,chosen,observe)
    if fault:
        with pytest.raises(UnreliableZone):
            run()
    else:
        result=run()
        assert len(seen)==4 and len(set(seen))==4
        assert result['inner_strengths']==[[94400.,80000.]]*2
        assert result['strengths']==[[59200.,40000.]]*2
        assert np.ptp(result['alpha_deg'])>1.9*np.ptp(result['inner_alpha_deg'])
