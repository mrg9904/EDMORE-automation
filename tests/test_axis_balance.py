"""Known rotations and synthetic rocking measurements, independent of the Twin."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from axis_balance import nearest_crossing, balance, harmonic_balance, infer, survey_pairs
from orientation import rot


def test_crossing_uses_both_tilt_axes():
    for beta in (-.13,0.,.22):
        for q in ([-8.,5.,2.],[4.,-5.,2.],[-4.,-5.,-1.]):
            a=nearest_crossing(q,beta,0.)
            assert abs((rot(a,beta)@q)[2])<1.e-8
    assert nearest_crossing([10.,0.,0.],.1,0.) is None


@pytest.mark.parametrize('delta',[[0.,.3],[0.,1.75],[0.,-.5]])
@pytest.mark.parametrize('beta',[-.05,.015,.1])
def test_rocking_centre_constrains_the_sweep_axis_only(delta,beta):
    pole=np.radians([-2.,8.])
    current=np.array([.21,beta])
    g=np.array([[7.,6.,.24],[-5.,8.,-.38]])
    chosen=np.c_[g,[12345.,21640.]]
    reference=rot(*pole)
    change=Rotation.from_rotvec(np.array([-delta[1],delta[0],0.])*.001).as_matrix()
    measured=g@reference.T@change.T@reference
    def acquire(angle,kind):
        assert kind=='balance'
        assert angle[1]==beta
        response=measured@rot(*angle).T
        imbalance=np.clip(50*response[:,2]/np.linalg.norm(response,axis=1),-.85,.85)
        return angle,np.vstack([np.c_[sign*response[:,:2],20000*(1+sign*imbalance)]
                                for sign in (-1,1)])
    log={}
    target,vectors=balance(pole,g,chosen,current,acquire,log)
    assert log['balance']['accepted']
    assert target[1]==pole[1]
    assert len(log['balance']['observations'])==3
    np.testing.assert_allclose(log['balance']['delta_mrad'],delta,atol=.008)
    np.testing.assert_allclose(vectors@rot(*target).T,g@rot(*pole).T,atol=1.e-9)
    ray=rot(*target)@reference.T@change[:,2]
    assert np.linalg.norm(ray[:2])*1000<.01


def test_missing_signs_or_unconstrained_balance_does_not_move_pole():
    g=np.array([[7.,6.,.24],[-5.,8.,-.38]])
    chosen=np.c_[g,[12345.,21640.]]
    def missing(a,kind):
        return a,np.empty((0,3))
    pole=np.zeros(2)
    log={}
    target,vectors=balance(pole,g,chosen,pole,missing,log)
    assert target is pole and vectors is g and not log['balance']['accepted']
    points=[np.array([-1.,-.05,10000]),np.array([1.,.06,10000])]
    assert infer(points) is not None
    assert infer([points[0],points[0]]) is None
    assert infer([points[0],None]) is None
    assert infer([points[0],np.array([1.,np.nan,1000.])]) is None
    assert infer([points[0],np.array([1.,-.049,1000.])]) is None


@pytest.mark.parametrize('flux,centred',[(20000.,True),(1500.,False)])
def test_already_balanced_pair_requires_a_precise_bright_bracket(flux,centred):
    pole=np.zeros(2)
    g=np.array([[1.,10.,0.]])
    def acquire(ab,kind):
        p=rot(*ab)@g[0]
        y=40.*p[2]/np.linalg.norm(p)
        return ab,np.array([[*p[:2],flux*(1+y)],[*(-p[:2]),flux*(1-y)]])
    log={}
    target,_=balance(pole,g,np.c_[g,20000.],pole,acquire,log)
    assert target is pole and not log['balance']['accepted']
    assert bool(log['balance'].get('centred'))==centred


@pytest.mark.parametrize('defect',[None,'unconfirmed','dim','nonmonotone','missing','bad_readback'])
def test_curved_rocking_zero_requires_an_inner_bracket_and_fourth_frame(defect):
    pole=np.zeros(2)
    g=np.array([[0.,10.,0.]])
    calls=[]
    def acquire(angle,kind):
        # A broad plateau on the negative side biases the first secant.
        q=rot(*angle)@g[0]
        x=100.*q[2]
        y=.66*np.tanh(1.9*(.51-x))
        calls.append(x)
        strength=75000.
        if len(calls)==3 and defect=='nonmonotone':
            y=.75
        if len(calls)==4:
            if defect=='missing':
                return angle,np.empty((0,3))
            if defect=='dim':
                strength=3000.
            if defect=='unconfirmed':
                y=.24
            if defect=='bad_readback':
                angle=angle+[0.,.0002]
        return angle,np.array([[*(s*q[:2]),strength*(1+s*y)] for s in (1,-1)])
    log={}
    target,_=balance(pole,g,np.c_[g,12000],pole,acquire,log)
    assert len(calls)==(3 if defect=='nonmonotone' else 4)
    if defect:
        assert target is pole and not log['balance']['accepted']
    else:
        assert log['balance']['inner_bracket'] and log['balance']['accepted']
        assert target[1]==0. and target[0]==pytest.approx(.00051,abs=.00006)
        assert min(calls[:2])<calls[3]<max(calls[:2])


def test_false_interpolation_stays_at_the_initial_pole():
    g=np.array([[1.,9.,.08]])
    pole=np.zeros(2)
    calls=[]
    def acquire(angle,kind):
        calls.append(angle)
        q=rot(*angle)@g[0]
        response=[-.1,.2,.25][len(calls)-1]
        return angle,np.array([[*(s*q[:2]),20000*(1+s*response)] for s in (1,-1)])
    log={}
    target,_=balance(pole,g,np.c_[g,12000],pole,acquire,log)
    assert len(calls)==3 and not log['balance']['accepted'] and target is pole


@pytest.mark.parametrize('dy',[-3.4,3.6])
@pytest.mark.parametrize('defect',[None,'missing','same_sign','bad_check'])
def test_extended_sweep_requires_bracket_and_fresh_zero(dy,defect):
    g=np.array([[0.,10.,0.]])
    pole=np.zeros(2)
    calls=[]
    def acquire(angle,kind):
        calls.append(angle)
        q=rot(*angle)@g[0]
        y=np.tanh(-.095*(1000*q[2]/10.-dy))
        if len(calls)==3:
            if defect=='missing':return angle,np.empty((0,3))
            if defect=='same_sign':y=-y
        if len(calls)==4 and defect=='bad_check':
            y=.3
        return angle,np.array([[*(s*q[:2]),20000*(1+s*y)] for s in (1,-1)])
    log={}
    target,_=balance(pole,g,np.c_[g,12000],pole,acquire,log)
    assert all(a[1]==0. and abs(a[0])<.006 for a in calls)
    if defect:
        assert not log['balance']['accepted'] and target is pole
    else:
        assert len(calls)==4 and log['balance']['extended']
        assert log['balance']['delta_mrad'][1]==pytest.approx(dy,abs=.001)
        assert log['balance']['accepted']


@pytest.mark.parametrize('fault',[None,'same_angle','other_beta','low','one_sided','displaced'])
def test_recover_unmerged_survey_pair_only_from_multiple_angles(fault):
    g=np.array([[1.,10.,0.],[-1.,-10.,0.],[7.,1.,0.],[-7.,-1.,0.]])
    poses=np.radians([[-1.,0.],[1.,0.]])
    if fault=='same_angle':
        poses[1]=poses[0]
    if fault=='other_beta':
        poses[1,1]=.05
    patterns=[np.c_[(g[:2]@rot(*a).T)[:,:2],np.full(2,13000.)] for a in poses]
    if fault=='low':
        patterns[1][1,2]=120.
    if fault=='one_sided':
        patterns[1][1,:2]=patterns[1][0,:2]
    if fault=='displaced':
        patterns[1][0,1]+=.15
    rows=survey_pairs(g,poses,patterns,0.)
    assert len(rows)==int(fault is None)
    def acquire(angle,kind):
        assert fault is None and angle[1]==0. and kind=='balance'
        q=rot(*angle)@g[0]
        y=np.tanh(.06*(1000*q[2]/np.linalg.norm(q)-.35))
        return angle,np.array([[*(s*q[:2]),20000*(1+s*y)] for s in (1,-1)])
    log={}
    pole=np.zeros(2)
    target,_=balance(pole,g,np.c_[g[2:],np.full(2,8000.)],poses[0],acquire,log,
                     survey=(poses,patterns))
    if fault is None:
        assert log['balance']['recovered'] and log['balance']['accepted']
        assert len(log['balance']['observations'])==3 and target[1]==0.
    else:
        assert target is pole and 'balance' not in log


@pytest.mark.parametrize('defect',[None,'absent','wrong','weak','failed_check','insensitive'])
def test_harmonics_support_one_axis_only_after_indexing(defect):
    pole=np.radians([18.,-8.])
    y=[9.,1.,0.] if defect=='insensitive' else [2.,9.,0.]
    g=np.outer([1.,-1.,2.,-2.],y)@rot(*pole)
    goal=pole+np.array([.00088,0.])
    observed=g@rot(*pole).T@rot(*goal)
    def spots(ab):
        qi=observed@rot(*ab).T
        resp=np.tanh(460.*qi[:,2]/np.linalg.norm(qi,axis=1))
        return np.c_[qi[:,:2],50000.*(1+resp)]
    initial=spots(pole)
    if defect=='weak':
        initial[3,2]=300.
    if defect=='wrong':
        initial[2:,2]=initial[2:,2][::-1]
    if defect=='absent':
        initial=initial[:2]
    calls=[]
    def capture(ab,kind):
        assert kind=='balance' and ab[1]==pole[1]
        calls.append(ab)
        if defect=='failed_check' and len(calls)==3:
            return ab,initial
        return ab,spots(ab)
    log={}
    target=harmonic_balance(pole,g,initial,capture,log)
    if defect is None:
        assert len(calls)==3 and log['harmonic_balance']['accepted']
        np.testing.assert_allclose(target,goal,atol=2.e-6)
    else:
        assert target is pole and len(calls)==(3 if defect=='failed_check' else 0)
