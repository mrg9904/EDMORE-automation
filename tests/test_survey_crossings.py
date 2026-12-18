"""A two-direction estimate can use broad rocking curves at one fixed beta."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from axis_balance import check_crossings, fit_crossing, joint_estimate, Reflection, Crossing
from orientation import rot


def example(beta,delta):
    pole=np.radians([5.,-3.])
    basis=rot(*pole)
    update=Rotation.from_rotvec(np.r_[-delta[1],delta[0],0.]*.001).as_matrix()
    # Specify two nonparallel Bragg rows by their exact crossing angles.
    g=np.array([[x,y,0.]@rot(np.radians(a),beta) for x,y,a in [(10.,8.,-2.5),(7.,-9.,3.2)]])
    g=np.vstack([g,-g])
    actual=g@basis.T@update.T@basis
    def frame(p):
        projected=actual@rot(*p).T
        y=np.tanh(-21.*projected[:,2]/np.linalg.norm(projected,axis=1))
        return np.c_[projected[:,:2],40000.*(1+y)]
    poses=np.array([[np.radians(a),beta] for a in range(-6,7)])
    return pole,g,actual,frame,poses,[frame(p) for p in poses]


@pytest.mark.parametrize('beta',[-.08,.0,.075])
@pytest.mark.parametrize('bias',[[.66,-.82],[-.48,.26],[1.25,.82]])
def test_two_rows_at_original_beta_before_the_pole(beta,bias):
    pole,g,actual,frame,poses,patterns=example(beta,bias)
    calls=[]
    def measure(ab,kind):
        assert kind=='balance' and ab[1]==beta
        calls.append(ab[0])
        return ab,frame(ab)
    log={}
    target,lattice=check_crossings(pole,g,poses[-1],measure,log,(poses,patterns))
    assert len(calls)==2 and abs(calls[1]-calls[0])>.002
    assert log['balance']['accepted']
    assert len(log['balance']['observations'])==2
    np.testing.assert_allclose(log['balance']['delta_mrad'],bias,atol=.012)
    np.testing.assert_allclose(lattice,actual,atol=.0002)
    assert abs(target[1]-pole[1])>.00025


@pytest.mark.parametrize('problem',['lost','dim','wrong_zero','readback'])
def test_first_verified_row_alone_never_commits_a_correction(problem):
    pole,g,actual,frame,poses,patterns=example(.025,[.73,-.52])
    calls=[]
    def measure(ab,kind):
        calls.append(ab[0])
        peaks=frame(ab)
        if len(calls)==2:
            if problem=='lost':
                peaks=peaks[:1]
            if problem=='dim':
                peaks[:,2]*=.01
            if problem=='wrong_zero':
                peaks[:2,2]*=2.
            if problem=='readback':
                ab=ab+[.0002,0.]
        return ab,peaks
    log={}
    assert check_crossings(pole,g,poses[-1],measure,log,(poses,patterns)) is None
    assert len(calls)==2
    assert not log['survey_crossings']['accepted'] and 'balance' not in log


@pytest.mark.parametrize('problem',['same_direction','one_sign','only_two','wrong_beta','no_change'])
def test_ungrounded_estimates_do_not_trigger_an_extra_exposure(problem):
    bias=[0.,0.] if problem=='no_change' else [.68,-.85]
    pole,g,actual,frame,poses,patterns=example(.02,bias)
    if problem=='same_direction':
        patterns=[p[[0,2]] for p in patterns]
    elif problem=='one_sign':
        patterns=[p[:2] for p in patterns]
    elif problem=='only_two':
        poses,patterns=poses[:2],patterns[:2]
    elif problem=='wrong_beta':
        poses[:-1,1]+=.0005
    def fail(*args):
        pytest.fail('insufficient evidence for a new crossing test')
    assert check_crossings(pole,g,poses[-1],fail,{},(poses,patterns)) is None


def test_collinear_or_conflicting_crossings_are_rejected():
    def row(axis,value):
        r=Reflection(np.ones(3),.1,.5,np.array(axis),18000.)
        return Crossing(r,value,.06,-.02,.002,4)
    x=row([1.,0.],.58)
    y=row([0.,1.],-.35)
    assert joint_estimate([x,x]) is None
    assert joint_estimate([x,y,row([0.,1.],.45)]) is None
    assert joint_estimate([x,y]) is not None
    assert joint_estimate([x]) is None
    assert fit_crossing(x.reflection,[],[],0.) is None


@pytest.mark.parametrize('issue',[
    None,'same_row','small_change','noisy','too_few','uncertain','inconsistent'])
def test_independent_rows_can_have_unequal_slope_precision(issue):
    def row(axis,value,error):
        r=Reflection(np.ones(3),.1,.5,np.array(axis),18000.)
        return Crossing(r,value,error,-.02,.003,5)
    x=row([1.,0.],.52,.24)
    y=row([0.,1.],-.21,.06)
    rows=[x,y]
    if issue=='same_row':
        y.reflection.sensitivity=np.array([.9,.4])
    elif issue=='small_change':
        x.estimate=.24
    elif issue=='noisy':
        x.scatter=.008
    elif issue=='too_few':
        y.views=3
    elif issue=='uncertain':
        x.uncertainty=.35
    elif issue=='inconsistent':
        rows.append(row([0.,1.],.35,.07))
    guess=joint_estimate(rows)
    if issue is None:
        np.testing.assert_allclose(guess[0],[.52,-.21])
        assert guess[1]==pytest.approx(np.hypot(.24,.06))
    else:
        assert guess is None


def test_repeated_exposures_at_one_angle_are_one_view():
    r=Reflection(np.array([9.,8.,0.]),0.,.6,np.array([1.,0.]),20000.)
    angles=np.array([[a,0.] for a in [-.02,-.02,0.,.02,.02]])
    frames=[]
    for ab in angles:
        q=rot(*ab)@r.g
        ratio=np.tanh(-20.*q[2]/np.linalg.norm(r.g))
        frames.append(np.array([[*q[:2],30000.*(1+ratio)],
                                [*(-q[:2]),30000.*(1-ratio)]]))
    assert fit_crossing(r,angles,frames,0.).views==3
