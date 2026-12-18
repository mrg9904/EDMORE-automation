"""Recovery requires independent evidence from the camera."""
import cv2
import numpy as np
import pytest

from orientation import rot
from particle_search import Particle
from targets import enclosing_candidate
from tracked_zones import anticipate_single_row


@pytest.mark.parametrize('issue',[None,'no_candidate','far','competing','bad_size','blank','unrelated'])
def test_middle_size_square_needs_an_independent_detection(issue):
    side=.61
    p=Particle(254.,251.,16.,22.)
    centre=np.array([286.,262.])
    vertices=cv2.boxPoints((tuple(centre),(72.,72.),-25.))
    image=np.ones((512,512),np.float32)
    if issue!='blank':
        cv2.polylines(image,[np.int32(vertices)],True,.50,2)
    cv2.line(image,(90,369),(432,137),.55,3)
    other=Particle(*centre,44.,23.)
    particles=[p,other]
    if issue=='no_candidate':
        particles.pop()
    if issue=='far':
        other.x+=12.
    if issue=='competing':
        particles.append(Particle(*centre,47.,22.))
    if issue=='bad_size':
        other.diameter_nm=52.5
    if issue=='unrelated':
        other.y-=12.
    result=enclosing_candidate(image,side,p,particles)
    if issue:
        assert result is None
    else:
        np.testing.assert_allclose(result.xy,centre,atol=2.1)
        assert result.diameter_nm==pytest.approx(44.,abs=3.)


@pytest.mark.parametrize('issue',[None,'one','no_mate','wrong_beta','weak','wrong_sign','no_confirmation'])
def test_observed_lower_order_can_only_propose_a_new_signed_test(issue):
    pole=np.radians([0.,12.])
    row=np.array([[0.,6.,0.],[0.,-6.,0.],[0.,12.,0.],[0.,-12.,0.]])
    allowed=np.array([[8.,2.,0.],[-8.,-2.,0.]])@rot(*pole)
    missing=np.array([12.,7.,-.22])
    g=np.vstack([row,missing,-missing,allowed])
    chosen=np.c_[row,np.full(len(row),24000.)]
    fit=dict(matched_views=15,support=4,fraction=.95,flux=.93)
    log=dict(fits=[fit],balance=dict(accepted=True,g=row[0]))
    poses=[np.array([a,0.]) for a in np.radians(np.arange(-6,8))]
    patterns=[]
    for k,angle in enumerate(poses):
        spots=np.c_[row[:,:2],np.full(4,34000.)]
        if k==3 or k==5 and issue!='one':
            if k==3 and issue=='wrong_beta':
                angle[1]=.002
            q=(rot(*angle)@missing)[:2]
            strength=2200. if issue=='weak' else 7200.
            spots=np.vstack([spots,[*q,strength]])
            if issue!='no_mate':
                spots=np.vstack([spots,[*(-q),strength]])
        patterns.append(spots)
    calls=[]
    def capture(ab,kind):
        assert kind=='signed_bragg' and ab[1]==0.
        calls.append(ab[0])
        v=rot(*ab)@missing
        if issue=='no_confirmation':
            return ab,np.empty((0,3))
        sign=1 if issue=='wrong_sign' else -np.sign(v[2])
        return ab,np.array([[*(sign*v[:2]),7800.]])
    anticipate_single_row(pole,g,chosen,poses[-1],capture,log,survey=(poses,patterns))
    if issue:
        assert 'before_beta_crossings' not in log
        if issue not in ('wrong_sign','no_confirmation'):
            assert not calls
    else:
        assert len(calls)==2 and abs(calls[1]-calls[0])>.003
        assert log['before_beta_crossings']['from_survey_pairs']
