"""Known motion, focus and shape tests. No Twin or evaluation labels needed."""
import cv2
import numpy as np
import pytest

from eucentric import ALPHA_DIRECTION, joint_height, measure
from filaments import filaments
from lens_drift import (short_motion, magnification_walk, drift_position,
                        velocity, update_position, setup_delay)
from shapes import follow_ends, survey_needles
from targets import local_registration, matrix, untilt_field


def test_exposure_prediction_is_bounded_and_separate_from_readout():
    assert setup_delay(3.,5.)==6.
    assert setup_delay(.1,.2)==3.
    assert setup_delay(500.,50.)==12.
    assert setup_delay(None,np.nan)==6.
    speed=[.15,.08]
    lead=drift_position(speed,4.+setup_delay(3.,5.))
    motion=dict(age_s=4.,velocity_nm_s=speed)
    assert np.linalg.norm(lead)<2.
    np.testing.assert_allclose(lead+update_position(motion,45.,lead),drift_position(speed,49.))


@pytest.mark.parametrize('dx,dy', [(.25,-.55),(-.87,.21),(.01,.12)])
def test_subpixel_displacement_and_rejection(dx,dy):
    a=np.random.default_rng(71).normal(size=(512,512)).astype('float32')
    b=cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),a.shape)
    shift,coherence=short_motion(a,b)
    np.testing.assert_allclose(shift,[dx,dy],atol=.045)
    assert coherence>.99
    assert short_motion(a,np.zeros_like(b)) is None
    assert short_motion(a,a.T) is None
    assert short_motion(a,a[1:]) is None


def test_magnification_walk_has_direction_and_units():
    np.testing.assert_allclose(magnification_walk(17500,1704.,660000),[-3.55,-2.62],atol=.02)
    assert np.all(magnification_walk(190000,155.,830000)>0)
    np.testing.assert_allclose(magnification_walk(28500,1050.,999999),0.)


def test_drift_decay_conservative_limits_and_short_readout():
    v,w=velocity([6,0],30,.6,[.4,0],2)
    assert 0<w<1
    p=drift_position(v,45.)
    assert 0<p[0]<v[0]*45 and p[1]==0
    assert 0<drift_position(v,90)[0]-p[0]<p[0]
    assert np.linalg.norm(drift_position([.9,1.],1200))<=22.000001
    np.testing.assert_allclose(drift_position(v,float('nan')),0.)
    motion=dict(velocity_nm_s=v,age_s=4.)
    assert update_position(motion,5.,p)[0]<0
    assert 0<update_position(motion,200.,p)[0]<=12.
    np.testing.assert_allclose(velocity([100,20],2,.1,None,0)[0],[0,0])


def test_multiscale_registers_weak_features_without_a_false_blank_match():
    rng=np.random.default_rng(112)
    raw=np.full((512,512),500.,np.float32)
    cv2.rectangle(raw,(243,247),(271,262),350,-1)
    cv2.circle(raw,(271,284),3,300,-1)
    noise=lambda: rng.normal(0,35,raw.shape).astype('float32')
    a=raw+noise()
    b=np.roll(raw,(11,-17),axis=(0,1))+noise()
    target=matrix(84.21)@np.array([-17,-11])*.61
    result=local_registration(a,b,.61,84.21,np.zeros(2),target)
    assert len(result['scales_px'])>=2
    np.testing.assert_allclose(result['centre_nm'],target,atol=.55)
    blank=np.ones_like(raw)
    assert local_registration(blank,blank,.61,84.21,np.zeros(2),target) is None
    assert local_registration(a,b,.61,84.21,np.zeros(2),target+100.) is None


def test_correct_coupled_tilt_projection():
    n=512
    c=(n-1)/2
    a,b=.31,-.29
    mat=matrix(83.62)@np.diag([1.,-1.])
    projected=mat.T@np.array([[np.cos(b),np.sin(b)*np.sin(a)],[0.,np.cos(a)]])@mat
    v=np.array([110.,50.])
    y,x=np.mgrid[:n,:n]-c
    u=projected@v
    spot=np.exp(-((x-u[0])**2+(y-u[1])**2)/35)
    frame=untilt_field(spot,[a,b],83.62,shear=True)
    np.testing.assert_allclose([(x*frame).sum()/frame.sum(),(y*frame).sum()/frame.sum()],v,atol=.03)


def test_visible_filament_ends_and_clipped_field():
    raw=np.ones((512,512),np.float32)
    raw[105:369,260]=.76
    raw[105:369,258]=raw[105:369,262]=1.13
    q,=list(filaments(raw,3.3))
    np.testing.assert_allclose(q.xy,[260.,236.5],atol=1.5)
    shifted=np.roll(raw,35,axis=0)
    xy=follow_ends(shifted,3.3,q,q.xy+[0.,-10.],thin=True)
    np.testing.assert_allclose(xy,q.xy+[0.,35.],atol=1.5)
    clipped=np.roll(raw,-105,axis=0)
    assert list(filaments(clipped,3.3))==[]


def test_follow_ends_recovers_when_template_slides_and_rejects_other_orientation():
    raw=np.ones((512,512),np.float32)
    cv2.rectangle(raw,(105,250),(383,259),.62,-1)
    q,=list(survey_needles(raw,3.3))
    shifted=np.roll(raw,(4,35),axis=(0,1))
    xy=follow_ends(shifted,3.3,q,q.xy-[50.,0.],thin=False)
    np.testing.assert_allclose(xy,q.xy+[35.,4.],atol=1.)
    assert follow_ends(shifted.T,3.3,q,q.xy,thin=False) is None


def test_bright_intersection_and_faint_continuation_are_not_an_endpoint():
    s=np.ones((512,512),np.float32)
    cv2.rectangle(s,(95,250),(292,257),.70,-1)
    cv2.rectangle(s,(293,250),(303,257),1.45,-1)
    assert len(list(survey_needles(s,3.3)))==1
    cv2.rectangle(s,(304,250),(511,257),.94,-1)
    assert not list(survey_needles(s,3.3))


def test_local_moving_particle_match_ignores_stationary_illumination():
    from targets import track_patch, Particle
    rng=np.random.default_rng(98)
    image=np.ones((512,512),np.float32)
    cv2.circle(image,(112,260),10,.84,2)
    cv2.circle(image,(112,260),13,1.19,2)
    after=np.roll(image,(5,156),axis=(0,1))
    for a in (image,after):
        a+=rng.normal(0,.015,a.shape)
        a[:,:44]=0.
    p=Particle(112,260,30.,20.)
    xy,score=track_patch(image,after,p.xy,3.3,p)
    np.testing.assert_allclose(xy,[268,265],atol=.5)
    assert score>.2
    with pytest.raises(ValueError):
        track_patch(np.ones_like(image),after,p.xy,3.3,p)


@pytest.mark.parametrize('angle',[0.,20.,-38.])
def test_four_edges_recover_faceted_particle_across_support(angle):
    from shapes import square_outline
    a=np.ones((512,512),np.float32)
    cv2.line(a,(178,0),(318,511),.50,9)
    assert square_outline(a,.61,np.array([253,251.])) is None
    pts=cv2.boxPoints(((248.,260.),(52.,52.),angle))
    cv2.polylines(a,[np.int32(pts)],True,.55,2)
    cv2.line(a,(178,0),(318,511),.50,9)
    p=square_outline(a,.61,np.array([253,251.]))
    np.testing.assert_allclose(p.xy,[248,260],atol=2.)
    assert p.diameter_nm==pytest.approx(31.72,abs=3)


def test_zoom_preserves_identity_and_rejects_ambiguous_copy():
    from targets import compact_match,Particle
    p=Particle(260,245,15.,30.)
    raw=np.ones((512,512),np.float32)
    cv2.ellipse(raw,(260,245),(10,4),15,0,360,.5,-1)
    enlarged=cv2.resize(raw,(1024,1024))[261:773,245:757].copy()
    cv2.circle(enlarged,(170,285),10,.3,-1)
    q,log=compact_match(raw,enlarged,1.25,.625,p)
    assert log['zoom'] and log['peak']>.8
    np.testing.assert_allclose(q.xy,[275.5,229.5],atol=1)
    ambiguous=np.minimum(enlarged,np.roll(enlarged,36,axis=0))
    assert compact_match(raw,ambiguous,1.25,.625,p) is None
    assert compact_match(raw,np.ones_like(enlarged),1.25,.625,p) is None


def test_intersecting_carbon_strands_continue_beyond_all_three_tips():
    from shapes import vertex_continuation
    s=np.ones((130,130),np.float32)
    xy=np.array([65,65])
    direction=np.radians(np.array([20,140,260]))
    axes=np.column_stack([np.cos(direction),np.sin(direction)])
    vertices=np.int32(xy-13*axes)
    cv2.polylines(s,[vertices],True,.55,1)
    assert np.max(vertex_continuation(s,xy,13,20))<.05
    for v,p in zip(axes,vertices):
        cv2.line(s,p,np.int32(xy-46*v),.42,3)
    assert np.min(vertex_continuation(s,xy,13,20))>.35


def test_surrounding_contrast_marks_an_unsegmented_neighbor():
    from particle_search import Particle,surrounding_contrast
    a=np.ones((512,512),np.float32)
    pts=[Particle(x,235,14.,25.) for x in (120,345)]
    for p in pts:
        cv2.circle(a,(p.x,p.y),7,.52,-1)
    np.testing.assert_allclose(surrounding_contrast(a,1.,pts),0.)
    cv2.line(a,(122,248),(127,304),.65,9)
    first,second=surrounding_contrast(a,1.,pts)
    assert first>.4 and second==0
    np.testing.assert_allclose(surrounding_contrast(a*1070.,1.,pts),[first,second],atol=.02)


def test_tracking_support_requires_edges_around_a_compact_object():
    from particle_search import Particle,radial_support
    pts=[Particle(x,100,24.,30.) for x in (65,160,245,340)]
    for scale in (1.,6400.):
        a=np.ones((400,400),np.float32)
        cv2.circle(a,(65,100),12,.52,-1)
        cv2.rectangle(a,(148,88),(172,112),1.4,2)
        cv2.line(a,(229,23),(229,177),.5,4)
        v=radial_support(a*scale,1.,pts)
        assert min(v[:2])>.9 and max(v[2:])<.5
    assert radial_support(a,1.,[])==[]
    assert radial_support(np.zeros_like(a),1.,pts)==[0.]*4


def test_outline_registration_rejects_unrelated_rotations():
    from targets import outline_registration
    def frame(angle,dx):
        a=np.ones((512,512),np.float32)
        pts=cv2.boxPoints(((255.5+dx,255.5),(52.,52.),angle))
        cv2.polylines(a,[np.int32(pts)],True,.55,2)
        return a
    a=frame(20,0.)
    for angle in [21,41]:
        result=outline_registration(a,frame(angle,21),.61,0.,np.zeros(2),np.zeros(2))
        if angle==21:
            np.testing.assert_allclose(result['centre_nm'],[12.8,0.],atol=1.3)
        else:
            assert result is None


def test_full_field_registration_verifies_displacement_along_a_long_edge():
    from targets import field_registration
    a=np.ones((512,512),np.float32)
    cv2.line(a,(251,64),(251,458),.6,5)
    cv2.circle(a,(75,123),9,1.5,-1)
    cv2.circle(a,(442,360),9,.5,-1)
    cv2.circle(a,(410,443),13,.62,-1)
    def check(image):
        b=cv2.warpAffine(image,np.float32([[1,0,3.25],[0,1,4.75]]),image.shape,
                         borderMode=cv2.BORDER_REPLICATE)
        return field_registration(image,b,3.5,0.,np.zeros(2),np.array([11.,-9.]))
    assert check(a) is None  # The edge still dominates the ambiguous peak.
    for i in range(4):
        for j in range(3):
            cv2.circle(a,(52+15*j,240+65*i),6,.5,-1)
    result=check(a)
    np.testing.assert_allclose(result['centre_nm'],[3.25*3.5,-4.75*3.5],atol=.4)
    assert result['reciprocal_error_nm']<.5
    a.fill(1.)
    assert check(a) is None
    a[:,250:255]=.6
    assert check(a) is None


def test_joint_height_separates_feature_relief_from_a_holder_move():
    v=ALPHA_DIRECTION
    u=np.array([-v[1],v[0]])
    rng=np.random.default_rng(8)
    a=cv2.GaussianBlur(rng.normal(size=(512,512)).astype('float32'),(0,0),1.)
    theta,px=.087,2.5
    def pair(sign,z):
        def frame(s):
            return dict(alpha_rad=s*theta,beta_rad=sign*s*theta,
                        xy_m=[0.,0.],z_m=z*1e-9,px_nm=px)
        # Known relief and a common offset of +4 nm at the second Z.
        def project(s):
            p=frame(s)
            sin=np.sin(p['alpha_rad'])
            cos=np.cos(p['alpha_rad'])
            return (v*sin*(cos*(z+4.)+15.)+
                    u*sign*sin*((cos+sin**2)*(z+4.)-cos*15.))/px
        dx,dy=project(1)-project(-1)
        b=cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),a.shape)
        result=measure(a,b,px,-theta,theta,-sign*theta,sign*theta,joint=True)
        return dict(result,before=frame(-1),after=frame(1))
    first,second=pair(1,110.),pair(-1,0.)
    fit=joint_height(first,second)
    assert fit['remaining_nm']==pytest.approx(4.,abs=.45)
    assert fit['relief_nm']==pytest.approx(15.,abs=.45)
    second['before']['xy_m']=[1e-6,0.]
    assert joint_height(first,second) is None
