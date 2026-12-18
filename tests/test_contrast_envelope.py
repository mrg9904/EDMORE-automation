"""The pattern inside a particle can change with excitation at a new pose."""
import cv2
import numpy as np
import pytest

from probe_lock import TargetLost, locate
from targets import contrast_envelope, matrix


def field(seed=41):
    rng=np.random.default_rng(seed)
    y,x=np.indices((512,512))-255.5
    mask=np.clip((38.-np.hypot(x,y))/5.,0.,1.)
    def texture():
        return cv2.GaussianBlur(rng.normal(size=mask.shape),(0,0),1.4)*mask
    shared=texture()
    return [np.array(1500.+1200.*(.55*shared+texture())+rng.normal(0.,28.,size=x.shape),
                     dtype='float32') for _ in range(2)]


def shift(image,offset):
    t=np.linalg.solve(matrix(84.)@np.diag([.61,-.61]),offset)
    return cv2.warpAffine(image,np.c_[np.eye(2),t],image.shape[::-1],borderMode=cv2.BORDER_REFLECT_101)


def test_signed_and_unsigned_contrast_agree():
    before,after=field()
    offset=np.array([2.,-3.])
    now=contrast_envelope(before,shift(after,offset),.61,84.,np.zeros(2))
    assert now is not None
    np.testing.assert_allclose(now['centre_nm'],offset,atol=1.2)
    assert now['score']>.65
    for invalid in (np.zeros_like(after),np.full_like(after,np.nan),3000.-after,
                    shift(after,[0.,51.])):
        assert contrast_envelope(before,invalid,.61,84.,np.zeros(2)) is None


def test_two_references_and_position_check_are_required(monkeypatch):
    import probe_lock
    before,after=field()
    ref=before,.61,np.zeros(2),190000,84.
    anchors=[(shift(before,[0.,2.]),np.array([0.,2.]))]
    for fn in ('field_registration','local_registration','corroborate','arrival_consensus'):
        monkeypatch.setattr(probe_lock,fn,lambda *args:None)
    target=shift(after,[3.,0.])
    pos,method,_=locate(ref,target,np.zeros(2),anchors,wide_position=np.array([3.,0.]))
    assert method=='contrast_envelope'
    np.testing.assert_allclose(pos,[3.,0.],atol=1.2)
    with pytest.raises(TargetLost):
        locate(ref,target,np.zeros(2),anchors,wide_position=np.array([-6.,0.]))
    with pytest.raises(TargetLost):
        locate(ref,target,np.zeros(2),[])
    with pytest.raises(TargetLost):
        locate(ref,target,np.zeros(2),[(before,np.array([0.,6.]))])
    # A faded view contributes no vote. A contradictory one vetoes the match.
    failed=(np.zeros_like(before),np.zeros(2))
    restored,method,_=locate(ref,target,np.zeros(2),anchors+[failed],
                             wide_position=np.array([3.,0.]))
    np.testing.assert_allclose(restored,pos)
    with pytest.raises(TargetLost):
        locate(ref,target,np.zeros(2),anchors+[(before,np.array([0.,6.])),failed])


def test_recent_consensus_requires_direct_views_and_small_increment(monkeypatch):
    import probe_lock
    image=field()[0]
    offset=np.array([28.,0.])
    original=image,3.33,offset,17500,84.
    monkeypatch.setattr(probe_lock,'field_registration',lambda *a:None)
    destination=np.array([-19.,1.])
    def patch(a,b,px,angle,point):
        return (destination if b is view else positions[id(b)]),.7
    monkeypatch.setattr(probe_lock,'local_registration',lambda *a:dict(centre_nm=destination,score=.7))
    monkeypatch.setattr(probe_lock,'register_final',patch)
    monkeypatch.setattr(probe_lock,'untilt_field',lambda *a,**kw:view)
    view=image.copy()
    anchors=[(image.copy(),np.array([x,0.])) for x in (24.,11.,-13.)]
    positions={id(k):v for k,v in [(image,offset),*anchors]}
    result=locate(original,view,np.zeros(2),anchors)
    assert result[1]=='recent_consensus'
    for prior in [anchors[:2],anchors[::-1]]:
        with pytest.raises(TargetLost):
            locate(original,view,np.zeros(2),prior)
    with pytest.raises(TargetLost):
        locate(original,view,np.zeros(2),anchors,wide_position=np.zeros(2))
    positions[id(anchors[0][0])]=offset
    with pytest.raises(TargetLost):
        locate(original,view,np.zeros(2),anchors)


def test_overlapping_compact_particles_favour_a_separate_crystal(monkeypatch):
    import particle_search as ps
    from particle_search import Particle
    a=np.ones((512,512))
    close=[Particle(250.,255.,10.,18.),Particle(265.,255.,12.,19.),
           Particle(257.,255.,22.,30.)]
    other=Particle(425.,450.,16.,24.)
    adjacent=Particle(310.,300.,14.,18.)
    nested=Particle(311.,299.,10.,20.)
    monkeypatch.setattr(ps,'radial_support',lambda a,px,items:[.85]*len(items))
    assert ps.single_targets(a,1.,close,close+[other])==[other]
    assert ps.single_targets(a,1.,close+[adjacent,nested],close+[adjacent,nested,other])==[adjacent,nested]
    assert ps.single_targets(a,1.,close,close)==close
    monkeypatch.setattr(ps,'radial_support',lambda a,px,items:[.2]*len(items))
    assert ps.single_targets(a,1.,close,close+[other])==close
