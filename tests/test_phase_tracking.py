"""Extra checks for motion along extended features and accumulated drift."""
import cv2
import numpy as np
import pytest

import probe_lock as lock
from tilt_tracking import phase_check, register_wide, TargetLost


@pytest.mark.parametrize('fault',[
    None,'central','too_far','no_model','stale_model','weak_phase','no_phase',
    'no_consensus','weak_crop','nonfinite','few'])
def test_conflicting_crop_must_be_rechecked_at_more_scales(monkeypatch,fault):
    from tilt_tracking import resolve_wide_conflict
    centre=np.array([2.6,-3.5])
    prediction=np.array([3.,-3.])
    points=[(np.array(p),.89) for p in ([4.1,-2.9],[-.7,-4.9],[3.7,-3.],[2.9,-3.7])]
    if fault=='central':
        points[0],points[1]=points[1],points[0]
    if fault=='too_far':
        points[1]=(centre+[0.,8.1],.99)
    if fault=='no_model':
        prediction=None
    if fault=='stale_model':
        prediction+=9.
    if fault=='no_consensus':
        points[2]=points[1]
    if fault=='weak_crop':
        points[2]=(points[2][0],.32)
    if fault=='nonfinite':
        points[1]=(np.full(2,np.nan),.9)
    if fault=='few':
        points=points[:2]
    phase=None if fault=='no_phase' else (centre,.45 if fault=='weak_phase' else .88)
    monkeypatch.setattr('tilt_tracking.phase_check',lambda *args:phase)
    result=resolve_wide_conflict(None,None,np.eye(2),prediction,points)
    if fault:
        assert result is None
    else:
        np.testing.assert_array_equal(result[0],centre)
        assert result[1]==.88


def rods():
    image=np.zeros((512,512),np.float32)
    for a,b in [((91,126),(382,352)),((310,102),(468,291)),((126,291),(100,410))]:
        cv2.line(image,a,b,130.,7)
    blurred=cv2.GaussianBlur(image,(0,0),1.1)
    return blurred-cv2.GaussianBlur(blurred,(0,0),6.)


def test_phase_check_needs_prediction_and_spatial_support():
    ref=rods()
    view=np.roll(ref,(3,5),(0,1))
    transform=np.diag([3.,-3.])
    predicted=np.array([14.,-8.])
    pos,confidence=phase_check(ref,view,transform,predicted)
    np.testing.assert_allclose(pos,[15.,-9.],atol=.2)
    assert confidence>.8
    assert phase_check(ref,view,transform,None) is None
    assert phase_check(ref,view,transform,predicted+[60.,0.]) is None
    for invalid in (np.zeros_like(ref),view.T.copy(),-view):
        assert phase_check(ref,invalid,transform,predicted) is None


def test_repeated_texture_cannot_identify_the_target():
    tile=np.random.default_rng(771).normal(size=(32,32)).astype('float32')
    repeated=np.tile(tile,(16,16))
    assert phase_check(repeated,repeated,np.eye(2),np.zeros(2)) is None
    with pytest.raises(TargetLost):
        register_wide(repeated,repeated,3.3,83.,np.zeros(2),np.zeros(2),np.zeros(2))


@pytest.mark.parametrize('difference',[None,2.,14.])
def test_failed_reverse_match_needs_corroborating_phase_and_prediction(monkeypatch,difference):
    data=rods()
    def match(a,b,kind):
        n=len(a)-len(b)+1
        corr=np.zeros((n,n),dtype=np.float32)
        # Just one forward crop and an ambiguous reverse crop.
        if len(b)==2*int(len(data)*.28):
            corr[n//2,n//2]=.37
            match.count+=1
            if match.count==2:
                corr[1,1]=.36
        return corr
    match.count=0
    monkeypatch.setattr(cv2,'matchTemplate',match)
    def phase(a,b,transform,prediction):
        assert np.linalg.norm(prediction)==0.
        return None if difference is None else (np.array([difference,0.]),.91)
    monkeypatch.setattr('tilt_tracking.phase_check',phase)
    def run():
        return register_wide(data,data,3.,83.,np.zeros(2),np.zeros(2),np.zeros(2))
    if difference==2.:
        position,quality=run()
        np.testing.assert_allclose(position,[2.,0.])
        assert quality==.91
    else:
        with pytest.raises(TargetLost,match='reverse check'):
            run()


def test_low_contrast_requires_both_spatial_scales_and_the_prediction(monkeypatch):
    ref=rods()
    view=np.roll(ref,(3,5),(0,1))
    pos=np.array([5.,3.])
    monkeypatch.setattr(cv2,'phaseCorrelate',lambda *args: (tuple(pos),.16))
    calls=[]
    def feature(a,b,shift,radius):
        calls.append(radius)
        return confidences[radius]
    monkeypatch.setattr('tilt_tracking.corner_check',feature)
    confidences={11:.91,16:.87}
    assert phase_check(ref,view,np.eye(2),pos)[1]==.87
    assert calls==[11,16]
    assert phase_check(ref,view,np.eye(2),pos+[17.,0.]) is None
    confidences[16]=.79
    assert phase_check(ref,view,np.eye(2),pos) is None
    confidences[16]=None
    assert phase_check(ref,view,np.eye(2),pos) is None


def test_windowed_check_on_two_signed_fields():
    ref=1200.+rods()
    pos=np.zeros(2)
    prior=np.roll(ref,(1,-3),(0,1))
    anchor=(prior,np.array([-1.8,-.6]))
    now=np.roll(ref,(3,4),(0,1))
    fit=lock.phase_patch(ref,now,.6,0.,pos,anchor)
    np.testing.assert_allclose(fit['centre_nm'],[2.4,-1.8],atol=.15)
    for bad in [(prior,anchor[1]+[0.,3.]),(ref.T,pos)]:
        assert lock.phase_patch(ref,now,.6,0.,pos,bad) is None
    assert lock.phase_patch(ref,np.roll(now,30,1),.6,0.,pos,anchor) is None
    assert lock.phase_patch(ref,now,6.,0.,pos,anchor) is None


def test_first_view_on_a_support_needs_both_outline_and_reciprocity(monkeypatch):
    monkeypatch.setattr(lock,'compact_registration',lambda *args:None)
    ref,view=rods(),rods()
    offset=np.array([2.,-8.])
    patch=offset+[7.,-5.]
    edges=dict(centre_nm=patch+1.,reference_nm=offset+.5)
    back=offset.copy()
    def register(a,b,*args):
        return (patch,.72) if a is ref else (back,.69)
    monkeypatch.setattr(lock,'register_final',register)
    monkeypatch.setattr(lock,'outline_registration',lambda *args:edges)
    def check():
        return lock.verify_compact(ref,view,.61,84.,offset)
    np.testing.assert_allclose(check()['centre_nm'],patch)
    back[1]+=2.
    assert check() is None
    back[:]=offset
    edges['reference_nm']=offset-1.5
    assert check() is None
    edges['reference_nm']=offset
    edges['centre_nm']=patch+[0.,6.]
    assert check() is None
    edges=None
    assert check() is None


def test_tilted_outline_requires_a_second_reciprocal_match(monkeypatch):
    monkeypatch.setattr(lock,'compact_registration',lambda *args:None)
    ref,view,prior=rods(),rods(),rods()
    pos=np.array([2.,1.])
    moved=pos+[1.,-2.]
    previous=moved.copy()
    def register(a,b,*args):
        if b is view:
            return (previous if a is prior else moved),.85
        return pos,.82
    monkeypatch.setattr(lock,'register_final',register)
    monkeypatch.setattr(lock,'outline_registration',
                        lambda *args:dict(centre_nm=moved,reference_nm=pos))
    def check(anchors,wide):
        return lock.verify_compact(ref,view,.61,84.,pos,anchors,wide)
    anchor=[(prior,pos)]
    assert check([],moved) is None
    assert check(anchor,moved+[6.,0.]) is None
    np.testing.assert_allclose(check(anchor,moved)['centre_nm'],moved)
    previous[0]+=3.
    assert check(anchor,moved) is None


@pytest.mark.parametrize('patch,particle,accept',[(5.3,4.6,True),(4.6,5.3,False),(5.2,5.1,False)])
def test_compact_gate_checks_actual_probe_target(monkeypatch,patch,particle,accept):
    import probe_lock
    ref,view=rods(),rods()
    def match(a,b,*args):
        return (np.array([patch,0.]) if a is ref else np.zeros(2)),.8
    monkeypatch.setattr(probe_lock,'register_final',match)
    monkeypatch.setattr(probe_lock,'compact_registration',
                        lambda *a:dict(centre_nm=np.array([particle,0.]),score=.82))
    result=probe_lock.verify_compact(ref,view,.61,84.,np.zeros(2),wide_position=np.zeros(2))
    assert (result is not None)==accept
    if accept:
        assert result['method']=='compact_patch'
        np.testing.assert_array_equal(result['centre_nm'],[particle,0.])


@pytest.mark.parametrize('defect',[None,'weak','outline','far','spread','baseline','one','missing','invalid'])
def test_wide_discrepancy_needs_three_two_scale_registrations(monkeypatch,defect):
    images=[np.zeros((64,64)) for _ in range(4)]
    anchors=[(images[i],np.zeros(2)) for i in (1,2)]
    poses=np.radians([[0.,2.],[6.,2.]])
    if defect=='baseline':
        poses[1]=poses[0]
    if defect=='one':
        anchors.pop()
        poses=poses[:1]
    if defect=='missing':
        poses=None
    wide=np.array([1.,0.])
    if defect=='invalid':
        wide[0]=np.nan
    def tight(frame,view,*args):
        last=frame is images[2]
        x=7.3 if last else 8.1
        if defect=='far':
            x+=1.5
        if defect=='spread' and last:
            x-=2.
        return dict(centre_nm=np.array([x,0.]),score=.72 if defect=='weak' and last else .91,
                    method='outline' if defect=='outline' and last else 'compact_patch')
    monkeypatch.setattr(lock,'verify_compact',tight)
    result=lock.compact_consensus(images[0],images[3],.61,84.,np.zeros(2),anchors,poses,wide)
    assert (result is not None)==(defect is None)
    if result:
        np.testing.assert_allclose(result['centre_nm'],[8.1,0.])


@pytest.mark.parametrize('defect',[None,'too_far','reverse','weak','wrong_field',
                                   'disagreement','single','no_wide','patch','large'])
def test_conflicting_local_position_needs_independent_camera_evidence(monkeypatch,defect):
    frames=[np.ones((64,64))*(1+i/10) for i in range(4)]
    origin=np.array([0.,-10.])
    reference=(frames[0],.61,origin,190000,84.)
    recent=[(f,origin) for f in frames[1:3]]
    wide=None if defect=='no_wide' else np.array([-.8,1.8])
    if defect=='too_far':
        wide=np.array([5.,0.])
    field=np.array([-1.9,3.2])
    local=field+([12.,.4] if defect=='large' else [5.3,.4])
    def match(frame,view,*args):
        if frame is frames[0]:
            return dict(centre_nm=field.tolist(),score=.15 if defect=='weak' else .27)
        if defect=='single' and frame is frames[1]:
            return None
        delta=([5.,0.] if defect=='disagreement' and frame is frames[1] else
               [4.,0.] if defect=='wrong_field' else [.2,.35])
        return dict(centre_nm=(field+delta).tolist(),score=.29)
    def patch(frame,view,*args):
        if view is frames[0]:
            return origin+([2.,0.] if defect=='reverse' else [.1,0.]),.35
        if frame is frames[0]:
            return (local if defect=='patch' else field+[.2,.3]),.35
        fit=match(frame,view)
        return (np.asarray(fit['centre_nm']),.35) if fit else (None,0.)
    monkeypatch.setattr(lock,'field_registration',match)
    monkeypatch.setattr(lock,'register_final',patch)
    monkeypatch.setattr(lock,'local_registration',lambda *a:dict(centre_nm=local,score=.73))
    if defect:
        with pytest.raises(lock.TargetLost):
            lock.locate(reference,frames[3],np.zeros(2),recent,wide_position=wide)
    else:
        xy,method,_=lock.locate(reference,frames[3],np.zeros(2),recent,wide_position=wide)
        assert method=='confirmed_arrival' and np.linalg.norm(xy-field)<.5


def test_compact_crop_distinguishes_a_local_shift_from_the_support():
    from targets import compact_registration
    rng=np.random.default_rng(58)
    ref=rng.normal(1.,.02,(512,512)).astype('float32')
    ref[226:286,226:286]=rng.uniform(.5,1.,size=(60,60))
    view=np.roll(ref,(3,7),axis=(0,1))
    def match(patch):
        return compact_registration(ref,view,.6,0.,np.zeros(2),patch)
    target=np.array([4.2,-1.8])
    np.testing.assert_allclose(match(target)['centre_nm'],target,atol=.15)
    assert match(target+[3.,0.]) is None
    view.fill(0.)
    assert match(target) is None


def test_matching_outlines_require_two_references_and_a_wide_measurement(monkeypatch):
    ref=rods()
    pos=np.array([1.,-3.])
    anchors=[(ref.copy(),pos.copy()),(ref.copy(),pos.copy())]
    def fit(a,b,px,angle,offset,wide):
        return dict(centre_nm=pos.tolist(),reference_nm=pos.tolist())
    monkeypatch.setattr(lock,'outline_registration',fit)
    def check(views,wide):
        return lock.outline_consensus(ref,.6,84.,views,wide)
    assert check(anchors,None) is None
    assert check(anchors[:1],pos) is None
    assert check(anchors,pos+[0.,6.]) is None
    np.testing.assert_allclose(check(anchors,pos)['centre_nm'],pos)
    anchors.append((ref,pos+[7.,0.]))
    assert check(anchors,pos) is None


def test_binned_reciprocal_votes_must_agree_in_nm(monkeypatch):
    ref,view=rods(),rods()
    anchors=[(ref.copy(),np.array([i,0.])) for i in (5.,-6.,-12.)]
    zero=np.array([28.,0.])
    positions={id(a):p for a,p in [(ref,zero),*anchors]}
    target=np.array([-18.,2.])
    confidence={key:.65 for key in positions}
    confidence[id(ref)]=.53
    shift={}
    def crop(a,b,px,angle,pos):
        if b is view:
            return target+shift.get(id(a),0.),confidence[id(a)]
        return positions[id(b)],confidence[id(b)]
    monkeypatch.setattr(lock,'register_final',crop)
    def check():
        return lock.recent_field(ref,view,6.66,83.,zero,anchors)
    np.testing.assert_allclose(check()['centre_nm'],target)
    shift[id(ref)]=[0.,3.]
    assert check() is None
    shift.clear()
    confidence[id(ref)]=.49
    assert check() is None
    for key in confidence:
        confidence[key]=.52
    assert check() is None


def test_compact_recent_match_requires_original_and_three_close_votes(monkeypatch):
    ref,view=rods(),rods()
    anchors=[(ref.copy(),np.array([i,0.])) for i in (-4.,-6.,0.)]
    zero=np.zeros(2)
    positions={id(a):p for a,p in [(ref,zero),*anchors]}
    votes={key:np.array([1.,-1.]) for key in positions}
    quality={key:.7 for key in positions}
    def crop(a,b,px,angle,pos):
        if b is view:
            return votes[id(a)],quality[id(a)]
        return positions[id(b)],quality[id(b)]
    monkeypatch.setattr(lock,'register_final',crop)
    def check():
        return lock.recent_field(ref,view,.6,84.,zero,anchors)
    np.testing.assert_allclose(check()['centre_nm'],[1.,-1.])
    votes[id(ref)]=np.array([5.2,-1.])
    assert check() is None
    for key in votes:
        votes[key]=np.array([5.5,0.])
    assert check() is None
    for key in votes:
        votes[key]=zero
    quality[id(ref)]=.6
    assert check() is None
    quality[id(ref)]=.7
    anchors.pop()
    assert check() is None


def test_independent_wide_position_must_support_every_direct_anchor(monkeypatch):
    monkeypatch.setattr(lock,'field_registration',
                        lambda a,b,px,angle,pos,offset:dict(centre_nm=pos,score=.6))
    monkeypatch.setattr(lock,'register_final',lambda a,b,px,angle,pos:(pos,.5))
    anchors=[(None,np.array([0.,y])) for y in (-1.8,1.8,.5)]
    def check(wide,views=anchors):
        return lock.corroborate(views,None,.6,85.,np.zeros(2),wide)
    np.testing.assert_allclose(check([0.,0.])['centre_nm'],[0.,.25])
    for wide in (None,[0.,1.],[0.,np.nan]):
        with pytest.raises(TargetLost):
            check(wide)
    with pytest.raises(TargetLost):
        check([0.,0.],anchors[:2])


@pytest.mark.parametrize('fault',[None,'same_side','change_beta','scatter','height','wide','sideways'])
def test_interpolate_only_physical_parallax_at_bracketed_tilt(fault):
    angles=np.radians([[-8.,4.],[-4.,4.],[8.,4.],[10.,4.]])
    target=np.radians([2.,-3.])
    centre=np.array([2.,-2.])
    points=np.tile(centre,(len(angles),1))
    points[:,1]+=(75. if fault=='height' else 16.)*(np.tan(angles[:,0])-np.tan(target[0]))
    if fault=='same_side':
        target[0]=.2
    if fault=='change_beta':
        angles[1,1]=.09
    if fault=='scatter':
        points[1,1]+=2.5
    if fault=='sideways':
        points[2,0]+=2.
    wide=centre+([0.,6.] if fault=='wide' else [0.,3.])
    pred=lock.parallax_position(points,angles,target,wide)
    if fault is None:
        np.testing.assert_allclose(pred,centre)
    else:
        assert pred is None
