import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from alpha_index import estimate
from orientation import lattice, nearest, rot
from probe_lock import TargetLost, WeakField, footprint
from targets import matrix
from tracked_zones import survey_groups, local_refine, sufficient
import tilt_tracking as tracking
from zones_refine import UnreliableZone


def pattern():
    rng = np.random.default_rng(23)
    return cv2.GaussianBlur(rng.normal(500.,80.,(512,512)).astype('float32'),(0,0),1.6)


def test_nearest_zone_minimises_actual_angle_between_optical_axes():
    cell,_=lattice('Fe2O3')
    rotation=Rotation.from_rotvec([.6061919,1.1043947,-.6241313]).as_matrix()
    start=np.deg2rad([0.,-3.5])
    pole,uvw=nearest(rotation,cell,start)
    # This pair is ordered differently by a Euclidean norm in stage angles.
    other=rotation@([-2.,1.,0.]@cell)
    ray=rot(*start)[2]
    assert abs(ray@rot(*pole)[2])>abs(ray@other)/np.linalg.norm(other)
    np.testing.assert_array_equal(np.abs(uvw),[3,0,1])
    np.testing.assert_allclose(np.degrees(pole),[-21.95814,-10.22863],atol=.0001)


@pytest.mark.parametrize('mag,beta,scale,rotation',[
    (190000,2.,46000,83.74),(94000,-8.,28500,83.7769),
    (17500,-9.,17500,83.63),(28500,3.,28500,83.63)])
def test_long_beta_leg_uses_a_wider_fixed_field(mag,beta,scale,rotation):
    ref=(None,None,None,mag,83.63)
    assert tracking.tracking_field(ref,np.deg2rad(beta))==(scale,rotation)


def render(image, delta, initial, actual, px=2.5, angle=83.74):
    axes = matrix(angle) @ np.diag([1.,-1.])
    P = tracking.projection(actual)
    affine = axes.T @ P @ np.linalg.inv(tracking.projection(initial)) @ axes
    c = np.full(2,255.5)
    offset = c-affine@c+axes.T@P@delta/px
    return cv2.warpAffine(image,np.c_[affine,offset],(512,512),borderMode=cv2.BORDER_REFLECT_101)


@pytest.mark.parametrize('shift', [[134.,-4.],[-107.,1.2],[0.,0.]])
def test_signed_motion_and_tilt_shear(shift):
    start, end = np.deg2rad([[9,-3],[9,13]])
    anchor = pattern()
    view = render(anchor,shift,start,end)
    delta,score = tracking.register_wide(anchor,view,2.5,83.74,start,end)
    np.testing.assert_allclose(delta,shift,atol=.25)
    assert score>.85


def test_wrong_texture_or_wrong_predicted_position_fails_closed():
    first = pattern()
    ab = np.zeros(2)
    for second in [np.zeros_like(first),first.T]:
        with pytest.raises(TargetLost):
            tracking.register_wide(first,second,2.5,83.74,ab,ab)
    with pytest.raises(TargetLost,match='prediction'):
        tracking.register_wide(first,first,2.5,83.74,ab,ab,np.array([122.,0.]))


def test_partially_obscured_disc_still_requires_valid_width_and_centre():
    y,x=np.indices((512,512))-255.5
    px=.609
    def frame(r):
        a=np.where(np.hypot(x,y)*px<r,4000.,0.)
        a[abs(x)<25]*=.37
        return cv2.GaussianBlur(a,(0,0),2.4)
    pos,rad,ast,mode=footprint(frame(23),px,23)
    assert mode=='multiple_contours'
    assert np.linalg.norm(pos)<.3 and abs(rad-23)<1 and np.linalg.norm(ast)<3
    for bad in [frame(31),frame(15),np.zeros_like(x),np.full_like(x,65535.)]:
        with pytest.raises(TargetLost):
            footprint(bad,px,23)


def test_partial_shadow_can_bias_a_plausible_half_height_disc():
    from nanobeam import ellipse
    y,x=np.indices((512,512))-255.5
    px=.609
    a=np.where(np.hypot(x,y)*px<23.,4000.,0.)
    a[x*px>12.]*=.39
    image=cv2.GaussianBlur(a,(0,0),1.5)
    c,r,ast=ellipse(image,px)
    assert abs(r-23.)<4. and np.linalg.norm(ast)<3. and np.linalg.norm(c)>2.
    centre,r,_,method=footprint(image,px,23.)
    assert method=='multiple_contours' and np.linalg.norm(centre)<.7


@pytest.mark.parametrize('height,goal,drop', [(10000.,6.,None),(-10000.,-5.,None),
                                             (0.,-5.,None),(15000.,3.,'first'),
                                             (10000.,6.,'after_prediction')])
def test_unknown_beta_signed_walk_backlash_and_retry(tmp_path,monkeypatch,height,goal,drop):
    angle = np.deg2rad([5.,-1.])
    initial = angle.copy()
    anchor = pattern()
    pos = np.zeros(2)
    stage = SimpleNamespace(position=SimpleNamespace(x=0.,y=0.))
    m = SimpleNamespace(specimen=SimpleNamespace(stage=stage))
    verified, frames, movement = [],[],[]
    lost_at = []
    lock = SimpleNamespace(m=m,out=tmp_path,angle=lambda:angle.copy(),optics={'profiles':{150:{}}},radius=17.,
                           reference=(None,None,None,190000,84.21),history=[{'position_nm':[0.,0.]}],
                           verify=lambda reason,**kw:verified.append(reason))
    tracker = tracking.TiltTracker(lock)
    def tilt(m,target,exact):
        angle[:] = target
        return angle.copy()
    def move(m,dx,dy):
        # Consume the first reversal in backlash. Subsequent moves have a
        # hidden drive gain even when readback agrees with the request.
        movement.append(dx)
        if len(movement)==1:
            return
        pos[:] += .82*np.array([dx,dy])
        stage.position=SimpleNamespace(x=stage.position.x+dx*1.e-9,y=stage.position.y+dy*1.e-9)
    def acquire(m,n,series):
        frames.append(angle.copy())
        delta = np.array([height*(np.sin(angle[1])-np.sin(initial[1])),0.])-pos
        im = render(anchor,delta,initial,angle)
        if not lost_at and ((drop=='first' and len(frames)==2) or
                (drop=='after_prediction' and tracker.history[-1]['event']=='predict_xy')):
            lost_at.append(angle[1])
            im *= 0
        return im, 2.5, {}
    for name,fn in dict(tilt=tilt,move_nm=move,acquire=acquire,survey=lambda *a,**k:None).items():
        monkeypatch.setattr(tracking,name,fn)
    target=np.deg2rad(goal)
    tracker.beta(target)
    assert verified==['beta_arrival']
    assert angle[1]==pytest.approx(target)
    assert tracker.beta_nm==pytest.approx(height,abs=60.)
    assert tracker.focus_nm(target)==pytest.approx(height*(1-np.cos(target)),abs=.4)
    assert abs(height*(np.sin(target)-np.sin(initial[1]))-pos[0])<6.
    records=json.loads((tmp_path/'tracking/travel.json').read_text())
    centres=[r for r in records if r['event']=='centred']
    assert centres and not centres[-1]['transit'] and all(r['transit'] for r in centres[:-1])
    assert all(np.linalg.norm(r['residual_nm'])<=.6*lock.radius for r in centres)
    assert len(lost_at)==sum(e['event']=='rollback' for e in records)==int(bool(drop))
    if abs(height)==10000.:
        assert any(e['event']=='predict_xy' for e in records)
    if height==0:
        assert not any(e['event']=='predict_xy' for e in records)
    for index,e in enumerate(records):
        if e['event']=='predict_xy':
            assert records[index+1]['event']=='image'
            if records[index+2]['event']=='rollback':
                assert drop=='after_prediction'
                assert records[index+3]['event']=='image'
                assert records[index+4]['event']=='registered'
            else:
                assert records[index+2]['event']=='registered'
    assert len({p[1] for p in frames})>2
    assert all(abs(e['step_deg'])<1.251 for e in records if e['event']=='centred')


@pytest.mark.parametrize('radius,px,limit',[(17.,2.5,10.2),(23.,2.5,12.8),(23.,6.66,13.8)])
def test_beta_transit_keeps_measured_residual_and_arrival_recentres(monkeypatch,radius,px,limit):
    t=tracking.TiltTracker.__new__(tracking.TiltTracker)
    stage=SimpleNamespace(position=SimpleNamespace(x=0.,y=0.))
    t.m=SimpleNamespace(specimen=SimpleNamespace(stage=stage))
    t.n,t.px,t.gain=512,px,1.
    t.lock=SimpleNamespace(radius=radius)
    t.offset=np.array([1.,0.])
    t.log=lambda *args,**kw:None
    def move(m,x,y):
        stage.position=SimpleNamespace(x=x*1.e-9,y=y*1.e-9)
    monkeypatch.setattr(tracking,'move_nm',move)
    checks=[]
    def measure(prediction):
        checks.append(prediction)
        return -t.offset.copy()
    t._measure=measure
    assert t.centring_limit(True)==pytest.approx(limit)
    residual=t._centre(np.array([8.,0.]),transit=True)
    assert not checks and stage.position.x==0.
    np.testing.assert_array_equal(residual,[8.,0.])
    np.testing.assert_array_equal(t._centre(residual),-t.offset)
    assert len(checks)==1 and stage.position.x==pytest.approx(9.e-9)


@pytest.mark.parametrize('sample,phase',[('Au_on_holey_carbon','Au'),('MgO_small_cubes','MgO'),
                                          ('needles_on_holey','ZnO')])
def test_recover_double_tilt_from_alpha_only(sample,phase):
    ab=np.deg2rad(np.column_stack([np.arange(-12,13),np.full(25,2.)]))
    pole=np.deg2rad([2.,-1.])
    axes=rot(*pole).T@Rotation.from_rotvec([0,0,.355]).as_matrix()
    g=lattice(phase)[1]@axes.T
    spots=[]
    for ang in ab:
        p=g@rot(*ang).T
        z=p[:,2]+.0005*(p*p).sum(1)
        sel=abs(z)<.35
        spots.append(np.c_[p[sel,:2],150000*np.exp(-((z[sel]/.15)**2))])
    result=estimate(sample,ab,spots,np.zeros(2),[0,ab[0,1]])
    assert np.linalg.norm(result[0]-pole)<.001
    assert result[-1]['phase']==phase
    with pytest.raises(UnreliableZone):
        estimate(sample,ab,[np.empty((0,3))]*len(ab),np.zeros(2),[0,0])


def test_secondary_scan_only_after_fixed_beta_groups():
    groups=list(survey_groups(.04))
    assert list(np.cumsum([len(group) for _,group in groups]))==[7,9,11,13,15,17,21,25,33,42]
    assert all(b==.04 for b,_ in groups[:-1])
    assert len(set(x for _,group in groups[:-1] for x in group))==33
    assert sorted(x for _,group in groups[:4] for x in group)==list(range(-4,9))
    assert sorted(x for _,group in groups[:8] for x in group)==list(range(-12,13))
    assert groups[-1][0]!=.04


def test_early_stop_requires_sufficient_independent_reflections():
    good=dict(views=9,support=5,flux=.91,variation_mrad=.43,correction_mrad=1.2)
    assert sufficient(good)
    for key,val in [('support',3),('variation_mrad',.77),('flux',.7),('correction_mrad',2.1)]:
        assert not sufficient(dict(good,**{key:val}))
    assert sufficient(dict(good,views=17,flux=.65))
    assert not sufficient(dict(good,views=17,variation_mrad=1.))


def test_alpha_cadence_uses_increment_and_not_initial_bias():
    tracker=tracking.TiltTracker.__new__(tracking.TiltTracker)
    before=dict(position_nm=[13.,0.],tilt_deg=[-11.,3.])
    after=dict(position_nm=[15.,0.],tilt_deg=[0.,3.],reason='alpha_interval',displacement_nm=[15.,0.])
    tracker.lock=SimpleNamespace(reference=(None,None,None,190000),radius=17.,history=[before,after])
    assert tracker.alpha_interval()==15.
    after['before_xy_nm']=[35.,0.]
    assert tracker.alpha_interval()==5.


def test_early_sweep_accounts_for_accumulated_alpha_travel(tmp_path):
    angle=np.radians([0.,2.])
    history=[dict(position_nm=[0.,0.],tilt_deg=[0.,2.])]
    def verify(reason):
        history.append(dict(position_nm=[0.,0.],tilt_deg=np.degrees(angle).tolist(),
                            reason=reason,displacement_nm=[0.,0.]))
    lock=SimpleNamespace(m=None,out=tmp_path,reference=(None,None,None,190000),
                         angle=lambda:angle.copy(),history=history,radius=17.,verify=verify)
    tracker=tracking.TiltTracker(lock)
    def move(ab):
        angle[:]=ab
        return angle.copy()
    tracker.move=move
    sequence=list(next(survey_groups(angle[1]))[1])
    for a in sequence:
        tracker.alpha(np.radians(a))
    assert len(history)==2
    crossing=15.-2*abs(sequence[0])
    np.testing.assert_allclose(history[-1]['tilt_deg'],[crossing,2.])
    assert tracker.history[-1]['alpha_path_deg']==pytest.approx(15.)
    assert np.degrees(tracker.alpha_path)==pytest.approx(sequence[-1]-crossing)


@pytest.mark.parametrize('mode',['faded','contradiction','moved','repeated'])
def test_alpha_retreat_only_on_weak_image_before_xy(tmp_path,mode):
    angle=np.radians([0.,2.])
    path=[angle.copy()]
    checks=[]
    lock=SimpleNamespace(m=None,out=tmp_path,reference=(None,None,None,190000),
                         angle=lambda:angle.copy(),history=[dict(position_nm=[0.,0.])])
    tracker=tracking.TiltTracker(lock)
    def move(ab):
        angle[:]=ab
        path.append(angle.copy())
        return angle.copy()
    def verify(reason):
        checks.append(reason)
        lock.history.append(dict(position_nm=[0.,0.],reason=reason))
        if mode=='moved':
            lock.history[-1]['xy_readback_nm']=[3.,2.]
        if mode=='contradiction':
            raise TargetLost('Conflicting fields')
        if len(checks)==1 or mode=='repeated':
            raise WeakField('Insufficient contrast')
    tracker.move=move
    lock.verify=verify
    target=np.radians(-12.)
    if mode=='faded':
        np.testing.assert_allclose(tracker.alpha(target),[target,np.radians(2.)])
        assert checks==['alpha_interval','alpha_recovery']
        assert tracker.last_checked[0]==pytest.approx(np.radians(-5.5))
        assert tracker.history[-2]['event']=='alpha_retreat'
    else:
        with pytest.raises(TargetLost):
            tracker.alpha(target)
        assert len(checks)==(2 if mode=='repeated' else 1)
    assert max(abs(np.diff(np.degrees(path)[:,0])))<=1.+1.e-8
    np.testing.assert_allclose(np.degrees(path)[:,1],2.)


def test_predictive_motion_requires_consistent_signed_observations():
    tracker=tracking.TiltTracker.__new__(tracking.TiltTracker)
    tracker.beta_fit=[(.003,30.)]
    assert not tracker.predictable(.02)
    tracker.beta_fit.append((.01,100.))
    assert tracker.predictable(.01) and not tracker.predictable(-.01)
    tracker.beta_fit[-1]=(.01,74.)
    assert not tracker.predictable(.01)
    tracker.beta_fit=[(-.003,30.),(-.01,100.)]
    assert tracker.predictable(-.01) and tracker.beta_nm<0


def test_missing_arrival_spots_never_accept_unrelated_lattice():
    g=np.array([[6.,0.,0.],[-6.,0.,0.]])
    verify=[]
    tracker=SimpleNamespace(check=verify.append)
    def read(a,kind):
        return a,np.empty((0,3))
    with pytest.raises(UnreliableZone):
        local_refine(tracker,np.zeros(2),g,read,{})
    assert verify==['weak_arrival']


@pytest.mark.parametrize('outcome',['correct','weak','parallel','wrong_angle','missing_sign'])
def test_independent_off_axis_confirmation_needs_both_signs(outcome):
    g=np.array([[6.,0.,0.],[0.,8.,-1.],[8.,0.,0.],[12.,0.,0.]])
    chosen=np.column_stack([g,[900.,850.,650.,600.]])
    pole=np.zeros(2)
    stages=[]
    def acquire(angle,kind):
        stages.append(kind)
        spot=g[0,:2]
        if kind=='independent_pair':
            assert angle[1]==pole[1] and 7.<np.degrees(angle[0])<7.3
            if outcome!='parallel':
                spot=(rot(*angle)@g[1])[:2]
            if outcome=='wrong_angle':
                angle=angle+np.array([.0002,0.])
        pair=np.array([[*spot,900.],[*(-spot),800.]])
        if kind=='independent_pair':
            if outcome=='weak':
                pair[1,2]=10.
            if outcome=='missing_sign':
                pair=pair[:1]
        return angle,pair
    log={}
    if outcome=='correct':
        result=local_refine(None,pole,g,acquire,log,chosen)
        np.testing.assert_allclose(result,pole)
        assert 'independent_pair' in log
    else:
        with pytest.raises(UnreliableZone):
            local_refine(None,pole,g,acquire,log,chosen)
    assert stages==['arrival','independent_pair']


def test_beta_arrival_requires_four_reciprocal_matches_and_wide_field():
    from probe_lock import arrival_consensus
    image=pattern()
    anchor=np.zeros(2)
    target=np.array([1.,-2.])
    view=render(image,target,anchor,anchor,px=.61,angle=84.)
    refs=[]
    for dx in (1.,-1.,3.):
        shift=np.array([dx,0.])
        refs.append((render(image,shift,anchor,anchor,px=.61,angle=84.),shift))
    def confirm(anchors,wide):
        return arrival_consensus(image,view,.61,84.,anchor,anchors,wide)
    result=confirm(refs,target)
    np.testing.assert_allclose(result['centre_nm'],target,atol=.2)
    assert confirm(refs[:2],target) is None
    assert confirm(refs,None) is None
    assert confirm(refs,[-7.,0.]) is None
    assert confirm([(image.T,anchor)]+refs[1:],target) is None
    assert confirm([(image,[11.,0.])]+refs[1:],target) is None


@pytest.mark.parametrize('ab',[[69.01,0],[-69.1,0],[0,29.1],[0,-29.1],[np.nan,1]])
def test_reject_outside_planning_margin_before_stage_motion(ab):
    with pytest.raises(TargetLost,match='out of range'):
        tracking.TiltTracker.travel(None,np.deg2rad(ab))


def test_large_beta_goal_is_absolute_and_alpha_is_subdivided():
    angle=np.deg2rad([0.,2.55])
    positions,checks=[],[]
    t=tracking.TiltTracker.__new__(tracking.TiltTracker)
    t.lock=SimpleNamespace(angle=lambda:angle.copy(),history=[dict(displacement_nm=[5.,2.])],
                           reference=(None,None,None,190000))
    def move(goal):
        angle[:]=goal
        positions.append(angle.copy())
        return angle.copy()
    t.last_checked=angle.copy()
    t.alpha_path=0.
    t.move=move
    t.check=checks.append
    t.beta=lambda goal:goal
    assert t.travel(np.deg2rad([-10.47,19.80]))==pytest.approx(np.deg2rad(19.80))
    assert len(positions)==11
    assert np.max(np.abs(np.diff([0]+[a for a,b in positions])))<=np.deg2rad(1.)
    np.testing.assert_allclose([b for a,b in positions],np.deg2rad(2.55))


def test_strong_second_phase_requires_two_independent_views():
    g=np.array([[6,4,.47],[8,6,.32],[7,-6,.41],[7,4,-.3],[-7,6,-.41],[14,-3,.44]])
    pole=np.zeros(2)
    kinds=[]
    def read(a,kind):
        kinds.append(kind)
        q=(g@rot(*a).T)[:,:2]
        return a,np.vstack([np.c_[q,np.full(len(g),900.)],[13.,15.,120000.]])
    log={}
    local_refine(None,pole,g,read,log)
    assert kinds==['arrival','lattice_check','lattice_check']
    assert log['lattice_checks']==[6,6]
    def changed(a,kind):
        return read(a,kind) if a[0]<=0 else (a,np.empty((0,3)))
    with pytest.raises(UnreliableZone,match='lattice check'):
        local_refine(None,pole,g,changed,{})


def test_low_contrast_recovery_requires_consensus(monkeypatch):
    import probe_lock as probe
    origin=np.zeros(2)
    def register(before,after,px,angle,pos,expected):
        return dict(centre_nm=pos,score=.4)
    monkeypatch.setattr(probe,'field_registration',register)
    monkeypatch.setattr(probe,'register_final',lambda b,a,px,r,pos:(pos,.4))
    anchors=[(None,origin),(None,origin+.5)]
    assert probe.corroborate(anchors[:1],None,.6,0,origin) is None
    match=probe.corroborate(anchors,None,.6,0,origin)
    np.testing.assert_allclose(match['centre_nm'],[.25,.25])
    with pytest.raises(TargetLost,match='disagree'):
        probe.corroborate(anchors+[(None,origin+8)],None,.6,0,origin)


def test_first_interval_recovery_requires_an_independent_position(monkeypatch):
    import probe_lock as probe
    image=pattern()
    anchor=image.copy()
    origin=np.zeros(2)
    point=np.array([6.,-3.])
    ref=(image,.6,origin,190000,84.)
    monkeypatch.setattr(probe,'field_registration',lambda *a:None)
    other=point.copy()
    def local(before,*args):
        if before is anchor:
            return dict(centre_nm=other,score=.65)
    monkeypatch.setattr(probe,'local_registration',local)
    monkeypatch.setattr(probe,'register_final',lambda b,*a:(point if b is image else origin,.72))
    pos,method,_=probe.locate(ref,image.copy(),origin,[(anchor,origin)])
    np.testing.assert_allclose(pos,point)
    assert method=='reciprocal_patch'
    other[0]+=10.
    with pytest.raises(TargetLost):
        probe.locate(ref,image.copy(),origin,[(anchor,origin)])


def test_review_uses_new_anchor_after_arrival_and_no_xy_repeat(tmp_path):
    from experiments.review_tracking import steps
    log=[]
    for i in (1,3):
        for j in (i,i+1):
            np.save(tmp_path/f'{j}.npy',np.ones((16,16)))
            log.append(dict(event='image',file=f'{j}.npy',ab_deg=[0,j],px_nm=2.))
        log.append(dict(event='registered',residual_nm=[0.,0.]))
        log.append(dict(event='centred',step_deg=1,ab_deg=[0,i+1]))
        log.append(dict(event='probe',reason='beta_arrival'))
    (tmp_path/'travel.json').write_text(json.dumps(log))
    assert [r['files'] for r in steps(tmp_path)]==[
        ['1.npy','2.npy','2.npy'],['3.npy','4.npy','4.npy']]
