import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

import diffraction_alignment as alignment
import eucentric
import targets
from nanobeam import point, xy


def test_projector_preserves_selected_particle():
    proj=np.array([-2.34,3.41])
    tau=np.array([-3.24,2.37])
    df=-3500
    image,beam=alignment.projector_steps(proj,tau,df)
    np.testing.assert_allclose(proj+image*10/2500,0,atol=1e-12)
    specimen=-.209*targets.matrix(84.2129-120.3)@image
    np.testing.assert_allclose(specimen+beam,tau*df*.001,atol=1e-12)
    np.testing.assert_allclose(alignment.centre_pixels(proj,tau),[-84.37248,-105.19424],atol=.1)


def test_post_alignment_direct_beam_can_be_weaker_than_a_diffracted_peak():
    from rocking import centre
    y,x=np.indices((512,512)) - 255.5
    central=np.exp(-(x*x+y*y)/6.)*300.
    satellite=np.exp(-((x-82)**2+(y+37)**2)/9.)*600.
    image=central+satellite+3.
    assert np.linalg.norm(centre(image,.295))>8.
    np.testing.assert_allclose(centre(image,.295,near_axis=True),0.,atol=1e-4)
    with pytest.raises(ValueError):
        centre(satellite+3.,.295,near_axis=True)
    with pytest.raises(ValueError):
        centre(np.full_like(image,51.),.295,near_axis=True)


def test_direct_beam_consensus_rejects_intermittently_brighter_satellites():
    from rocking import beam_consensus
    y,x=np.indices((512,512))-255.5
    proj=np.array([-3.2,1.62])
    tau=np.array([-1.7,.45])
    lengths=[.235,.59,.295,.73,.38]
    frames,ambiguous=[],[]
    for i,cl in enumerate(lengths):
        q=proj/cl+tau
        px=20./cl/512
        def disc(centre):
            return 750.*np.exp(-((x*px-centre[0])**2+(y*px+centre[1])**2)/.22)
        beam=disc(q)
        other=disc(q+[3.,1.])
        frames.append(beam+(1.15 if i in (0,2,4) else .13)*other+2.)
        ambiguous.append(beam+other+2.)
    p,t,log=beam_consensus(lengths,frames)
    np.testing.assert_allclose(p,proj,atol=.02)
    np.testing.assert_allclose(t,tau,atol=.03)
    assert len(log['views'])==5 and log['max_residual_mrad']<.02
    with pytest.raises(ValueError,match='Competing'):
        beam_consensus(lengths,ambiguous)
    with pytest.raises(ValueError,match='No consistent'):
        beam_consensus(lengths,[np.zeros_like(beam)]*5)


@pytest.mark.parametrize('verified',[False,True])
def test_stage_targets_optical_axis_even_after_a_failed_verification(tmp_path,monkeypatch,verified):
    import zone_solution as solution
    tau=np.array([2.6,-3.3])
    pole=np.array([.040,-.0097])
    entry=NS(optics=NS(blank=lambda:None,unblank=lambda:None,deflectors=NS()),
             detectors=NS(screen=NS(retract=lambda:None,insert=lambda:None)))
    monkeypatch.setattr(solution,'condense',lambda *a,**kw:23.)
    monkeypatch.setattr(solution,'calibrate',lambda *a,**kw:(np.zeros(2),tau.copy()))
    residual=np.array([.002,-.001]) if verified else tau
    monkeypatch.setattr(solution,'align_diffraction',lambda *a,**kw:(np.zeros(2),residual,verified))
    monkeypatch.setattr(solution,'tilt',lambda m,goal,*args:goal)
    def indexed(*args):
        return pole.copy(),np.zeros(2),np.empty((0,4)),np.empty((0,4)),'MgO',np.array([0,0,1]),'zones'
    result=solution.orient(entry,tmp_path,'MgO_cubes_on_lacey',-3500.,31.,2.7,indexed,True,False,True)
    np.testing.assert_allclose(result['alpha_beta_rad'],pole,atol=1.e-10)
    np.testing.assert_allclose(result['residual_mrad'],0.)
    np.testing.assert_allclose(result['imaging_setting_mrad'],-tau-(residual if verified else 0))


@pytest.mark.parametrize('good',[False,True])
def test_alignment_verifies_and_restores(monkeypatch,tmp_path,good):
    start=np.array([[0.,0.],[2e-8,-3e-8],[4e-7,-5e-7]])
    defl=NS(beam_tilt=point(start[0]),image_shift=point(start[1]),beam_shift=point(start[2]))
    m=NS(optics=NS(deflectors=defl,projector_mode=alignment.DIFF))
    monkeypatch.setattr(alignment,'set_mag',lambda *a:None)
    monkeypatch.setattr(alignment,'length',lambda *a:.295)
    monkeypatch.setattr(alignment,'flu',lambda *a:(None,1))
    monkeypatch.setattr(alignment,'ellipse',lambda *a:(np.zeros(2),17,np.zeros(2)))
    monkeypatch.setattr(alignment,'calibrate',lambda *a:(np.zeros(2),np.zeros(2) if good else np.ones(2)))
    proj=np.array([-2.,3.])
    tau=np.array([-3.,2.])
    p,t,accepted=alignment.align_diffraction(m,tmp_path,proj,tau,-3500,17)
    assert accepted==good
    assert m.optics.projector_mode==alignment.DIFF
    assert json.loads((tmp_path/'optics.json').read_text())['accepted']==good
    if good:
        np.testing.assert_allclose(xy(defl.beam_tilt),-tau*.001)
        np.testing.assert_allclose([p,t],0)
    else:
        np.testing.assert_allclose([xy(defl.beam_tilt),xy(defl.image_shift),xy(defl.beam_shift)],start)
        np.testing.assert_allclose([p,t],[proj,tau])


def test_held_view_compensates_compression_and_accepts_int32():
    # A feature away from the centre contracts about both axes.
    c=127.5
    a=np.zeros((256,256),np.int32)
    a[82:93,203:214]=200
    b=targets.untilt_field(a,np.deg2rad([32,23]),0.)
    i,j=np.indices(a.shape)
    shift=np.array([(b*(j-c)).sum(),(b*(i-c)).sum()])/b.sum()
    np.testing.assert_allclose(shift,[80.5,-40.5]/np.cos(np.deg2rad([23,32])),atol=.1)


@pytest.mark.parametrize('empty',[False,True])
def test_in_place_relock_never_commands_stage(monkeypatch,tmp_path,empty):
    goal=np.array([.025,-.01])
    stage=NS(position=NS(a=goal[0],b=goal[1]))  # no movement API
    optics=NS(deflectors=NS(),focusing=NS(tem=NS()))
    m=NS(specimen=NS(stage=stage),optics=optics)
    old=np.random.default_rng(5).integers(80,100,(512,512),dtype=np.int32)
    new=np.zeros_like(old) if empty else np.roll(old,6,axis=1)
    monkeypatch.setattr(targets,'set_mag',lambda *a:None)
    monkeypatch.setattr(targets,'acquire',lambda *a:(new,.6,{}))
    result=dict(alpha_beta_rad=goal.tolist(),tilt_mrad=[1.,2.])
    ref=(old,.6,np.zeros(2),190000,84.21)
    value=targets.relock(m,ref,-3500,result,tmp_path,hold_tilt=True)
    r=result['relock']
    assert r['hold_tilt'] and r['stage_deg'][0]==r['stage_deg'][1]
    assert r['accepted']!=empty
    if empty:
        np.testing.assert_allclose(value,[-3.5,-7.])
    else:
        np.testing.assert_allclose(value,targets.matrix(84.21)@[3.6,0],atol=.05)


def test_drift_prediction_is_bounded():
    drift=np.array([20.,-12.])
    assert np.linalg.norm(targets.drift_lead(drift,[0,0],.7,45))==pytest.approx(8.)
    for score,elapsed in [(.1,50),(.5,5),(.8,15)]:
        np.testing.assert_array_equal(targets.drift_lead(drift,[0,0],score,elapsed),[0,0])


def test_measurement_on_screen_without_ceta(monkeypatch):
    calls=[]
    screen=NS(insert=lambda:calls.append('insert'),measure_current=lambda:450e-12)
    m=NS(detectors=NS(screen=screen))
    def picture(m,t,n):
        calls.append('flu')
        assert 0<t<=.5
        frame=np.full((n,n),125,np.float32)
        frame[:6,:]=0
        return frame,2.5
    monkeypatch.setattr('nanobeam.flu',picture)
    frame,px,cam=eucentric.screen_height_frame(m)
    assert cam['detector']=='Flucam' and calls==['insert','flu']
    assert px==2.5 and np.min(frame)>120


def test_failed_screen_restarts_whole_pair(monkeypatch,tmp_path):
    from test_eucentric import field,Stage
    stage=Stage()
    m=NS(specimen=NS(stage=stage),optics=NS(focusing=NS(tem=NS(defocus=0.))))
    monkeypatch.setattr(eucentric,'set_mag',lambda *a:None)
    calls=[]
    def screen(_):
        calls.append('screen')
        if len(calls)>1:
            raise eucentric.RegistrationError('weak')
        return field(),2.52,{'detector':'Flucam'}
    def ceta(_,*,series):
        calls.append('ceta')
        return field(),2.52,{'detector':'BM-Ceta'}
    monkeypatch.setattr(eucentric,'screen_height_frame',screen)
    monkeypatch.setattr(eucentric,'acquire',ceta)
    eucentric.adjust(m,tmp_path,screen_first=True)
    trace=json.loads((tmp_path/'height.json').read_text())
    assert trace[0]['fallback']=='BM-Ceta'
    assert calls==['screen']*2+['ceta']*6
    assert all(pair[k]['camera']['detector']=='BM-Ceta' for pair in trace[1:] for k in ('before','after'))
