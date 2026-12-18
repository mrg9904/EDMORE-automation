"""C2 drives are per hole. The optical column is shared by both projector modes."""
import json
from types import SimpleNamespace as NS
import numpy as np
import pytest
import illumination as light
from nanobeam import point, xy, DIFF, IMG


def test_first_alignment_keeps_beam_closed_during_initial_changes(monkeypatch,tmp_path):
    import probe_lock
    m,_=instrument()
    log=[]
    m.optics.blanker=NS(blank=lambda:log.append('closed'),unblank=lambda:log.append('open'))
    m.detectors.screen=NS(retract=lambda:log.append('up'),insert=lambda:log.append('down'))
    monkeypatch.setattr(probe_lock,'set_mag',lambda m,mag:log.append(mag))
    monkeypatch.setattr(probe_lock,'aperture',lambda m,hole:log.append(hole))
    monkeypatch.setattr(probe_lock,'survey',lambda m:None)
    def first_frame(m,seconds,n):
        log.append((m.optics.spot_size_index,m.optics.intensity))
        raise RuntimeError('test frame')
    monkeypatch.setattr(probe_lock,'flu',first_frame)
    with pytest.raises(RuntimeError,match='test frame'):
        probe_lock.prealign(m,tmp_path)
    assert log==['closed','up','down',8300,50,'open',(5,.513)]


def instrument():
    holes=[NS(name='150'),NS(name='50')]
    drive=NS(apertures=holes,aperture=holes[0],position=point([8,-3],1e-6))
    deflectors=NS(beam_shift=point([300,-200],1e-9),beam_tilt=point([1,2],1e-3),
                  image_shift=point([3,4],1e-9))
    mags=[NS(nominal=i) for i in [8300,28500,46000,190000]]
    o=NS(blank=lambda:None,unblank=lambda:None,
         aperture_mechanisms=NS(get_mechanism=lambda name:drive),
         deflectors=deflectors,projector_mode=DIFF,intensity=.51,spot_size_index=5,
         stigmators=NS(condenser_stigmator=point([.2,.4])),
         focusing=NS(tem=NS(defocus=-1.e-5)),
         magnification=NS(available_values=mags,value=mags[0]))
    return NS(optics=o,detectors=NS(screen=NS(insert=lambda:None))),drive


@pytest.mark.parametrize('hole',[50,150])
@pytest.mark.parametrize('gain',[np.eye(2)*349,np.array([[270.,27.],[-16.,380.]])])
def test_calibrate_disc_then_recall_without_new_exposures(monkeypatch,tmp_path,hole,gain):
    m,drive=instrument()
    d=m.optics.deflectors
    goal=np.array([-9.,5.])
    shifts=[]
    def image(m,t,n):
        shifts.append(xy(d.beam_shift))
        return np.zeros((n,n)),10.
    def measure(*args):
        disp=xy(d.beam_shift)*1e9+[7.,-9.]
        disp+=(gain@(xy(drive.position)*1e6-goal))*(m.optics.intensity-.4786)
        return disp,200.,np.zeros(2)
    monkeypatch.setattr(light,'flu',image)
    monkeypatch.setattr(light,'ellipse',measure)
    cache={}
    row=light.calibrate_hole(m,tmp_path,cache,hole)
    assert row['accepted'] and row['before_nm']>90 and row['after_nm']<.001
    assert ('measured_jacobian_nm_um' in row)==(gain[0,0]!=349)
    np.testing.assert_allclose(xy(drive.position)*1e6,goal,atol=1.e-6)
    assert np.allclose(shifts[0],shifts[1])
    assert np.allclose(shifts[2:],shifts[2])
    assert row['frame_width_px']==row['size']
    assert len(np.load(tmp_path/row['frames']))==len(shifts)
    count=len(shifts)
    drive.position=point([0.,0.])
    light.calibrate_hole(m,tmp_path,cache,hole)
    assert len(shifts)==count
    np.testing.assert_allclose(xy(drive.position)*1e6,goal,atol=1.e-6)
    assert json.loads((tmp_path/'apertures.json').read_text())[str(hole)]['accepted']


def test_illumination_does_not_reset_shared_optics():
    m,drive=instrument()
    d=m.optics.deflectors
    tilt,stig=d.beam_tilt,m.optics.stigmators.condenser_stigmator
    profile={'final_um':[.17,-2.],'beam_nm':[567.,123.]}
    light.survey(m,profile)
    assert m.optics.projector_mode==IMG and m.optics.spot_size_index==1
    assert d.beam_tilt is tilt and m.optics.stigmators.condenser_stigmator is stig
    np.testing.assert_allclose(xy(d.beam_shift)*1e9,profile['beam_nm'])
    np.testing.assert_allclose(xy(d.image_shift),0.)
    np.testing.assert_allclose(xy(drive.position)*1e6,profile['final_um'])
    prev=d.beam_shift
    light.survey(m,profile)
    assert d.beam_shift is prev


def test_blank_intermediate_settings_and_fail_closed_if_setup_fails():
    m,_=instrument()
    o=m.optics
    events=[]
    o.blank=lambda:events.append('off')
    m.detectors.screen.insert=lambda:events.append('protect')
    o.unblank=lambda:events.append(('on',o.projector_mode,o.magnification.value.nominal))
    light.survey(m,mag=46000)
    assert events==['off','protect',('on',IMG,46000)]
    def fail(*args):
        raise ValueError('C2 unavailable')
    o.aperture_mechanisms.get_mechanism=fail
    with pytest.raises(ValueError,match='C2 unavailable'):
        light.survey(m,mag=190000)
    assert events[-2:]==['off','protect']


def test_modern_client_uses_its_blanker_and_protects_the_screen():
    from probe_lock import fresh_screen
    m,_=instrument()
    actions=[]
    m.optics.blanker=NS(blank=lambda:actions.append('off'),unblank=lambda:actions.append('on'))
    screen=m.detectors.screen
    screen.retract=lambda:actions.append('up')
    screen.insert=lambda:actions.append('down')
    fresh_screen(m,hold=True)
    assert actions==['off','up','down']
    fresh_screen(m)
    assert actions[3:]==['off','up','down','on']


@pytest.mark.parametrize('hole,wide,tight',[(150,8300,17500),(50,28500,46000)])
def test_clipped_disc_restarts_both_levels_in_wider_field(monkeypatch,tmp_path,hole,wide,tight):
    m,_=instrument()
    o=m.optics
    o.magnification.available_values.append(NS(nominal=17500))
    shots=[]
    def image(m,t,n):
        shots.append((o.magnification.value.nominal,o.intensity,n))
        return np.ones((n,n)),5.
    def measure(a,px):
        return np.zeros(2),1000. if len(shots)==3 else 150.,np.zeros(2)
    monkeypatch.setattr(light,'flu',image)
    monkeypatch.setattr(light,'ellipse',measure)
    profile=light.calibrate_hole(m,tmp_path,{},hole)
    assert profile['accepted'] and profile['wider_field']=='verify'
    assert [s[0] for s in shots]==[wide,wide,tight,wide,wide]
    assert [s[1] for s in shots[:2]]==[s[1] for s in shots[3:5]]
    assert all(s[2]==256 for s in shots)


def test_partial_first_pair_is_discarded_before_recentering(monkeypatch,tmp_path):
    m,_=instrument()
    o=m.optics
    seen=[]
    def image(m,t,n):
        seen.append((o.magnification.value.nominal,xy(o.deflectors.beam_shift)))
        return np.ones((512,512)),4.
    def measure(a,px):
        return np.array([200. if len(seen)==1 else 0.,0.]),1200. if len(seen)==2 else 150.,np.zeros(2)
    monkeypatch.setattr(light,'flu',image)
    monkeypatch.setattr(light,'ellipse',measure)
    profile=light.calibrate_hole(m,tmp_path,{},50)
    assert profile['wider_field']=='baseline'
    assert [p[0] for p in seen]==[28500,28500,8300,8300,46000,46000]
    assert np.allclose([p[1] for p in seen],seen[0][1],atol=1.e-12)
    assert profile['frame_width_px']==512 and profile['size']==256
    assert profile['before_nm']==0 and profile['after_nm']==0


@pytest.mark.parametrize('xy',[[.34,-.17],[-6.25,1.83],[12.05,-.44]])
def test_subpixel_disc_centre_and_missing_rim(xy):
    y,x=np.indices((256,256))-127.5
    distance=np.hypot(x-xy[0],y+xy[1])
    image=8000.*np.clip(31.6-distance,0.,1.)
    pos,r,_=light.ellipse(image,4.)
    refined=light.refine_disc(image,4.,pos,r)
    np.testing.assert_allclose(refined,4.*np.array(xy),atol=.09)
    image[x<xy[0]-8.]=0.
    np.testing.assert_array_equal(light.refine_disc(image,4.,pos,r),pos)
    np.testing.assert_array_equal(light.refine_disc(image,4.,pos,18.),pos)


def test_lost_disc_restores_aperture_and_rejects_cached_entry(monkeypatch,tmp_path):
    m,drive=instrument()
    start=xy(drive.position)
    cache={}
    measurements=iter([2.,-10.,100.,5000.])
    monkeypatch.setattr(light,'flu',lambda *a:(np.ones((512,512)),5.))
    monkeypatch.setattr(light,'ellipse',lambda *a:(np.array([next(measurements),0]),200.,np.zeros(2)))
    with pytest.raises(ValueError,match='Clipped'):
        light.calibrate_hole(m,tmp_path,cache,150)
    np.testing.assert_allclose(xy(drive.position),start)
    assert not cache[150]['accepted']
    with pytest.raises(ValueError,match='failed'):
        light.calibrate_hole(m,tmp_path,cache,150)


@pytest.mark.parametrize('jac,walk',[(np.diag([8.,.1]),[1,1]),(np.eye(2)*7,[500.,900.]),
                                     (np.eye(2)*7,[float('nan'),10.])])
def test_reject_unphysical_correction(jac,walk):
    with pytest.raises(ValueError):
        light.correction(jac,np.array(walk))
