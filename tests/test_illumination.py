"""C2 drives are per hole. The optical column is shared by both projector modes."""
import json
from types import SimpleNamespace as NS
import numpy as np
import pytest
import illumination as light
from nanobeam import point, xy, DIFF, IMG


def instrument():
    holes=[NS(name='150'),NS(name='50')]
    drive=NS(apertures=holes,aperture=holes[0],position=point([8,-3],1e-6))
    deflectors=NS(beam_shift=point([300,-200],1e-9),beam_tilt=point([1,2],1e-3),
                  image_shift=point([3,4],1e-9))
    mags=[NS(nominal=i) for i in [8300,28500,46000,190000]]
    o=NS(aperture_mechanisms=NS(get_mechanism=lambda name:drive),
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
    assert np.allclose(shifts[1:],shifts[1])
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
