import json
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

import screen_focus as af


def simulate(sign,focus,seed):
    px=.60873893
    y,x=np.indices((512,512))
    x,y=(x-260-sign*4)*px,(y-249+sign*2)*px
    u=x*.8+y*.6
    v=y*.8-x*.6
    base=83.84+sign*.0048*focus
    q=np.hypot(u/(base+sign*8),v/(base-sign*8))
    signal=9000/(1+np.exp(np.clip((q-1)*170,-30,30)))
    rng=np.random.default_rng(seed)
    frame=cv2.GaussianBlur(rng.poisson(signal*20.).astype('float32')/20.,(0,0),2.4)
    return frame+rng.normal(0,2,frame.shape)


@pytest.mark.parametrize('focus',[-30.,0.,18.,164.])
def test_calibrated_signed_defocus(focus):
    a,b=simulate(1,focus,4),simulate(-1,focus,7)
    measured,record=af.estimate(a,b,.60873893,round(focus/40)*40)
    assert measured==pytest.approx(focus,abs=1.)
    assert len(record['estimates_nm'])==3


def test_no_unbounded_focus_or_untrusted_image():
    a,b=simulate(1,0.,4),simulate(-1,0.,7)
    with pytest.raises(ValueError):
        af.estimate(a,b,.60873893,150.)
    for image in [a*0,np.full_like(a,65535.),np.roll(a,180,axis=1)]:
        with pytest.raises(ValueError):
            af.disc(image,.60873893)


def test_restore_illumination_and_preserve_model_on_bad_focus(tmp_path,monkeypatch):
    o=NS(intensity=.65,spot_size_index=1,focusing=NS(tem=NS(defocus=0.)),
         aperture_mechanisms=NS(get_mechanism=lambda name:NS(aperture=NS(name='150'))))
    m=NS(optics=o,detectors=NS(screen=NS(insert=lambda:None)))
    monkeypatch.setattr(af,'set_mag',lambda *args:None)
    monkeypatch.setattr(af,'flu',lambda *args:(np.zeros((512,512)),.60873893))
    result=af.autofocus(m,tmp_path,175.)
    assert not result['accepted'] and af.focus_target(result)==pytest.approx(-232.7)
    assert o.intensity==.65
    assert not json.loads((tmp_path/'focus.json').read_text())['accepted']
