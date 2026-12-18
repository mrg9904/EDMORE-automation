"""A beta arrival image is reusable only in the same pose and camera configuration."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

import probe_lock as pl


def make(monkeypatch,tmp_path):
    clock=[12.]
    monkeypatch.setattr(pl.time,'monotonic',lambda:clock[0])
    state=NS(a=.02,b=.03,x=1.e-6,y=2.e-6,z=5.e-6)
    o=NS(magnification=NS(value=NS(nominal=28500)),value=(111.,222.))
    m=NS(specimen=NS(stage=NS(position=state)),optics=o)
    monkeypatch.setattr(pl.SearchSeries,'illumination',lambda self,m:m.optics.value)
    image=np.ones((512,512),np.float32)
    reference=image,4.1,np.zeros(2),28500,83.77
    probe=pl.ProbeLock(m,tmp_path,reference,-15000,21.,{})
    probe.anchors=[(image,np.ones(2))]
    frame=pl.ArrivalFrame(image,4.1,dict(detector='BM-Ceta'),'wide-010.npy',11.,
                          pl.stage_readback(m),(28500,512,.5,o.value))
    def match(ref,image,scale,angle,anchors,wide):
        assert not anchors and wide is None
        return np.zeros(2),'tips',None
    monkeypatch.setattr(pl,'match_field',match)
    return clock,probe,frame


def test_independent_image_analysis_on_same_bm_ceta_frame(monkeypatch,tmp_path):
    clock,probe,frame=make(monkeypatch,tmp_path)
    note={}
    image,t,info,match=probe._arrival(frame,probe.angle(),note,1)
    assert t==frame.measured_at and image is frame.image
    assert note['tracking_image']=='wide-010.npy' and match[1]=='tips'
    assert (probe.folder/'field-1.npy').exists()


@pytest.mark.parametrize('bad',['elapsed','angle','translation','mag','settings','scale',
                                'detector','size','weak','mismatch','indirect'])
def test_changed_settings_or_weak_evidence_need_independent_frame(monkeypatch,tmp_path,bad):
    clock,probe,frame=make(monkeypatch,tmp_path)
    m=probe.m
    if bad=='elapsed':clock[0]+=5.
    if bad=='angle':m.specimen.stage.position.b-=.001
    if bad=='translation':m.specimen.stage.position.x+=1.e-9
    if bad=='mag':m.optics.magnification.value.nominal=17500
    if bad=='settings':m.optics.value=(111.,223.)
    if bad=='scale':frame.scale=4.3
    if bad=='detector':frame.info['detector']='Flucam'
    if bad=='size':frame.image=np.zeros((256,256))
    if bad=='weak':monkeypatch.setattr(pl,'match_field',lambda *a:(np.zeros(2),'field',.14))
    if bad=='indirect':monkeypatch.setattr(pl,'match_field',lambda *a:(np.zeros(2),'prior_fields',.75))
    if bad=='mismatch':
        def failed(*a):
            raise pl.TargetLost('original template does not match')
        monkeypatch.setattr(pl,'match_field',failed)
    assert probe._arrival(frame,probe.angle(),{},1) is None
    assert not (probe.folder/'field-1.npy').exists()
