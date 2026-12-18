"""At wide field the survey stays full size even when tracking uses binning."""
import cv2
import numpy as np
import pytest

import probe_lock as lock
from targets import matrix


def images():
    rng=np.random.default_rng(510)
    first=cv2.GaussianBlur(rng.normal(1500.,200.,(1024,1024)).astype('float32'),(0,0),3.)
    half=cv2.resize(first,(512,512),interpolation=cv2.INTER_AREA)
    return (first,3.33,np.zeros(2),17500,83.63),half


def test_half_sampling_matches_in_specimen_coordinates():
    ref,binned=images()
    delta=np.array([1.4,-2.7])
    view=cv2.warpAffine(binned,np.c_[np.eye(2),delta],(512,512),borderMode=cv2.BORDER_REFLECT_101)
    pos,_,_=lock.match_field(ref,view,6.66,np.zeros(2),[(ref[0],ref[2])],None)
    np.testing.assert_allclose(pos,matrix(ref[-1])@(delta*[6.66,-6.66]),atol=.6)


def test_half_sampling_must_keep_field_and_confirm_position(monkeypatch):
    ref,view=images()
    with pytest.raises(lock.TargetLost,match='field'):
        lock.match_field(ref,view,3.33,np.zeros(2),[],None)
    monkeypatch.setattr(lock,'locate',lambda *args,**kwargs:(np.array([4.,0.]),'local',.7))
    with pytest.raises(lock.TargetLost,match='Weak binned'):
        lock.match_field(ref,view,6.66,np.zeros(2),[],None)


def test_full_readback_on_failed_binned_match(tmp_path,monkeypatch):
    ref,half=images()
    probe=lock.ProbeLock(None,tmp_path,ref,0.,23.,{})
    probe.anchors=[(half.copy(),np.zeros(2)),(ref[0],np.zeros(2))]
    sizes=[]
    def capture(m,n,series):
        sizes.append(n)
        return (np.zeros_like(half),6.66,dict(size=n)) if n==512 else (*ref[:2],dict(size=n))
    monkeypatch.setattr(lock,'acquire',capture)
    register=lock.locate
    def checked(reference,image,ab,anchors,**kw):
        assert len(anchors)==(2 if len(image)==512 else 1)
        assert all(a.shape==image.shape for a,_ in anchors)
        return register(reference,image,ab,anchors,**kw)
    monkeypatch.setattr(lock,'locate',checked)
    notes={}
    probe._field('initial',None,np.zeros(2),notes)
    assert sizes==[1024]
    probe.follow=True
    a,_,info,match=probe._field('second',object(),np.zeros(2),notes)
    np.testing.assert_allclose(match[0],np.zeros(2),atol=.05)
    assert sizes==[1024,512,1024] and notes['size']==info['size']==len(a)==1024
    assert (probe.folder/'second-preview.npy').exists() and len(notes['previews'])==1


def test_stop_on_wrong_physical_scale(tmp_path,monkeypatch):
    ref,half=images()
    probe=lock.ProbeLock(None,tmp_path,ref,0.,23.,{})
    probe.follow=True
    monkeypatch.setattr(lock,'acquire',lambda *a,**k:(half,7.5,{}))
    with pytest.raises(lock.TargetLost,match='scale'):
        probe._field('wrong',object(),np.zeros(2),{})
