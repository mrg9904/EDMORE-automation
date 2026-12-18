from types import SimpleNamespace as NS
import json
import math
from pathlib import Path

import pytest
import numpy as np
import solution as control

def test_entry_directory():
    import inspect
    assert Path(control.__file__).resolve().parent==Path(__file__).resolve().parents[1]
    assert str(inspect.signature(control.run))=="(microscope, sample, out_dir)"

def sample_attempt(out):
    (out/"frame.json").write_text("{}")
    f=out/"hrtem.npy"
    np.save(f,np.arange(4))
    return dict(images=[str(f)])

@pytest.mark.parametrize("err",[control.UnreliableZone("Weak independent reflection"),
            control.NoDiffraction("No peaks"),control.TargetLost("Weak single-scale field match"),
            ValueError("Lost particle"),control.ApiException(1,"MemoryError: crystal region too large: 43227603 cells")])
def test_one_independent_attempt(monkeypatch,tmp_path,err):
    events=[]
    def run(m,s,d,**opt):
        events.append(d.name)
        if d.name=="attempt-1":
            (d/"log").write_text("diagnosis")
            raise err
        return sample_attempt(d)
    monkeypatch.setattr(control,"run_once",run)
    monkeypatch.setattr(control,"_protect",lambda m:events.append("safe"))
    monkeypatch.setattr(control,"_leave_field",lambda m:events.append("new"))
    answer=control.run(None,"unspecified",str(tmp_path))
    assert events==["attempt-1","safe","new","attempt-2"]
    assert (tmp_path/"attempt-1/log").read_text()=="diagnosis"
    assert np.array_equal(np.load(tmp_path/"hrtem.npy",allow_pickle=False),np.arange(4))
    assert list(tmp_path.rglob("hrtem.npy"))==[tmp_path/"hrtem.npy"]
    assert answer["images"]==[str(tmp_path/"hrtem.npy")]
    assert (tmp_path/"frame.json").is_file()
    rec=json.loads((tmp_path/"attempts.json").read_bytes())
    assert [s["status"] for s in rec]==["stopped","saved"]
    saved=(tmp_path/"hrtem.npy").read_bytes()
    second=control.run(None,"unspecified",str(tmp_path))
    assert second["images"]==[str(tmp_path/"run-002/hrtem.npy")]
    assert (tmp_path/"hrtem.npy").read_bytes()==saved

@pytest.mark.parametrize("err",[MemoryError("allocator"),ValueError("Unsafe peak rate estimate"),
                    control.ApiException(1,"link down"),control.UnreliableZone("Stage readback outside tolerance"),
                    control.TargetLost("Invalid Flucam footprint"),KeyError("unknown"),
                    control.UnreliableZone("Stage did not follow calibration tilts"),
                    control.TargetLost("Unexpected shared condenser stigmation change"),
                    control.TargetLost("Cannot verify the illumination centre")])
def test_nonrecoverable(monkeypatch,tmp_path,err):
    seen=[]
    def fail(m,s,d,**opt):raise err
    monkeypatch.setattr(control,"run_once",fail)
    monkeypatch.setattr(control,"_protect",seen.append)
    with pytest.raises(type(err)):
        control.run(1,"any",tmp_path)
    assert seen==[1] and not (tmp_path/"hrtem.npy").exists()

def test_stop_on_two_failing_fields(monkeypatch,tmp_path):
    seen=[]
    def fail(*a,**kw):raise control.TargetLost("different positions")
    monkeypatch.setattr(control,"run_once",fail)
    monkeypatch.setattr(control,"_protect",lambda m:seen.append("blank"))
    monkeypatch.setattr(control,"_leave_field",lambda m:seen.append("move"))
    with pytest.raises(control.TargetLost):
        control.run(1,"any",tmp_path)
    assert seen==["blank","move","blank"]
    assert not (tmp_path/"hrtem.npy").exists()

def test_retry_alpha_and_beta(monkeypatch):
    stage=NS(position=NS(x=5.e-6,y=9.e-6,a=math.radians(-16.1),b=.3))
    model=NS(specimen=NS(stage=stage))
    path=[stage.position.a]
    def shift(m,x,y):
        old=stage.position
        stage.position=NS(a=old.a,b=old.b,x=old.x+x*1e-9,y=old.y+y*1e-9)
    def rotate(stage,a):
        path.append(a)
        stage.position.a=a
    monkeypatch.setattr(control,"_return_alpha",rotate)
    monkeypatch.setattr(control,"move_nm",shift)
    control._leave_field(model)
    assert np.max(abs(np.diff(np.degrees(path))))<=1.
    assert stage.position.b==.3 and stage.position.a==0.
    assert stage.position.y<7e-6

def test_repeated_directory_and_first_success(monkeypatch,tmp_path):
    stored=tmp_path/"hrtem.npy"
    np.save(stored,np.arange(8))
    (tmp_path/"run-002").mkdir()
    monkeypatch.setattr(control,"run_once",lambda m,s,d:sample_attempt(d))
    answer=control.run(None,"any",str(tmp_path))
    assert answer["images"]==[str(tmp_path/"run-003/hrtem.npy")]
    assert np.array_equal(np.load(stored,allow_pickle=False),np.arange(8))
    assert np.array_equal(np.load(answer["images"][0],allow_pickle=False),np.arange(4))
    assert len(answer["attempts"])==1


def test_rejects_stale_or_external_image(tmp_path):
    other=tmp_path/"other"
    other.mkdir()
    out=tmp_path/"new"
    attempt=out/"attempt-1"
    attempt.mkdir(parents=True)
    result=sample_attempt(other)
    with pytest.raises(ValueError):
        control._publish(out,attempt,result)
    assert not (out/"hrtem.npy").exists()
    assert (other/"hrtem.npy").exists()
    result=sample_attempt(attempt)
    (out/"hrtem.npy").write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        control._publish(out,attempt,result)
    assert (out/"hrtem.npy").read_bytes()==b"existing"
    assert (attempt/"frame.json").exists() and (attempt/"hrtem.npy").exists()


def test_unverified_image_does_not_trigger_field_repeat(monkeypatch,tmp_path):
    def run(m,s,d):
        sample_attempt(d)
        raise control.TargetLost("Original particle could not be registered")
    monkeypatch.setattr(control,"run_once",run)
    monkeypatch.setattr(control,"_protect",lambda m:None)
    with pytest.raises(control.TargetLost):
        control.run(None,"any",str(tmp_path))
    assert not (tmp_path/"attempt-2").exists()
    assert not (tmp_path/"hrtem.npy").exists()
