import json
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import eucentric as eu


def field():
    # Put all landmarks away from the centre, as on a holey support.
    a = np.full((512, 512), 1000, np.float32)
    cv2.line(a, (50, 144), (438, 93), 800, 5)
    for x, y in [(226, 122), (250, 117), (274, 404), (303, 426)]:
        cv2.rectangle(a, (x, y), (x+6, y+6), 200, -1)
    return a


def translate(a, dx, dy):
    return cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]),
                          a.shape, borderValue=1000)


@pytest.mark.parametrize("height, degrees", [(40000, 0.48), (-23000, 0.43), (110, -3), (-30, 3)])
def test_signed_walk(height, degrees):
    a = field()
    alpha = math.radians(-4)
    beta = alpha + math.radians(degrees)
    d = height * (math.sin(beta) - math.sin(alpha)) / 2.52
    b = translate(a, -0.994*d, 0.109*d)
    b += np.random.default_rng(3).normal(0, 4, b.shape)
    result = eu.measure(a, b, 2.52, alpha, beta)
    assert result["height_nm"] == pytest.approx(height, abs=55 if abs(height)>1000 else 6)


def test_bad_measurements():
    a = field()
    with pytest.raises(ValueError, match="motion"):
        eu.measure(a, a, 2.52, 0, 0)
    with pytest.raises(ValueError, match="registration"):
        eu.measure(a, np.zeros_like(a), 2.52, 0, 0.01)
    with pytest.raises(ValueError, match="Off-axis"):
        eu.measure(a, translate(a, 0, 13), 2.52, 0, 0.01)


class Stage:
    def __init__(self):
        self.position = SimpleNamespace(a=math.radians(-4), z=0., x=0., y=0.)
        self.last_direction = -1
        self.updates = []

    def absolute_move(self, p):
        a, z = self.position.a, self.position.z
        if p.a is not None:
            sign = math.copysign(1, p.a-a)
            a = p.a - sign*math.radians(0.07) if sign != self.last_direction else p.a
            self.last_direction = sign
        if p.z is not None:
            z = p.z
            self.updates.append(z)
        self.position = SimpleNamespace(a=a, z=z, x=p.x if p.x is not None else self.position.x, y=0.)


@pytest.mark.parametrize("blank", ["never", "always", "first"])
def test_z_loop_with_readback_and_cleanup(tmp_path, monkeypatch, blank):
    stage = Stage()
    focus = SimpleNamespace(defocus=5e-9)
    m = SimpleNamespace(specimen=SimpleNamespace(stage=stage),
                        optics=SimpleNamespace(focusing=SimpleNamespace(tem=focus)))
    start = stage.position.a
    target = 25e-6

    def frame(m,*,series):
        p = stage.position
        d = (p.z-target)*1e9*(math.sin(p.a)-math.sin(start))/2.52
        a = translate(field(), -0.994*d, 0.109*d)
        empty = blank == "always" or (blank == "first" and p.x == 0.)
        return (a*0 if empty else a), 2.52, {}

    monkeypatch.setattr(eu, "acquire", frame)
    monkeypatch.setattr(eu, "set_mag", lambda *args: None)
    if blank == "always":
        with pytest.raises(ValueError, match="registration"):
            eu.adjust(m, tmp_path)
        assert not stage.updates
        assert len(json.loads((tmp_path/"height.json").read_text())) == 2
    else:
        result = eu.adjust(m, tmp_path)
        assert len(stage.updates) == 2
        assert abs(stage.position.z - target) < 20e-9
        assert abs(result["residual_nm"]) < 20
        pairs = json.loads((tmp_path/"height.json").read_text())
        assert len(pairs) == (4 if blank == "first" else 3)
        if blank == "first":
            assert "error" in pairs[0]
            assert pairs[1]["before"]["xy_m"][0] != 0.
    assert stage.position.a == pytest.approx(start)
    assert focus.defocus == 5e-9


def test_disputed_verification_repeats_both_pairs_before_moving_z(tmp_path,monkeypatch):
    class Dual:
        def __init__(self):
            self.position=SimpleNamespace(a=0.,b=0.,x=0.,y=0.,z=0.)
            self.steps=[]
        def absolute_move(self,p):
            for k in vars(self.position):
                if getattr(p,k) is not None:
                    setattr(self.position,k,getattr(p,k))
            if p.z is not None:
                self.steps.append(p.z*1e9)
    stage=Dual()
    m=SimpleNamespace(specimen=SimpleNamespace(stage=stage),
        optics=SimpleNamespace(focusing=SimpleNamespace(tem=SimpleNamespace(defocus=0.))))
    monkeypatch.setattr(eu,'set_mag',lambda *args:None)
    monkeypatch.setattr(eu,'acquire',lambda *args,**kw:(field(),2.52,{}))
    shifts=iter([15000.,1.,82.,75.,.5])
    def measurement(*args,**kw):
        return dict(height_nm=next(shifts),correlation=.95,height_weight=1.)
    monkeypatch.setattr(eu,'measure',measurement)
    eu.adjust(m,tmp_path,joint=True,precise=True)
    trace=json.loads((tmp_path/'height.json').read_text())
    assert len(trace)==5 and trace[2]['discarded'] and 'correction_nm' not in trace[2]
    assert trace[3]['other_field'] and trace[3]['before']['xy_m']!=trace[2]['before']['xy_m']
    assert trace[3]['before']['xy_m']==trace[4]['after']['xy_m']
    assert stage.steps==pytest.approx([-15000.,-15001.,-15076.,-15076.25])
    assert (tmp_path/'verify_after.npy').exists() and (tmp_path/'verify_other_field_after.npy').exists()


@pytest.mark.parametrize('beta', [-.06, .035])
def test_precise_z_holds_nonzero_beta_and_uses_reverse_alpha_pair(tmp_path, monkeypatch, beta):
    class FixedBeta(Stage):
        def __init__(self):
            super().__init__()
            self.position.b = beta

        def absolute_move(self, p):
            assert p.b is None
            super().absolute_move(p)
            self.position.b = beta

    stage = FixedBeta()
    m = SimpleNamespace(specimen=SimpleNamespace(stage=stage),
                        optics=SimpleNamespace(focusing=SimpleNamespace(tem=SimpleNamespace(defocus=0.))))
    z0 = 18000.
    # A new reference is recorded at the current Z before each pair.
    shifts = {}
    def acquire(m, *, series):
        p = stage.position
        origin = shifts.setdefault(p.z, math.sin(p.a))
        displacement = ((p.z * 1.e9 - z0) * (math.sin(p.a) - origin) * eu.ALPHA_DIRECTION
                        + 10000 * (math.sin(p.b) - math.sin(beta)) * np.array([0., 1.]))
        return translate(field(), *(displacement/2.52)), 2.52, {}
    monkeypatch.setattr(eu, 'acquire', acquire)
    monkeypatch.setattr(eu, 'set_mag', lambda *a: None)
    eu.adjust(m, tmp_path, precise=True, joint=True, enter_search=True)
    pairs = json.loads((tmp_path/'height.json').read_text())
    assert all(p[k]['beta_rad'] == beta for p in pairs for k in ('before','after'))
    angles = [[math.degrees(p[k]['alpha_rad']) for k in ('before','after')] for p in pairs[-2:]]
    np.testing.assert_allclose(angles, [[-5.,5.],[5.,-5.]])
    assert abs(stage.position.z*1.e9 - z0) < 5.
