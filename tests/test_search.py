import numpy as np
import pytest
from microscope import plan, LIMIT, WELL
from particle_search import choose, detect


@pytest.mark.parametrize("px", [2.52,1.24,0.62,0.29])
def test_particles_and_carbon(px):
    a = np.random.default_rng(2).normal(1000, 10, (512,512))
    a[:,40:60] -= 50
    r = round(7/px)
    a[120-r:121+r,200-r:201+r] -= 165
    particles = detect(a, px)
    assert len(particles) == 1
    p = choose(particles,len(a),px)
    np.testing.assert_allclose(p.xy,[200,120],atol=1)
    assert abs(p.diameter_nm - 14) < 8


def test_blank():
    assert not detect(np.ones((512,512)), 2.5)
    assert choose([],512,2.5) is None


def test_screen():
    screen = np.full((256,256),100)
    good = plan(screen, 1e-9)
    assert good["upper_rate"] < LIMIT
    assert good["upper_rate"]*good["exposure_s"]/good["frames"] < WELL
    for bad in (0, float("nan"), 1e-6):
        with pytest.raises(ValueError):
            plan(screen,bad)
    for bad in (np.zeros_like(screen), np.full_like(screen,65535),np.eye(256)*1000):
        with pytest.raises(ValueError):
            plan(bad,1e-10)


def test_bright_fresnel_peak_has_extra_headroom():
    a = np.full((256,256), 100.0)
    a[128,128] = 2000
    result = plan(a, 1e-10, 0.5)
    assert result["upper_rate"] >= 12 * 2000 * 20 / 0.5 * (256/4096)**2
    with pytest.raises(ValueError):
        plan(a,1e-10,0.01)


def test_rejected_screen_prevents_camera_use():
    from types import SimpleNamespace
    from microscope import acquire, CameraType, ProjectorMode
    calls = []
    def take(detector, n, seconds):
        calls.append(detector)
        return SimpleNamespace(data=np.zeros((n,n)))
    screen = SimpleNamespace(insert=lambda: None,measure_current=lambda:1e-11)
    m = SimpleNamespace(optics=SimpleNamespace(projector_mode=ProjectorMode.IMAGING),
                        detectors=SimpleNamespace(screen=screen),
                        acquisition=SimpleNamespace(acquire_camera_image=take))
    with pytest.raises(ValueError):
        acquire(m)
    assert calls == [CameraType.FLUCAM]
