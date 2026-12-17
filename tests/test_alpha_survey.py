import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import alpha_survey as experiment
from experiments.verify_alpha_survey import evaluate_predictions


def test_empty_fixed_beta_scan_is_rejected():
    ab = np.column_stack([np.linspace(-.2, .2, 13), np.full(13, .035)])
    rec = experiment.fit('Au_on_holey_carbon', ab, [np.empty((0, 3))]*13, np.zeros(2))
    assert not rec['accepted'] and rec['spots'] == 0 and 'pole_deg' not in rec


def test_changed_beta_is_detected_before_analysis(tmp_path):
    ab = np.column_stack([np.linspace(-.2, .2, 25), np.full(25, -.04)])
    ab[7, 1] += .001
    (tmp_path/'survey.json').write_text(json.dumps(dict(ab_rad=ab.tolist(), beta_rad=-.04, tau=[0., 0.])))
    with pytest.raises(ValueError, match='fixed-beta'):
        experiment.analyze(tmp_path)


@pytest.mark.parametrize('frames,span', [(13,12), (25,12), (25,24)])
def test_only_commands_alpha_during_survey(tmp_path, monkeypatch, frames, span):
    pos = SimpleNamespace(a=-np.deg2rad(5), b=.037)
    commands = []
    def move(p):
        assert p.b is None
        if p.a is not None:
            commands.append(p.a)
            pos.a = p.a
    m = SimpleNamespace(specimen=SimpleNamespace(stage=SimpleNamespace(position=pos, absolute_move=move)),
                        optics=SimpleNamespace(deflectors=SimpleNamespace(), blank=lambda: None))
    for name in ('reset','fresh_screen','survey','calibrate_hole','adjust'):
        monkeypatch.setattr(experiment, name, lambda *a, **kw: None)
    monkeypatch.setattr(experiment, 'prealign', lambda *a: dict(profiles={}, proj=np.zeros(2), tau=np.zeros(2)))
    monkeypatch.setattr(experiment, 'centre', lambda *a: (0, 18, None))
    monkeypatch.setattr(experiment, 'ProbeLock', lambda *a: SimpleNamespace(prepare=lambda: 17.))
    monkeypatch.setattr(experiment, 'length', lambda m, cl: cl)
    monkeypatch.setattr(experiment, 'flu', lambda *a: (np.zeros((4,4)), 1.))
    monkeypatch.setattr(experiment, 'measure_spots', lambda *a: np.empty((0,3)))
    folder = tmp_path/'scan'
    fits = experiment.acquire_series(m, 'Au_on_holey_carbon', folder, frames=frames, span=span)
    ab = np.array(json.loads((folder/'survey.json').read_text())['ab_rad'])
    np.testing.assert_allclose(np.degrees(ab[:,0]), np.linspace(-span, span, frames))
    np.testing.assert_allclose(ab[:,1], .037)
    assert max(abs(np.diff(np.degrees(commands)))) <= 1.000001
    assert fits[-1]['views'] == frames and not any(f['accepted'] for f in fits)


def test_audit_needs_diffraction_reference():
    assert 'reference_error' in evaluate_predictions(None, 'Au', {'kind':'image'}, [])
