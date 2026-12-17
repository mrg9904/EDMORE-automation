"""Diagnostic only. Index a fixed-beta Flucam series without going to the pole."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptive_fit import sparse, geometric_refine, projection_verified
from adaptive_zones import materials
from diffraction_peaks import measure_spots
from eucentric import adjust, _return_alpha
from illumination import calibrate_hole, survey
from microscope import StagePosition
from nanobeam import flu, length, point
from orientation import project
from probe_lock import prealign, ProbeLock, fresh_screen
from targets import centre
from zone_solution import reset
from zones_refine import UnreliableZone


def fit(sample, ab, spots, tau):
    """Use the same lattice, geometric and withheld-view checks at every size."""
    rows = project(spots, ab, tau)
    rec = dict(views=len(ab), spots=len(rows), accepted=False)
    try:
        pole, _, _, phase, uvw, g = sparse(rows, ab, materials(sample), tau, rec, check_coverage=True)
        if phase is None:
            raise UnreliableZone('No indexed lattice')
        pole, _ = geometric_refine(rows, ab, g, pole, tau, rec)
        rec.update(pole_deg=np.degrees(pole).tolist(), uvw=uvw.tolist(),
                   accepted=bool(projection_verified(rec)))
        if not rec['accepted']:
            rec['reason'] = 'Weak projection evidence'
    except (UnreliableZone, ValueError, np.linalg.LinAlgError) as exc:
        rec['reason'] = str(exc)
    return rec


def analyze(out):
    data = json.loads((out/'survey.json').read_text())
    tau = np.array(data['tau'])
    ab = np.array(data['ab_rad'])
    if len(ab) not in (13, 25) or not np.isfinite(ab).all() or np.any(abs(ab[:, 1]-data['beta_rad']) > 1e-6):
        raise ValueError('Expected a complete fixed-beta survey')
    spots = [measure_spots(np.load(out/f'frame-{i:02d}.npy'), data['length_m'],
                           np.array(data['proj']), tau) for i in range(len(ab))]
    results = []
    counts = (13,) if len(ab) == 13 else (9, 13, 17, 25)
    for n in counts:
        ids = np.rint(np.linspace(0, len(ab)-1, n)).astype(int)
        results.append(fit(data['sample'], ab[ids], [spots[i] for i in ids], tau))
    (out/'fits.json').write_text(json.dumps(results, indent=2, default=float))
    return results


def acquire_series(m, sample, out, *, crossed_control=False, frames=25, span=12):
    """Only the baseline comparison uses beta, and it stops after measuring Z."""
    if frames not in (13, 25):
        raise ValueError('Choose 13 or 25 frames')
    if span not in (12, 24):
        raise ValueError('Choose a half range of 12 or 24 degrees')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    stage = m.specimen.stage
    beta = stage.position.b
    reset(m)
    m.optics.deflectors.beam_tilt = point([0, 0])
    stage.absolute_move(StagePosition(z=0.))
    optics = prealign(m, out)
    height = adjust(m, out, precise=True, joint=True, enter_search=True,
                    alpha_only=not crossed_control)
    if crossed_control:
        return []

    def move_alpha(degrees):
        _return_alpha(stage, np.deg2rad(degrees))
        p = stage.position
        if abs(p.b-beta) > 1e-6:
            raise RuntimeError('Unexpected beta motion')
        return [p.a, p.b]

    fresh_screen(m)
    broad = calibrate_hole(m, out, optics['profiles'], 150)
    survey(m, broad)
    for alpha in np.linspace(np.degrees(stage.position.a), 0, 6)[1:]:
        move_alpha(alpha)
    df, size, ref = centre(m, sample, out)
    fresh_screen(m)
    radius = 21 if sample.startswith('nanotubes') else 17 if size < 20 else 23
    lock = ProbeLock(m, out, ref, df, radius, optics)
    ab = []
    try:
        measured = lock.prepare()
        cl = length(m, .295)
        for alpha in range(-1, -span, -1):
            move_alpha(alpha)
        interval = 2*span//(frames-1)
        for alpha in range(-span, span+1):
            actual = move_alpha(alpha)
            if (alpha + span) % interval:
                continue
            i = len(ab)
            ab.append(actual)
            image, _ = flu(m, 6. if sample.startswith('nanotubes') else 2., 512)
            np.save(out/f'frame-{i:02d}.npy', image.astype(np.uint16))
        data = dict(sample=sample, beta_rad=beta, ab_rad=ab, length_m=cl,
                    tau=optics['tau'].tolist(), proj=optics['proj'].tolist(),
                    radius_nm=measured, size_nm=size, height=height)
        (out/'survey.json').write_text(json.dumps(data, indent=2, default=float))
    finally:
        m.optics.blank()
        survey(m, broad)
    return analyze(out)
