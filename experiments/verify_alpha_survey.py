"""Run an alpha survey on a dedicated simulated microscope and audit it after return."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .alpha_survey import acquire_series
else:
    from alpha_survey import acquire_series


def evaluate_predictions(za, sample, last, fits):
    """Use the nearest crystal to the last diffraction footprint as an offline reference."""
    if last.get('kind') != 'diffraction':
        return dict(reference_error='Last frame was not diffraction')
    x, y = last['centre_nm']
    region = za.ms.build(sample).truth(x-100, y-100, x+100, y+100)
    def distance(p):
        return np.hypot(p['x_nm']-x, p['y_nm']-y)
    particles = sorted((p for p in region.get('particles') or []
                        if za.ms.material(p['material']).kind == 'crystal'), key=distance)
    if not particles:
        return dict(reference_error='No reference crystal near the last probe')
    p = particles[0]
    st = za.ms.material(p['material']).structure
    rows = []
    for result in fits:
        row = dict(views=result['views'], accepted=result['accepted'])
        if 'pole_deg' in result:
            error, uvw = za.zone_misorientation(p['orientation_matrix'], st, *result['pole_deg'])
            row.update(error_mrad=error, reference_uvw=uvw)
        rows.append(row)
    return dict(material=p['material'], probe_distances_nm=[distance(t) for t in particles[:3]],
                probe_radius_nm=last['radius_nm'], predictions=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--sample', default='Au_on_holey_carbon')
    ap.add_argument('--seed', type=int, default=17350)
    ap.add_argument('--beta-z', type=float, default=10.)
    ap.add_argument('--span', type=int, choices=[12, 24], default=12, help='Alpha half range in degrees')
    ap.add_argument('--frames', type=int, choices=[13, 25], default=25)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error('Use a new output directory for each run')
    from mlm3 import zone_axis as za
    if args.sample not in za.SAMPLES:
        ap.error('Choose a sample from mlm3.zone_axis.SAMPLES')
    m = za.connect(port=args.port)
    try:
        za.prepare(m, args.sample, args.seed, beta_z_um=args.beta_z)
        beta = m.specimen.stage.position.b
        try:
            fits = acquire_series(m, args.sample, args.out, frames=args.frames, span=args.span)
        finally:
            m.optics.blank()
        # Keep all simulator truth out of the controller and its acceptance checks.
        cfg = m.service.autoscript.server.configuration
        last = json.loads(cfg.get_value('twin.mtruth')).get('last') or {}
        metrics = json.loads(cfg.get_value('twin.metrics'))
        report = dict(sample=args.sample, seed=args.seed, beta_z_um=args.beta_z,
                      beta_deg=np.degrees(beta), beta_end_deg=np.degrees(m.specimen.stage.position.b),
                      camera=za.camera_safety(m), z_error_nm=1000*metrics['eucentricZ_um'], last=last)
        report.update(evaluate_predictions(za, args.sample, last, fits))
        text = json.dumps(report, indent=2, default=float)
        (args.out/'audit.json').write_text(text)
        print(text)
    finally:
        m.disconnect()


if __name__ == '__main__':
    main()
