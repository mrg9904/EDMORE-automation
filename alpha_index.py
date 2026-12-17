"""Recover a provisional double-tilt target from single-axis rocking data."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from orientation import index, lattice, nearest, project, reflections, rot
from adaptive_zones import materials
from zones_refine import UnreliableZone


def _fit(phase, vectors, rows, ab, tau, start):
    _, chosen, _, orientation = index(vectors, phase)
    cell, reciprocal = lattice(phase)
    # Opposite spots count once. Nearly parallel vectors do not determine a pole.
    span = np.linalg.svd(chosen[:, :3], compute_uv=False)
    if len(chosen) < 3 or span[1] < .14*span[0]:
        raise UnreliableZone('Insufficient independent vectors')
    views = rows[:, 4].astype(int)
    stage = np.stack([rot(*p) for p in ab])[views]
    obs = rows[:, 5:7]
    g = reciprocal @ orientation.T
    pred = stage @ g.T
    delta = np.linalg.norm(pred[:, :2]-obs[:, :, None], axis=1)
    excitation = pred[:, 2]+.0005*np.sum(g*g, axis=1)+.001*(tau @ pred[:, :2])
    cost = np.hypot(delta, .065*excitation)
    match = cost.argmin(axis=1)
    good = cost.min(axis=1) < .105
    count = len(np.unique(views[good]))
    flux = float(rows[good, 3].sum()/rows[:, 3].sum())
    if count < 6 or good.sum() < 22 or np.ptp(ab[views[good], 0]) < np.deg2rad(7):
        raise UnreliableZone('Too few independent views')
    # A second phase can dominate total intensity. In that case require a
    # strongly overdetermined 3-D lattice and broad angular support instead.
    if not ((flux > .82 and good.mean() > .48) or
            (len(chosen) >= 6 and flux > .70 and good.mean() > .55) or
            (len(chosen) >= 7 and span[2] > .5 and good.mean() > .42 and flux > .18)):
        raise UnreliableZone('Insufficient lattice coverage')

    pts, T, observed = g[match[good]], stage[good], obs[good]
    weight = np.sqrt(np.clip(rows[good, 3]/30000., .01, 1.))
    groups = views[good]
    def refine(mask):
        def residual(x):
            p = pts[mask] @ Rotation.from_rotvec(x[:3]).as_matrix().T
            y = np.einsum('nij,nj->ni', T[mask], p)[:, :2]
            error = (y+x[3:]-observed[mask])*weight[mask, None]
            # Rocking maxima constrain the poorly observed dimension of a
            # single-axis scan. Bound corrections instead of inverting a
            # nearly singular projection Jacobian.
            return np.r_[error.ravel(), x[:3]*np.sqrt(len(chosen))*.55]
        fit = least_squares(residual, np.zeros(5), loss='soft_l1', f_scale=.003, max_nfev=30)
        if not fit.success or np.linalg.norm(fit.x[3:]) > .03:
            raise UnreliableZone('Unstable direct beam or fit')
        return fit.x[:3], float(np.sqrt(np.mean(fit.fun[:-3]**2)))

    change, rms = refine(np.ones(len(groups), bool))
    R = Rotation.from_rotvec(change).as_matrix() @ orientation
    pole, uvw = nearest(R, cell, start)
    if not np.isfinite(pole).all() or np.any(abs(pole) > np.deg2rad([69, 29])):
        raise UnreliableZone('No accessible pole')
    # Test the continuous adjustment on different sets of entire frames.
    # A later exposure at the predicted pole tests the discrete indexing.
    deviations = [1000*np.linalg.norm(refine(groups % 3 != k)[0]-change) for k in range(3)]
    metrics = dict(phase=phase, views=len(ab), matched_views=count, support=len(chosen),
                   fraction=float(good.mean()), flux=flux, span=span.tolist(),
                   rms_mrad=rms, correction_mrad=1000*float(np.linalg.norm(change)),
                   variation_mrad=float(max(deviations)), pole_deg=np.degrees(pole).tolist(),
                   uvw=uvw.tolist())
    if rms > .012 or max(deviations) > 2.5 or metrics['correction_mrad'] > 7:
        raise UnreliableZone('Unstable single-axis estimate')
    score = np.sqrt(len(chosen))*np.sqrt(good.mean())*flux/(1+50*rms)
    return score, (pole, reciprocal @ R.T, vectors, chosen, uvw, metrics)


def estimate(sample, ab, spots, tau, start):
    """Rank phase hypotheses using only readbacks, diffraction and lattice data."""
    ab = np.asarray(ab)
    rows = project(spots, ab, tau)
    vectors = reflections(rows)
    if len(vectors) < 3:
        raise UnreliableZone('Too few rocking maxima')
    candidates, reasons = [], []
    for phase in materials(sample):
        try:
            candidates.append(_fit(phase, vectors, rows, ab, tau, start))
        except (ValueError, np.linalg.LinAlgError) as exc:
            reasons.append(str(exc))
    if not candidates:
        raise UnreliableZone(', '.join(reasons))
    return max(candidates, key=lambda item: item[0])[1]
