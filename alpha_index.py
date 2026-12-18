"""Recover a provisional double-tilt target from single-axis rocking data."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from scipy.spatial import cKDTree
from orientation import basis, index, lattice, nearest, project, reflections, rot
from adaptive_zones import materials
from zones_refine import UnreliableZone


def distinct_pole(cell, reciprocal, rotation, chosen, start, pole):
    """Test whether the indexed vectors also fit a different accessible pole.

    Two non-parallel vectors fix a rotation for a given assignment. Generate
    the other assignments with the same Gram matrix, then require each to
    contain the entire assigned set. Exact crystal symmetries leave the
    physical destination unchanged and therefore need no extra exposures.
    """
    tree = cKDTree(reciprocal)
    _, ids = tree.query(chosen[:, :3] @ rotation)
    assigned = reciprocal[ids]
    unit = assigned / np.linalg.norm(assigned, axis=1)[:, None]
    cosine = abs(unit @ unit.T)
    i, j = np.unravel_index(np.argmin(cosine), cosine.shape)
    if cosine[i, j] > 1. - 1.e-8:
        raise ValueError('Collinear reciprocal assignments')
    a, b = assigned[[i, j]]
    # These are exact entries in the public cell, never noisy observations.
    length2 = np.sum(reciprocal**2, axis=1)
    left = reciprocal[abs(length2 - a @ a) < 1.e-7]
    right = reciprocal[abs(length2 - b @ b) < 1.e-7]
    u, v = np.where(abs(left @ right.T - a @ b) < 1.e-7)
    changes = basis(a, b) @ basis(left[u], right[v]).transpose(0, 2, 1)
    error, _ = tree.query(assigned @ changes)
    ray = rot(*pole)[2]
    for transform in changes[np.max(error, axis=1) < 1.e-6]:
        other, _ = nearest(rotation @ transform, cell, start)
        if np.linalg.norm(ray - rot(*other)[2]) > 1.e-6:
            return other
    return None


def _fit(phase, vectors, rows, ab, tau, start, *, allow_provisional=False):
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
    broad = len(chosen)>=7 and span[2]>.5 and good.mean()>.42
    provisional = broad and flux<=.18
    if not ((flux > .82 and good.mean() > .48) or
            (len(chosen) >= 6 and flux > .70 and good.mean() > .55) or
            (broad and (flux>.18 or (allow_provisional and flux>.05)))):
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
    alternate = distinct_pole(cell, reciprocal, R, chosen, start, pole)
    if alternate is not None:
        raise UnreliableZone('Measured reflections admit distinct zone axes')
    if provisional:
        metrics['requires_validation']=True
    score = np.sqrt(len(chosen))*np.sqrt(good.mean())*flux/(1+50*rms)
    return score, (pole, reciprocal @ R.T, vectors, chosen, uvw, metrics)


def verify_later_views(g,metrics,angles,patterns,tau):
    """Test a retained minority lattice on angles that were excluded from its fit."""
    k=metrics['views']
    if (metrics['support']<7 or metrics['span'][2]<.5 or metrics['flux']>=.75
            or metrics['variation_mrad']>1.5 or metrics['correction_mrad']>2.5
            or len(angles)-k<3 or len(angles)!=len(patterns)):
        return None
    ab=np.asarray(angles)
    if np.ptp(ab[:,1])>1.e-5:
        return None
    confirmed=[]
    seen=set()
    residuals=[]
    total=matched=0
    strongest=0.
    for j in range(k,len(ab)):
        spots=patterns[j]
        if not len(spots) or np.min(abs(ab[j,0]-ab[:j,0]))<.0001:
            continue
        pred=g@rot(*ab[j]).T
        excitation=pred[:,2]+.0005*np.sum(pred*pred,axis=1)+.001*(pred[:,:2]@tau)
        d=np.linalg.norm(spots[:,None,:2]-pred[None,:,:2],axis=2)
        cost=np.hypot(d,.04*excitation)
        best=cost.argmin(1)
        good=((cost.min(1)<.065)&(d[np.arange(len(best)),best]<.045)&(spots[:,2]>700.))
        ids=np.unique(best[good])
        total+=len(spots)
        matched+=len(ids)
        if len(ids)>=4:
            confirmed.append(ab[j,0])
            seen.update(ids)
            residuals.extend(cost.min(1)[good])
            strongest=max(strongest,float(spots[good,2].max()))
    if (len(confirmed)<3 or np.ptp(confirmed)<np.deg2rad(1.9)
            or len(seen)<7 or matched<.25*total or strongest<4000.
            or np.linalg.cond(g[list(seen),:2])>4.):
        return None
    # With very little integrated intensity, angular redundancy and
    # measured centroid precision must provide the missing evidence.
    residual=float(np.median(residuals))
    if metrics.get('requires_validation') and (len(confirmed)<4 or len(seen)<10
            or matched<.30*total or residual>.02):
        return None
    return dict(fit_views=k,new_views=len(confirmed),distinct=len(seen),
                new_fraction=matched/total,median_cost=residual)


def estimate(sample, ab, spots, tau, start, *, allow_provisional=False):
    """Rank phase hypotheses using only readbacks, diffraction and lattice data."""
    ab = np.asarray(ab)
    rows = project(spots, ab, tau)
    vectors = reflections(rows,recover_pairs=len(ab)>=13)
    if len(vectors) < 3:
        raise UnreliableZone('Too few rocking maxima')
    candidates, reasons = [], []
    for phase in materials(sample):
        try:
            candidates.append(_fit(phase, vectors, rows, ab, tau, start,
                                   allow_provisional=allow_provisional))
        except (ValueError, np.linalg.LinAlgError) as exc:
            reasons.append(str(exc))
    if not candidates:
        raise UnreliableZone(', '.join(reasons))
    return max(candidates, key=lambda item: (not item[1][-1].get('requires_validation'),item[0]))[1]
