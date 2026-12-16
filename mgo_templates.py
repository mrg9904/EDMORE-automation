"""Sparse template fit for a single MgO cube near a <001> pole.

Inputs are individual calibrated Flucam peaks, stage readbacks and beam tilt.
No simulator API, previously indexed directions or diagnostic data are used.
"""
import numpy as np

from orientation import CELLS, rot


# MgO 200 reflection at 300 kV, in mrad.
R200 = 2 * 19.6875437 / CELLS['MgO'][0]


class InsufficientSpots(ValueError):
    """No independent low-order reflections can be assigned to this zone."""


def assign_spots(peaks):
    """Assign [2h,2k,0] in a square net, up to the fourfold symmetry."""
    x, y, counts = np.asarray(peaks, dtype=float).T
    q = x + 1j*y
    low = np.abs(np.abs(q)-R200) < .38
    if not np.any(low):
        raise InsufficientSpots("No first-order square-net spots")
    phi = np.angle(np.sum(np.exp(4j*np.angle(q[low]))))/4
    scaled = q*np.exp(-1j*phi)/R200
    h = np.rint(scaled.real)
    k = np.rint(scaled.imag)
    ring = h*h+k*k
    good = (np.abs(scaled-h-1j*k) < .06) & np.isin(ring, [1,2,4,5]) & (counts>0)
    hk = np.stack((h[good],k[good]))
    if not good.any() or np.linalg.matrix_rank(hk) < 2:
        raise InsufficientSpots("Need two independent reflections")
    return x[good], y[good], counts[good], hk*R200


def template_grid(limit_deg=10., step_deg=.25):
    """Candidate mechanical pole angles, with in-plane rotation fitted separately."""
    n = round(limit_deg/step_deg)
    axis = np.deg2rad(np.arange(-n,n+1)*step_deg)
    a,b = np.meshgrid(axis,axis,indexing='ij')
    return np.stack((a.ravel(), b.ravel()), axis=-1)


def score_templates(grid, ab, peaks, tau):
    """Return the geometry and approximate intensity costs of all candidates.

    Use a smooth excitation envelope in place of thickness-dependent fringes.
    A fitted log gain per frame removes the unknown illuminated fraction.
    """
    x,y,counts,(h,k) = assign_spots(peaks)
    # The first two columns of R_stage R_pole^T before in-plane rotation.
    a,b = grid.T
    ca,sa,cb,sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    stage = rot(*ab)
    p = stage @ np.stack((cb, sb*sa, sb*ca))
    q = stage @ np.stack((np.zeros_like(a), ca, -sa))
    # Invert the projected basis, then measure its common azimuth by circular mean.
    sig = .006 + .014 * np.sqrt(5000 / np.maximum(counts,1000))
    w = sig**-2
    hx,hy,kx,ky = (w*h)@x, (w*h)@y, (w*k)@x, (w*k)@y
    c = q[1]*hx-q[0]*hy-p[1]*kx+p[0]*ky
    s = -p[1]*hx+p[0]*hy-q[1]*kx+q[0]*ky
    norm = np.hypot(c,s)
    c,s = c[:,None]/norm[:,None], s[:,None]/norm[:,None]
    u,v = c*h-s*k, s*h+c*k
    gx,gy,gz = (pj[:,None]*u+qj[:,None]*v for pj,qj in zip(p,q))
    # Robust spot position loss, with detector errors in mrad.
    d2 = ((gx-x)**2+(gy-y)**2)*w
    geom = np.log1p(d2).sum(axis=1)
    length2 = h*h+k*k
    excitation = gz+.001*(tau[0]*gx+tau[1]*gy+.5*length2)
    log_ratio = np.log(counts)+np.log(excitation**2+.04**2)+1.5*np.log(length2)
    delta = log_ratio-log_ratio.mean(axis=1, keepdims=True)
    intensity = np.log1p(delta**2).sum(axis=1)
    return geom, intensity


def cost_map(grid, ab, peaks, tau):
    """Give each view its own azimuth and scale. An unusable frame casts no vote."""
    try:
        positions, intensities = score_templates(grid, ab, peaks, tau)
    except InsufficientSpots:
        return None
    return positions + intensities


def estimate(views, tau, grid=None, maps=None):
    """Return a mechanical target (radians), or None for insufficient observations.

    Each input view is (actual stage angles, calibrated Nx3 peak array).
    Pass precomputed per-view maps for replaying multiple subsets.
    """
    if grid is None:
        grid = template_grid()
    if maps is None:
        maps = [cost_map(grid, ab, peaks, tau) for ab,peaks in views]
    valid = [i for i,cost in enumerate(maps) if cost is not None]
    if not valid:
        return None
    coarse = grid[sum(maps[i] for i in valid).argmin()]
    local = coarse + template_grid(.3,.025)
    local = local[np.max(abs(local),axis=1) <= np.deg2rad(10.)+1e-10]
    costs = sum(cost_map(local, *views[i], tau) for i in valid)
    return local[costs.argmin()]


def square_projection(ab, spots, pole, tau):
    """Fit one square lattice to four tilted views using spot positions.

    The excitation envelope can put the intensity fit on a side lobe.
    Estimate the common azimuth in the untilted lattice plane, then fit
    its 3D rotation and a constant two-dimensional detector translation.
    """
    from scipy.spatial.transform import Rotation
    from scipy.optimize import least_squares
    from orientation import project, angles
    if len(ab)!=4 or len(spots)!=4:
        return None
    rows=project(spots,ab,tau)
    view=rows[:,4].astype(int)
    if len(rows)<16 or len(np.unique(view))!=4:
        return None
    obs=rows[:,5:7]
    stage=np.stack([rot(*a) for a in ab])[view]
    base=rot(*pole)
    projected=(stage@base.T)[:,:2,:2]
    if np.min(np.linalg.det(projected))<.8:
        return None
    x,y=np.linalg.solve(projected,obs[:,:,None])[:,:,0].T/R200
    t=x+1j*y
    low=abs(abs(t)-1)<.025
    if low.sum()<4:
        return None
    w=rows[:,3]
    az=np.angle(np.sum(np.clip(w[low],1,10000)*np.exp(4j*np.angle(t[low]))))/4
    g=t*np.exp(-1j*az)
    hk=np.rint(g.real)+1j*np.rint(g.imag)
    ok=(abs(g-hk)<.014)&(abs(hk)>.5)
    if (ok.sum()<16 or np.min(np.bincount(view[ok],minlength=4))<2 or
            np.linalg.matrix_rank(np.stack([hk[ok].real,hk[ok].imag]))<2):
        return None
    seed=hk*np.exp(1j*az)*R200
    points=np.column_stack((seed.real,seed.imag,np.zeros(len(seed))))@base
    weights=np.clip(w/1.e5,.01,1)

    def fit(keep):
        def residual(x):
            vectors=points[keep]@Rotation.from_rotvec(x[:3]).as_matrix().T
            pred=np.einsum('nij,nj->ni',stage[keep],vectors)[:,:2]
            return ((pred+x[3:]-obs[keep])*weights[keep,None]).ravel()
        result=least_squares(residual,np.zeros(5),loss='soft_l1',f_scale=.003,max_nfev=35)
        if not result.success or np.linalg.cond(result.jac)>150:
            raise InsufficientSpots('Unstable four-view square fit')
        R=Rotation.from_rotvec(result.x[:3]).as_matrix()
        return angles(R@base[2]),result
    try:
        new,fit_all=fit(ok)
        subset=np.stack([fit(ok&(view!=k))[0] for k in range(4)])
    except (InsufficientSpots,np.linalg.LinAlgError):
        return None
    changes=np.linalg.norm(subset-new,axis=1)*1000
    delta=np.linalg.norm(new-pole)*1000
    rms=float(np.sqrt(np.mean(fit_all.fun**2)))
    if (not np.isfinite(new).all() or delta>24. or np.linalg.norm(new)>.15 or
            rms>.002 or np.linalg.norm(fit_all.x[3:])>.012 or max(changes)>1.8):
        return None
    return dict(pole_rad=new.tolist(),observations=int(ok.sum()),change_mrad=float(delta),
                weighted_rms_mrad=rms,view_checks_mrad=changes.tolist(),
                origin_mrad=fit_all.x[3:].tolist())

