"""Fit sparse measured diffraction to candidate lattices, then verify on the stage."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

from orientation import (lattice, rot, nearest, follow_beam, reflections,
                         index_mixture, intersections)
from zones_refine import UnreliableZone


def fit_projections(material, R, rows, ab, tau, *, evidence=None):
    """Refine SO(3) from the measured xy spot positions over actual stage angles.

    A spot can persist away from the Bragg condition. Use excitation error
    for assignment, not as an exact third coordinate in least squares.
    """
    A, G = lattice(material)
    stage = np.stack([rot(*a) for a in ab])[rows[:, 4].astype(int)]
    obs = rows[:, 5:7]
    for cutoff in (.19, .13, .09):
        pred = np.einsum('nij,lj->nli', stage, G @ R.T)
        delta = pred[:, :, :2] - obs[:, None, :]
        z = pred[:, :, 2] + .0005*(G*G).sum(1) + .001*(pred[:, :, :2] @ tau)
        cost = (delta**2).sum(2) + (.045*z)**2
        ids = cost.argmin(1)
        ok = cost[np.arange(len(ids)), ids] < cutoff**2
        if ok.sum() < 12 or len(np.unique(rows[ok, 4])) < 4:
            raise UnreliableZone('Insufficient projected lattice support')
        pts = G[ids[ok]] @ R.T
        T, y = stage[ok], obs[ok]

        def residual(r):
            g = np.einsum('nij,nj->ni', T, pts @ Rotation.from_rotvec(r).as_matrix().T)
            return (g[:, :2] - y).ravel()

        fit = least_squares(residual, np.zeros(3), loss='soft_l1', f_scale=.007, max_nfev=25)
        R = Rotation.from_rotvec(fit.x).as_matrix() @ R
    if np.linalg.matrix_rank(fit.jac) < 3 or np.linalg.cond(fit.jac) > 35:
        raise UnreliableZone('Ill-conditioned projection fit')
    if evidence is not None:
        # A plane alone can be indexed as an apparently good but
        # incompatible 3-D lattice. Count Friedel mates together and
        # test if the observed planes actually span three dimensions.
        mask=ok & (rows[:,3]>.25*np.median(rows[:,3]))
        strong=G[ids[mask]]@R.T
        strong[strong[:,0]<0]*=-1
        unique=np.unique(strong.round(2),axis=0)
        spread=np.linalg.svd(unique,compute_uv=False)[-1] if len(unique)>=3 else 0.
        evidence.update(distinct=len(unique),span_mrad=float(spread),
                        fraction=float(ok.mean()),flux_fraction=float(rows[ok,3].sum()/rows[:,3].sum()))
    goal, uvw = nearest(R, A, (0, 0))
    return goal, uvw, G @ R.T, int(ok.sum()), float(np.median(abs(fit.fun)))


def sparse(rows, ab, phases, tau, record, *, check_coverage=False):
    vec = reflections(rows)
    record['vectors'] = len(vec)
    try:
        material, base, chosen, uvw, R = index_mixture(vec, phases)
    except ValueError:
        # A tube or a very weak specimen may only support the zone-plane
        # intersection. Require three vectors and verify the pairs locally.
        base, chosen = intersections(vec)
        if len(chosen) < 3 or len(ab) < 20:
            raise UnreliableZone('Too few coplanar vectors')
        record.update(phase=None, support=len(chosen), fit='intersection')
        return base, vec, chosen, None, None, chosen[:, :3]
    evidence={} if check_coverage else None
    goal, uvw, g, n, err = fit_projections(material, R, rows, ab, tau, evidence=evidence)
    shift = float(np.linalg.norm(base-goal)*1000)
    record.update(phase=material, support=len(chosen), fit='lattice',
                  observations=n, residual_mrad=err, shift_mrad=shift)
    supported=False
    if check_coverage:
        record['coverage']=evidence
        flat=evidence['span_mrad']<.5
        complete=evidence['fraction']>.90 and evidence['flux_fraction']>.95
        if flat and not complete:
            raise UnreliableZone('Ambiguous coplanar lattice')
        # Two full rocking peaks can seed a lattice when many more
        # single reflections agree with it at several other angles.
        supported=(evidence['distinct']>=6 and evidence['fraction']>.65 and
                   evidence['flux_fraction']>.90 and n>=24 and err<.008)
        record['verified_support']=bool(supported)
    wide_tilt=check_coverage and (supported or len(chosen)>=6)
    if (len(chosen)<(2 if supported else 3) or n<2*len(ab) or err>.024 or
            shift>(24 if supported else 8) or np.linalg.norm(goal)>(.50 if wide_tilt else .34)
            or not np.isfinite(goal).all()):
        raise UnreliableZone('Uncertain lattice or tilt')
    return goal, vec, chosen, material, uvw, g


def geometric_refine(rows, ab, g, pole, tau, record):
    """Refine lattice orientation and a shared detector offset from spot positions.

    Nearby opposite peaks have nearly the same projected coordinates in
    every repeat of an exposure, so validation leaves whole views out.
    """
    stage = np.stack([rot(*a) for a in ab])[rows[:, 4].astype(int)]
    obs = rows[:, 5:7]
    pred = np.einsum('nij,lj->nli', stage, g)
    z = pred[:, :, 2] + .0005*np.sum(g*g, axis=1) + .001*(pred[:, :, :2]@tau)
    d2 = np.sum((pred[:, :, :2]-obs[:, None, :])**2, axis=2) + (.025*z)**2
    ids = d2.argmin(1)
    sel = np.flatnonzero(d2.min(1)<.05**2)
    if len(sel)<16 or len(np.unique(rows[sel,4]))<6:
        raise UnreliableZone('Not enough projections for verification')
    pts = g[ids[sel]]
    weights = np.clip(rows[sel,3]/30000.,.005,1)
    view = rows[sel,4].astype(int)
    axis = rot(*pole)[2]

    def solve(mask):
        def residual(x):
            cur = pts[mask]@Rotation.from_rotvec(x[:3]).as_matrix().T
            q = np.einsum('nij,nj->ni', stage[sel[mask]], cur)[:, :2]
            return ((q+x[3:5]-obs[sel[mask]])*weights[mask,None]).ravel()
        fit = least_squares(residual, np.zeros(5), loss='soft_l1', f_scale=.003, max_nfev=30)
        if not fit.success or np.linalg.cond(fit.jac)>120:
            raise UnreliableZone('Unstable projected spot geometry')
        return fit, Rotation.from_rotvec(fit.x[:3]).as_matrix()

    fit, R = solve(np.ones(len(sel),bool))
    shift = float(np.linalg.norm(fit.x[:3])*1000)
    rms = float(np.sqrt(np.mean(fit.fun**2)))
    if shift>3 or np.linalg.norm(fit.x[3:])>.025 or rms>.014:
        raise UnreliableZone('Large change in geometric refinement')
    direction = R@axis
    subsets = []
    for k in range(3):
        _, test = solve(view%3!=k)
        subsets.append(float(np.linalg.norm(test@axis-direction)*1000))
    record.update(origin_mrad=fit.x[3:].tolist(), change_mrad=shift,
                  weighted_rms_mrad=rms, view_checks_mrad=subsets)
    if max(subsets)>.85:
        raise UnreliableZone('Projected pole depends on particular views')
    from orientation import angles
    return angles(direction), g@R.T


def projection_verified(record):
    return ((record.get('support',0)>=3 or record.get('verified_support',False))
            and record.get('observations',0)>=22
            and record.get('weighted_rms_mrad',1)<.005
            and max(record.get('view_checks_mrad',[1]))<.32)


def redundant_probe_allowed(record):
    """Is the indexed lattice good enough to test a redundant local fit?

    A view-dependent *pole* does not rule out the lattice. An independent
    confirmation from at least three Friedel pairs is then required.
    This criterion never authorizes a geometric solution by itself.
    """
    evidence=record.get('coverage',{})
    checks=record.get('view_checks_mrad') or []
    return bool(record.get('verified_support') and record.get('support',0)>=3 and
                evidence.get('span_mrad',0.)>=.5 and evidence.get('fraction',0.)>.8 and
                record.get('weighted_rms_mrad',1.)<.005 and
                len(checks)==3 and max(checks)<2.)


def opposite_spots(spots, reference):
    """Find independent Friedel pairs belonging to the predicted zone."""
    pairs = []
    for v in reference:
        if not 4.1 < np.linalg.norm(v) < 23.6:
            continue
        if any(min(np.linalg.norm(v-p), np.linalg.norm(v+p)) < .35 for p in pairs):
            continue
        pos, neg = [np.linalg.norm(spots[:, :2]-s*v, axis=1) for s in (1,-1)]
        if len(pos) and max(pos.min(), neg.min()) < .23:
            a, b = spots[pos.argmin()], spots[neg.argmin()]
            if np.linalg.norm(a[:2]+b[:2]) < .22 and min(a[2],b[2]) > 250:
                pairs.append((a[:2]-b[:2])/2)
    if len(pairs) < 2 or np.linalg.cond(np.array(pairs)) > 6:
        raise UnreliableZone('No two independent opposite pairs')
    return np.array(pairs)


def pair_signal(spots, q):
    values = np.full(len(q), np.nan)
    totals = np.zeros(len(q))
    if not len(spots):
        return values,totals
    dist, ids = cKDTree(spots[:, :2]).query(np.stack([q, -q]))
    good = np.max(dist, axis=0)<.19
    a, b = spots[ids[:,good],2]
    values[good] = (a-b)/(a+b)
    totals[good] = a+b
    return values,totals


def imbalance(spots, q):
    return pair_signal(spots,q)[0]


def log_imbalance(values):
    """Half the log Friedel intensity ratio, omitting near-extinguished signs."""
    ratios=np.asarray(values,dtype=float)
    good=np.isfinite(ratios)&(abs(ratios)<=.98)
    return np.arctanh(ratios,out=np.full_like(ratios,np.nan),where=good)


def pooled_response(q, motion, values, totals):
    """Pool weak pairs only when the measured rocking slopes share a scale.

    Near a broad, symmetric excitation maximum, the lowest-order odd term
    of the log ratio is proportional to |g|² (g · displacement). The two
    alpha probes test that relation and measure its coefficient. Three
    distinct pairs and full-rank geometry are required, even in a weak field.
    """
    if (len(q)<3 or len(motion)!=3 or not np.isfinite(values).all()
            or np.max(abs(values))>.16 or not np.isfinite(totals).all()
            or np.min(totals)<1000.):
        return None
    # Scaling q by 12 mrad only changes the fitted coefficient.
    reduced=q/12.
    g=reduced*np.sum(reduced**2,axis=1)[:,None]
    weight=np.sqrt(np.clip(totals/30000.,.06,6.))
    x=motion@g.T
    y=log_imbalance(values)
    lever=(x[1]-x[2])*weight
    observed=(y[1]-y[2])*weight
    if not np.isfinite(lever).all() or np.linalg.norm(lever)<.25:
        return None
    scale=lever@observed/(lever@lever)
    if scale<=0 or np.linalg.norm(observed-scale*lever)>.32*np.linalg.norm(observed):
        return None
    jac=g*scale
    design=jac*weight[:,None]
    if np.linalg.cond(design)>6:
        return None
    intercept=(y-motion@jac.T).mean(axis=0)
    delta=np.linalg.lstsq(design,intercept*weight,rcond=None)[0]
    residual=(y-(motion+delta)@jac.T)*weight
    noise=max(.002,np.linalg.norm(residual)/np.sqrt(y.size-3))
    uncertainty=noise*np.sqrt(np.trace(np.linalg.inv(design.T@design))/len(y))
    if (noise>.006 or uncertainty>.38 or not np.isfinite(delta).all()
            or np.linalg.norm(delta)>1.5):
        return None
    return delta,np.arange(len(q)),jac,noise/weight,float(uncertainty)


def weak_response(q, motion, values, *, bounded=False, log_ratio=False):
    """Estimate a two-axis response from measured probe offsets.

    In local two-beam geometry the imbalance derivative of each reflection
    is parallel to its projected scattering vector. Fit its own signed slope,
    reject transverse/nonlinear responses, then combine the usable rows.
    """
    if log_ratio:
        # A steep response can saturate the normalised difference well
        # before the log ratio stops following the excitation error.
        values=log_imbalance(values)
    # A third measured pair allows a shallower direction to contribute.
    # Keep the usual angular and slope-to-noise tests on all three rows.
    redundant=log_ratio and bounded
    lever=.20 if redundant else .25
    unit = q/np.linalg.norm(q,axis=1)[:,None]
    rows, intercepts, noise, selected = [],[],[],[]
    for i,u in enumerate(unit):
        y = values[:,i]
        if not np.isfinite(y).all() or (not log_ratio and np.max(abs(y))>.35):
            continue
        x = motion@u
        design = np.column_stack([x,np.ones(len(x))])
        slope,centre = np.linalg.lstsq(design,y,rcond=None)[0]
        residual = y-(slope*x+centre)
        sigma = max(.001, float(np.sqrt(np.sum(residual**2)/(len(y)-2))))
        if log_ratio:
            sigma=max(sigma,.003,.015*abs(slope))
            if (len(y)!=3 or abs(u[1])<lever or abs(slope)<.01 or abs(slope)*np.ptp(x)<6*sigma
                    or abs(y[0]-.5*(y[1]+y[2]))>.26*abs(slope*u[1])):
                continue
        elif abs(slope)<.0035 or abs(slope)*np.ptp(x)<4*sigma:
            continue
        rows.append(slope*u)
        intercepts.append(centre)
        noise.append(sigma)
        selected.append(i)
    if len(rows)<(3 if redundant else 2):
        raise UnreliableZone('Not enough resolved angular gradients')
    j = np.array(rows)
    s = np.array(noise)
    a = j/s[:,None]
    condition = np.linalg.cond(a)
    geometry = np.linalg.cond(unit[selected])
    if condition>25 or geometry>6:
        raise UnreliableZone('Angular gradients do not span both axes')
    sigma_angle = float(np.sqrt(np.trace(np.linalg.inv(a.T@a))/len(values)))
    delta = np.linalg.lstsq(a,intercepts/s,rcond=None)[0]
    if not np.isfinite(delta).all() or not np.isfinite(sigma_angle) or sigma_angle>.32:
        raise UnreliableZone('Uncertain weak-signal correction')
    if log_ratio and (condition>20. or sigma_angle>.24
                      or np.max(abs(a@delta-intercepts/s))>4.):
        raise UnreliableZone('Inconsistent log intensity gradients')
    if np.linalg.norm(delta)>1.5:
        # A larger estimate may justify a bounded experiment. It can never
        # authorize moving straight to the extrapolated zero of the fit.
        scatter = np.max(abs(a@delta-intercepts/s))
        if (not bounded or np.linalg.norm(delta)>3. or sigma_angle>.16 or
                geometry>4 or condition>12 or scatter>2.5):
            raise UnreliableZone('Uncertain weak-signal correction')
    return delta, np.array(selected), j, s, sigma_angle


def refine_pairs(acquire, pole, tau, reference, log, *, conditional=False, redundant=False):
    """Fit the measured Jacobian of conjugate-spot imbalance at a near pole."""
    def measure(centre, delta, kind):
        ab, spots = acquire(follow_beam(centre, tau+delta), kind)
        axis = rot(*ab) @ rot(*centre)[2]
        return 1000*axis[:2]/axis[2]-tau, spots

    start, initial = measure(pole, np.zeros(2), 'initial')
    q = opposite_spots(initial, reference)
    log['pairs_mrad'] = q.tolist()
    y = imbalance(initial, q)
    # A response matrix is measured separately for every particle, since
    # thickness and excitation width change the slope and even its sign.
    probes = [measure(pole, d, 'probe') for d in np.array([[1,0],[-1,0],[0,1],[0,-1]])*1.3]
    x = np.array([p[0] for p in probes])
    samples = np.array([imbalance(p[1],q) for p in probes])
    motion = x[::2]-x[1::2]
    if np.linalg.cond(motion)>3:
        raise UnreliableZone('Invalid calibration motion')
    jac = np.linalg.solve(motion, samples[::2]-samples[1::2]).T
    good = np.isfinite(jac).all(1) & np.isfinite(y)
    good &= np.linalg.norm(jac,axis=1)>.014
    origin,all_q,first=pole,q,y
    def directional(*,require_three,optional=False):
        # Fit at the original probe cross, even if a later, unconstrained
        # two-dimensional refinement diverged. Never reuse its last angle.
        design=np.vstack([start,x])
        values=np.vstack([first,samples])
        try:
            delta,idx,j,s,uncertainty=weak_response(all_q,design,values)
        except UnreliableZone as exc:
            if not optional:
                raise
            log['directional_rejection']=str(exc)
            return None
        if require_three:
            intercept=np.mean(values[:,idx]-design@j.T,axis=0)
            if (len(idx)<3 or uncertainty>.18 or
                    np.max(abs(intercept-j@delta)/s)>2.):
                if optional:
                    log['directional_rejection']='No redundant confirmation of the pole'
                    return None
                raise UnreliableZone('No redundant confirmation of the pole')
        check=follow_beam(origin,-delta)
        _,spots=measure(check,np.zeros(2),'verify')
        residual=imbalance(spots,all_q[idx])
        log['weak_fit']=dict(rows=idx.tolist(), noise=s.tolist(), slopes=j.tolist(),
                             delta_mrad=delta.tolist(), sigma_mrad=uncertainty,
                             redundant=bool(require_three))
        good_signal=np.isfinite(residual).all() and np.all(abs(residual)<=4*s+.002)
        if good_signal and optional:
            # Check the angular residual in addition to each individual
            # spot. A nearly flat gradient is a poor angular witness.
            err=np.linalg.lstsq(j/s[:,None],residual/s,rcond=None)[0]
            log['weak_fit']['residual_mrad']=err.tolist()
            good_signal=np.linalg.norm(err)<=np.clip(3.*uncertainty,.05,.28)
        if not good_signal:
            if optional:
                log['directional_rejection']='Independent check failed'
                return None
            raise UnreliableZone('Weak-signal correction failed verification')
        log['weak_fit']['verified']=True
        return check
    if good.sum()<2 or np.linalg.cond(jac[good])>8:
        if conditional or redundant:
            return directional(require_three=not conditional)
        raise UnreliableZone('Weak or rank deficient Friedel response')
    if redundant and log.get('prefer_directional'):
        # Multiple small, independently calibrated gradients can constrain
        # a pole better than the few strongest pairs alone. All five frames
        # remain available for the unconstrained fit if this check fails.
        candidate=directional(require_three=True,optional=True)
        if candidate is not None:
            return candidate
        redundant=False
    jac, q, y = jac[good], q[good], y[good]
    for step in range(5):
        delta = np.linalg.lstsq(jac, y, rcond=None)[0]
        log.setdefault('corrections',[]).append(dict(delta_mrad=delta.tolist(),signal=y.tolist()))
        if np.linalg.norm(delta)>3.5:
            raise UnreliableZone('Large local correction')
        if step and np.linalg.norm(delta)<.075 and np.max(abs(y))<.055:
            return pole
        if step==4:
            break
        pole = follow_beam(pole, -delta)
        _, spots = measure(pole, np.zeros(2), 'verify')
        new = imbalance(spots,q)
        if not np.isfinite(new).all():
            raise UnreliableZone('Lost an opposite spot')
        if delta@delta>.02:
            jac += np.outer(y-new-jac@delta,delta)/(delta@delta)
            if np.linalg.cond(jac)>9:
                if redundant:
                    return directional(require_three=True)
                raise UnreliableZone('Unstable local refinement')
        y = new
    if redundant:
        return directional(require_three=True)
    raise UnreliableZone('Friedel symmetry did not converge')

