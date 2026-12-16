"""Automatic MgO double-tilt alignment inspired by Zhang et al., Ultramicroscopy
211 (2020) 112941 and Raven-Yan/Zones (Zones_0819.py, MIT). Original implementation
for the Titan Digital Twin geometry. See ZONES.md for assumptions and differences.
"""
import json
from itertools import combinations

import numpy as np

from mgo_templates import R200, estimate, assign_spots, InsufficientSpots
from orientation import angles, follow_beam, peaks, rot, basis
from nanobeam import flu, length
from rocking import tilt
from microscope import observe


class UnreliableZone(ValueError):
    """A diffraction-based check failed. Keep the full series as a fallback."""


def identify(spots):
    """Test d spacings and interplanar angles of independent MgO spot pairs."""
    x,y,w,hk = assign_spots(spots)
    q = np.column_stack((x,y))
    hkl = np.column_stack((np.rint(2*hk.T/R200).astype(int),np.zeros(len(x),int)))
    r = np.linalg.norm(q,axis=1)
    ideal = np.linalg.norm(hk,axis=0)
    err_d = abs(ideal/r-1)
    normed = q/r[:,None]
    reference = hk.T/ideal[:,None]
    pairs = []
    for i,j in combinations(range(len(x)),2):
        cosine = reference[i]@reference[j]
        if abs(cosine)>.93 or max(err_d[i],err_d[j])>.038:
            continue
        measured = np.arccos(np.clip(normed[i]@normed[j],-1,1))
        if abs(measured-np.arccos(cosine))>np.deg2rad(2.5):
            continue
        uvw = np.cross(hkl[i],hkl[j])
        uvw //= np.gcd.reduce(abs(uvw))
        if abs(uvw[2]) != 1:
            continue
        pairs.append((w[i]*w[j]*(1-cosine*cosine),i,j))
    if not pairs:
        raise UnreliableZone('No consistent pair of MgO reflections')
    _,i,j = max(pairs)
    if np.cross(hkl[i],hkl[j])[2]<0:
        i,j = j,i
    return q,w,hkl,[i,j],len(pairs)


def laue_center(q, strength):
    """Fit a circle through the transmitted beam in calibrated scattering mrad.

    Minimize the weighted residual of 2 q.C = |q|^2. For sparse MgO patterns
    this is a local signed signal. Its sensitivity is measured by small tilts.
    """
    q = np.asarray(q,float)
    w = np.asarray(strength,float)
    if len(q)<3 or not np.all(np.isfinite(q)) or not np.all(np.isfinite(w) & (w>0)):
        raise UnreliableZone('Too few usable spots for a Laue circle')
    design = q*np.sqrt(w[:,None]/w.max())
    if np.linalg.cond(design)>12:
        raise UnreliableZone('Insufficient angular coverage')
    rhs = .5*np.sum(q*design,axis=1)
    return np.linalg.lstsq(design,rhs,rcond=None)[0]


def double_tilt(ab, tau, center, pair_q, pair_hkl, target):
    """Recover the rotation of a cubic lattice and solve a requested zone axis.

    ab are current stage angles in radians. tau and center are in mrad in the
    calibrated detector coordinate system. Output is the mechanical pole.
    """
    n = np.r_[.001*(np.asarray(tau)+center),1.]
    q = np.asarray(pair_q)
    g = np.column_stack((q,-q@n[:2]))
    if np.linalg.matrix_rank(g)<2 or np.linalg.matrix_rank(pair_hkl)<2:
        raise UnreliableZone('Collinear zone vectors')
    crystal = rot(*ab).T @ basis(*g) @ basis(*np.asarray(pair_hkl,float)).T
    axis = crystal @ target
    if abs(axis[2])<1e-8:
        raise UnreliableZone('Zone outside stage range')
    pole = angles(axis)
    if np.any(np.abs(pole)>np.deg2rad([69.,29.])):
        raise UnreliableZone('Zone outside stage range')
    return pole


def read_center(spots):
    q,w,hkl,pair,count = identify(spots)
    # Use just the first complete shell. Higher orders have different
    # excitation widths, and the Flucam disc can clip them asymmetrically.
    keep = (np.sum(hkl*hkl,axis=1)==4) & (abs(np.linalg.norm(q,axis=1)-R200)<.12)
    if len(np.unique(hkl[keep],axis=0))!=4 or keep.sum()!=4:
        raise UnreliableZone('Need two complete opposite 200 pairs')
    if np.linalg.norm(q[keep].sum(axis=0))>.17:
        raise UnreliableZone('Inconsistent diffraction center')
    center = laue_center(q[keep],w[keep])
    return center,q[pair],hkl[pair],count


def refinement_length(proj,tau,available):
    """Keep the 200 shell plus the spot integration aperture on the screen."""
    for cl in sorted((v for v in available if 0.1<=v<=.295001),reverse=True):
        # On this Twin the observed spot origin includes both the direct-beam
        # shift and the additional angular shift of the scattered pattern.
        edge = np.linalg.norm(proj+2*cl*tau) + cl*(R200+1.3)
        if edge < 9.9:
            return cl
    raise UnreliableZone('No camera length covers both 200 pairs')


def check_orders(spots):
    """Reject apparent 200 balance when other bright opposite pairs disagree."""
    q,w,hkl,_,_ = identify(spots)
    for i,j in combinations(range(len(w)),2):
        if np.sum(hkl[i]**2)<=4 or np.any(hkl[i]+hkl[j]):
            continue
        if np.linalg.norm(q[i]+q[j])>.1 or min(w[i],w[j])<.01*w.max():
            continue
        if abs(w[i]-w[j])>.18*(w[i]+w[j]):
            raise UnreliableZone('Higher-order Friedel pair still asymmetric')


def bracket_laue(acquire, pole, tau, spots, log):
    """Use the independent 220 shell if 200 intensities show multiple lobes.

    Probe the Bragg condition at q/2 and its opposite on each diagonal.
    The midpoint of conjugate maxima removes their common Bragg offset.
    """
    q,_,hkl,_,_ = identify(spots)
    first = q[np.sum(hkl**2,axis=1)==4]
    e = first[0]/np.linalg.norm(first[0])
    v = np.array([-e[1],e[0]])
    axes = np.array([e+v,e-v])/np.sqrt(2)
    radius = R200*np.sqrt(2)
    centers = []
    for direction in axes:
        peak = []
        for sign in (1,-1):
            readings = []
            for offset in np.linspace(-7.,7.,7):
                delta = (sign*radius/2+offset)*direction
                ab,p = acquire(follow_beam(pole,tau+delta),'bracket')
                n = rot(*ab)@rot(*pole)[2]
                actual = direction@(1000*n[:2]/n[2]-tau)
                match = np.linalg.norm(p[:,:2]-sign*radius*direction,axis=1)<.15
                readings.append([actual,float(p[match,2].max()) if match.any() else 0.])
            points = np.array(readings)
            k = np.argmax(points[:,1])
            if k==0 or k==len(points)-1:
                raise UnreliableZone('Rocking maximum outside local bracket')
            x,y = points[k-1:k+2].T
            a,b,_ = np.polyfit(x-x[1],y,2)
            if a>=0 or min(y)<=0 or abs(b/(2*a))>1.5:
                raise UnreliableZone('Unresolved rocking peak')
            peak.append(float(x[1]-b/(2*a)))
        centers.append(peak)
    log['bracket_220_peaks_mrad'] = centers
    if np.max(abs(np.diff(centers,axis=1)+radius))>1.5:
        raise UnreliableZone('Opposite rocking peaks disagree')
    return -np.mean(centers,axis=1)@axes


def local_response(measure,pole,radius):
    check = [measure(pole,v,'probe') for v in np.array([[1,0],[-1,0],[0,1],[0,-1]])*radius]
    def differences(k):
        return np.stack([check[i][k]-check[i+1][k] for i in (0,2)],axis=1)
    motion = differences(4)
    if np.linalg.cond(motion)>3:
        raise UnreliableZone('Stage did not follow calibration tilts')
    return differences(1) @ np.linalg.inv(motion)


def refine(acquire,tau,log,*,projection=None):
    """Closed loop using a readback-aware acquisition callback. No truth inputs."""
    views = []
    for pos in np.array([[1,0],[0,1],[-1,0],[0,-1]])*.106:
        ab,spots = acquire(pos,'survey')
        try:
            info = identify(spots)
        except (InsufficientSpots,UnreliableZone):
            continue
        views.append((ab,spots))
        log['pairs'].append(dict(frame=log['frames'],count=info[-1],
                                 hkl=info[2][info[3]].tolist()))
    if len(views)<3:
        raise UnreliableZone('Fewer than three indexed survey views')
    pole = estimate(views,tau)
    if pole is None or np.linalg.norm(pole)>.15:
        raise UnreliableZone('Unreliable initial pole')
    log['coarse_deg'] = np.degrees(pole).tolist()
    geometry=projection(pole) if projection is not None else None
    if geometry is not None:
        log['square_geometry']=geometry
        pole=np.asarray(geometry['pole_rad'])
    observe('zones_coarse',pole=pole)

    def measure(guess,delta,kind):
        requested = follow_beam(guess,tau+delta)
        ab,spots = acquire(requested,kind)
        center,q,hkl,n = read_center(spots)
        axis = rot(*ab)@rot(*guess)[2]
        offset = 1000*axis[:2]/axis[2]-tau
        log['centers'].append(dict(frame=log['frames'],kind=kind,offset_mrad=offset.tolist(),
                                   center_mrad=center.tolist(),hkl=hkl.tolist(),pairs=n))
        observe('zones_center',center=center,pairs=n)
        return ab,center,q,hkl,offset,spots,log['centers'][-1]

    current = measure(pole,np.zeros(2),'initial')
    # A large imbalance can extinguish the weaker member of a pair during
    # the response measurement. Move partway first, then remeasure.
    if np.linalg.norm(current[1])>2.:
        ab,c,q,hkl,_,_,_ = current
        step = c*min(.5,3/np.linalg.norm(c))
        pole = double_tilt(ab,tau,step,q,hkl,[0,0,1])
        log['centers'][-1]['correction_mrad'] = step.tolist()
        observe('zones_update',pole=pole,correction=step)
        current = measure(pole,np.zeros(2),'approach')
    jac = None
    bracket_step = None
    for iteration in range(9):
        ab,c,q,hkl,_,spots,record = current
        # The slope of the 200 signal may change sign and become very steep
        # near the central lobe. Bound both the signal and the inferred tilt.
        small_tilt = False
        if jac is not None:
            remaining = float(np.linalg.norm(np.linalg.solve(jac,c)))
            record['estimated_remaining_mrad'] = remaining
            small_tilt = remaining<.03 and np.linalg.norm(c)<.35
        independent=(geometry is not None and np.linalg.norm(c)<.08 and
                     max(geometry['view_checks_mrad'])<.6)
        if ((np.linalg.norm(c)<.12 or small_tilt) and iteration>0) or independent:
            check_orders(spots)
            log['last_signal_mrad'] = float(np.linalg.norm(c))
            final=double_tilt(ab,tau,np.zeros(2),q,hkl,[0,0,1])
            if geometry is not None:
                discrepancy=np.linalg.norm(final-geometry['pole_rad'])*1000.
                geometry['disagreement_mrad']=float(discrepancy)
                if discrepancy>max(1.5,2*max(geometry['view_checks_mrad'])):
                    raise UnreliableZone('Intensity balance outside geometric pole')
            return final
        if iteration==8:
            break
        if jac is None and np.linalg.norm(c)>.12:
            # Probe both sides along both detector axes. Use measured, not
            # commanded, offsets to account for backlash on direction reversal.
            jac = local_response(measure,pole,2.)
            log['response'] = jac.tolist()
            if (np.linalg.eigvalsh((jac+jac.T)/2).min()<.12 or np.linalg.norm(jac,2)>4.5
                    or np.linalg.norm(jac-jac.T)>.45*np.linalg.norm(jac)):
                step = bracket_laue(acquire,pole,tau,spots,log)
                pole = double_tilt(ab,tau,step,q,hkl,[0,0,1])
                record['correction_mrad'] = step.tolist()
                observe('zones_update',pole=pole,correction=step)
                current = measure(pole,np.zeros(2),'verify')
                jac = None
                if np.linalg.norm(current[1])>.12:
                    # The central lobe can be much narrower for thick cubes.
                    # Use a smaller cross for the last correction.
                    jac = local_response(measure,pole,.45)
                    log['fine_response'] = jac.tolist()
                    if np.linalg.cond(jac)>5 or np.linalg.svd(jac,compute_uv=False)[-1]<.12:
                        raise UnreliableZone('Weak response in narrow bracket')
                continue
        step = np.zeros(2) if jac is None else np.linalg.solve(jac,c)
        if np.linalg.norm(step)>6:
            raise UnreliableZone('Correction outside local range')
        if jac is not None and np.trace(jac)<0:
            # A finite-width cross underestimates the negative central slope.
            step *= .65
        if bracket_step is not None:
            # Two opposite signals bracket the root. Interpolate inside
            # the interval instead of crossing it again with a stale slope.
            step=bracket_step
            record['interpolated']=True
            bracket_step=None
        pole = double_tilt(ab,tau,step,q,hkl,[0,0,1])
        record['correction_mrad'] = step.tolist()
        observe('zones_update',pole=pole,correction=step)
        nxt = measure(pole,np.zeros(2),'verify')
        if jac is not None:
            # Secant update along the actual displacement.
            motion = rot(*nxt[0])@rot(*ab).T@np.r_[tau*.001,1.]
            dx = 1000*motion[:2]/motion[2]-tau
            old_norm,new_norm=np.linalg.norm(c),np.linalg.norm(nxt[1])
            if (old_norm>0 and new_norm>.5*old_norm and
                    c@nxt[1]<-.9*old_norm*new_norm and np.linalg.norm(dx)>.02):
                bracket_step=dx*new_norm/(old_norm+new_norm)
            if np.linalg.norm(dx)>.1:
                candidate = jac+np.outer(nxt[1]-c-jac@dx,dx)/(dx@dx)
                sign = np.sign(np.trace(jac))
                if np.linalg.eigvalsh(sign*(candidate+candidate.T)/2).min()>.12:
                    jac = candidate
        current = nxt
    raise UnreliableZone('Verification did not converge')


def acquire_zone(m,out,proj,tau):
    """Try the short sequence. Preserve all observations, including rejected ones."""
    directory = out/'zones_probe'
    directory.mkdir()
    cl = length(m,.295)
    if not np.isclose(cl,.295):
        raise ValueError('Unexpected calibrated camera length')
    angles_log = []
    log = dict(frames=0,pairs=[],centers=[],accepted=False,stages=[],lengths_m=[],exposure_s=[])
    previous = np.zeros(2)
    def acquire(target,kind):
        nonlocal previous,cl
        if kind=='initial':
            available = [v.nominal for v in m.optics.camera_length.available_values]
            cl = length(m,refinement_length(proj,tau,available))
        for mid in np.linspace(previous,target,int(np.linalg.norm(target-previous)/.03)+2)[1:-1]:
            tilt(m,mid)
        previous = tilt(m,target,True)
        if np.linalg.norm(previous-target)>.0002:
            raise UnreliableZone('Stage readback outside tolerance')
        exposure = .18 if kind=='bracket' else 2
        image,_ = flu(m,exposure,512)
        np.save(directory/f"{log['frames']}.npy",image.astype('uint16'))
        angles_log.append(previous.tolist())
        log['frames'] += 1
        log['stages'].append(kind)
        log['lengths_m'].append(cl)
        log['exposure_s'].append(exposure)
        spots = peaks(image,cl,proj,tau)
        observe('zones_frame',kind=kind,number=log['frames'],ab=previous,spots=len(spots),image=image)
        return previous,spots

    observe('zones_start')
    try:
        pole = refine(acquire,tau,log)
        log.update(accepted=True,pole_deg=np.degrees(pole).tolist())
    except (UnreliableZone,InsufficientSpots) as exc:
        log['reason'] = str(exc)
        observe('zones_fallback',reason=str(exc))
        for mid in np.linspace(previous,[0,0],int(np.linalg.norm(previous)/.03)+2)[1:]:
            tilt(m,mid,True)
    (directory/'ab.json').write_text(json.dumps(angles_log))
    (out/'zones.json').write_text(json.dumps(log,indent=2))
    print('Zones',log['accepted'],log['frames'],log.get('reason',log.get('pole_deg')),flush=True)
    if not log['accepted']:
        return None
    directory.rename(out/'series')
    return pole,previous

