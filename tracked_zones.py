"""Alpha-first zone search and tracked arrival. No simulation state is queried."""
import json
import numpy as np

from adaptive_fit import imbalance, opposite_spots, weak_response
from adaptive_zones import SignalWatch, RestartSurvey, new_log
from alpha_index import estimate
from diffraction_peaks import measure_spots
from microscope import observe
from nanobeam import flu, length
from orientation import follow_beam, rot
from probe_lock import TargetLost
from tilt_tracking import TiltTracker
from zones_refine import UnreliableZone


def alpha_groups():
    # Reuse every measured view. Stop before the end of either sweep if
    # the independent angular constraints are already strong enough.
    first = range(-12,13,2)
    back = range(11,-12,-2)
    return [first[:9],first[9:12],first[12:],back[:4],back[4:8],back[8:],
            (-14,-16,-18,-20,14,16,18,20)]


def sufficient(metrics):
    """Stricter checks before completing the first angular sweep."""
    n = metrics['views']
    if n>=25:
        return True  # estimate() has already passed its full reliability checks
    if metrics['support']<4 or metrics['variation_mrad']>.85 or metrics['correction_mrad']>3.:
        return False
    return n>=13 or (metrics['flux']>.75 and metrics['variation_mrad']<.7
                     and metrics['correction_mrad']<1.8)


def survey_groups(start_beta):
    for group in alpha_groups():
        yield start_beta,group
    # Only an inconclusive first sweep justifies paying for a second azimuth.
    # Rotate under the same tracked policy as the eventual move to the pole.
    beta = start_beta-np.copysign(np.deg2rad(3.),start_beta)
    yield beta,range(12,-13,-3)


def lattice_support(g, angle, peaks):
    """Count distinct projected spots when a second phase dominates intensity."""
    q = g @ rot(*angle).T
    idx = np.flatnonzero(abs(q[:,2])<2.)
    if len(idx)<4 or len(peaks)<4:
        return set()
    distance = np.linalg.norm(peaks[:,None,:2]-q[None,idx,:2],axis=2)
    ids = np.unique(idx[distance.argmin(1)[distance.min(1)<.045]])
    if len(ids)<4 or np.linalg.cond(q[ids,:2])>6:
        return set()
    return set(ids)


def has_pair(spots, vector):
    """Require both measured signs close to a predicted reflection."""
    if len(spots)<2:
        return False
    for sign in (-1,1):
        distance=np.linalg.norm(spots[:,:2]-sign*vector,axis=1)
        nearest=distance.argmin()
        if not (distance[nearest]<.055 and spots[nearest,2]>250):
            return False
    return True


def verify_sparse_pole(initial,pole,g,chosen,acquire,log):
    """Confirm an isolated pair using an independent surveyed reflection at fixed beta."""
    if chosen is None or len(chosen)<4 or len(initial)!=2:
        return False
    at_pole=g@rot(*pole).T
    primary=next((p[:2] for p in at_pole if abs(p[2])<.035
                  and 4.1<np.linalg.norm(p[:2])<23.6 and has_pair(initial,p[:2])),None)
    if primary is None:
        return False
    # Probe a previously strong reflection at its predicted rocking maximum.
    # Only step alpha, and insist on readback and a second non-parallel pair.
    offsets=np.deg2rad(np.arange(-10.,10.01,.1))
    alphas=pole[0]+offsets[(abs(offsets)>np.deg2rad(.5)) &
                            (abs(pole[0]+offsets)<np.deg2rad(69.))]
    rotations=np.stack([rot(a,pole[1]) for a in alphas])
    for row in sorted(chosen,key=lambda x:-x[3]):
        distances=np.linalg.norm(g-row[:3],axis=1)
        i=distances.argmin()
        if distances[i]>.10 or abs(at_pole[i,2])<.12:
            continue
        sweep=rotations@g[i]
        j=abs(sweep[:,2]).argmin()
        v=sweep[j]
        if (abs(v[2])>.025 or not 4.1<np.linalg.norm(v[:2])<19.
                or np.linalg.cond([primary,v[:2]])>4):
            continue
        target=np.array([alphas[j],pole[1]])
        actual,spots=acquire(target,'independent_pair')
        expected=rot(*actual)@g[i]
        if (np.linalg.norm(actual-target)>1.e-5 or abs(expected[2])>.035
                or not has_pair(spots,expected[:2])):
            return False
        log['independent_pair']=dict(alpha_deg=float(np.degrees(actual[0])),
                                     primary=primary.tolist(),secondary=expected[:2].tolist())
        return True
    return False


def local_refine(tracker, pole, g, acquire, log, chosen=None):
    """Calibrate Friedel response along alpha, apply only supported corrections."""
    projected = g @ rot(*pole).T
    reference = projected[abs(projected[:,2]) < .035,:2]
    def measure(angle,kind):
        actual,spots = acquire(angle,kind)
        axis = rot(*actual) @ rot(*pole)[2]
        return 1000*axis[:2]/axis[2],spots

    start, initial = measure(pole,'arrival')
    if not len(initial):
        tracker.check('weak_arrival')
        start,initial = measure(pole,'arrival_retry')
    try:
        pairs = opposite_spots(initial,reference)
    except UnreliableZone:
        # Some low-index directions have a single visible in-zone pair in
        # the detector aperture. Check the remaining out-of-plane peaks
        # against the same lattice instead of inferring a 2-D correction.
        if not len(initial):
            raise
        near = projected[abs(projected[:,2])<2.0,:2]
        matches = np.linalg.norm(initial[:,None,:2]-near[None,:,:],axis=2).min(1)<.16
        q = initial[matches,:2]
        if len(q)<4 or np.linalg.cond(q)>8:
            if verify_sparse_pole(initial,pole,g,chosen,acquire,log):
                log['weak_response']='Independent reflection verified at a second alpha'
                return pole
            raise
        if initial[matches,2].sum()<.8*initial[:,2].sum():
            # A strong unrelated reflection can overwhelm a weaker phase.
            # Demand a unique geometric match at three distinct readbacks.
            ids = lattice_support(g,pole,initial)
            if len(ids)<max(6,.5*len(initial)) or abs(pole[0])>np.deg2rad(68.5):
                raise
            confirmations = []
            for sign in [-1,1]:
                target = pole+np.deg2rad([sign*.45,0.])
                actual,extra = acquire(target,'lattice_check')
                support = lattice_support(g,actual,extra)
                if len(ids & support)<4:
                    raise UnreliableZone('Independent lattice check failed')
                confirmations.append(len(ids & support))
            log['lattice_checks'] = confirmations
        log['arrival_matches'] = len(q)
        log['weak_response'] = 'Verified by lattice projections only'
        return pole
    values = [imbalance(initial,pairs)]
    motion = [start]
    log['pairs'] = pairs.tolist()
    for d in (-1.2,1.2):
        x,spots = measure(pole+np.array([d*.001,0.]),'alpha_probe')
        values.append(imbalance(spots,pairs))
        motion.append(x)
    try:
        delta,ids,jac,sigma,uncertainty = weak_response(pairs,np.array(motion),np.array(values))
    except UnreliableZone as exc:
        log['weak_response'] = str(exc)
        return pole
    log['local'] = dict(delta_mrad=delta.tolist(),pairs=len(ids),uncertainty=uncertainty)
    if np.linalg.norm(delta)<max(.045,uncertainty):
        return pole
    trial = follow_beam(pole,-delta)
    # Avoid an extra beta reversal for a component below the precision
    # budget. Still test the actual one-axis correction by diffraction.
    if abs(trial[1]-pole[1]) < 2.e-5:
        trial[1] = pole[1]
        log['local']['alpha_only'] = True
    _,check = measure(trial,'verify')
    new = imbalance(check,pairs)[ids]
    before = np.linalg.norm(values[0][ids]/sigma)
    after = np.linalg.norm(new/sigma)
    if not np.isfinite(after) or after > before:
        log['local']['rejected'] = True
        return pole
    log['local']['verified'] = True
    return trial


def acquire_tracked(m,out,proj,tau,*,sample,lock):
    directory = out/'series'
    directory.mkdir()
    tracker = TiltTracker(lock)
    start = tracker.last_checked.copy()
    log = new_log()
    cl = length(m,.295)
    if not np.isclose(cl,.295):
        raise ValueError('Unexpected camera length')
    times = 6. if sample.startswith('nanotubes') else 2.
    angles = []
    watch = SignalWatch(lock,log)
    def capture(target,kind):
        ab = tracker.travel(target)
        if np.linalg.norm(ab-target) > .00001:
            raise TargetLost('Diffraction angle mismatch')
        image,_ = flu(m,times,512)
        spots = measure_spots(image,cl,proj,tau)
        np.save(directory/f"{log['frames']}.npy",image.astype('uint16'))
        log['frames'] += 1
        log['stages'].append(kind)
        log['lengths_m'].append(cl)
        log['exposure_s'].append(times)
        angles.append(ab.tolist())
        observe('zones_frame',kind=kind,number=log['frames'],ab=ab,spots=len(spots),image=image)
        return ab,spots

    def sweep():
        poses,patterns = [],[]
        for beta,group in survey_groups(start[1]):
            for degrees in group:
                target = np.array([np.deg2rad(degrees),beta])
                ab,spots = capture(target,'survey')
                if watch.check(ab,spots,lambda a,k:capture(a,k)[1]):
                    ab,spots = capture(target,'survey')
                poses.append(ab)
                patterns.append(spots)
            try:
                candidate = estimate(sample,np.array(poses),patterns,tau,start)
            except UnreliableZone as exc:
                log['fits'].append(dict(views=len(poses),reason=str(exc)))
                continue
            metrics = candidate[-1]
            log['fits'].append(metrics)
            if not sufficient(metrics):
                metrics['continue_survey'] = True
                continue
            return candidate
        raise UnreliableZone('Neither survey determined a reliable target')

    observe('zones_start')
    try:
        while True:
            try:
                pole,g,vec,chosen,uvw,metrics = sweep()
                break
            except RestartSurvey:
                log.setdefault('discarded_through',[]).append(log['frames'])
                tracker.last_checked = lock.angle()
        log['coarse_deg'] = np.degrees(pole).tolist()
        observe('sparse_fit',phase=metrics['phase'],pole=pole,count=metrics['views'])
        final = local_refine(tracker,pole,g,capture,log,chosen)
        actual = tracker.travel(final)
        # A post-beta verification at this pose already measured the target.
        # The final imaging sequence independently registers it again.
        if (lock.history[-1]['reason']!='beta_arrival' or
                np.linalg.norm(tracker.last_checked-actual)>1.e-6):
            tracker.check('final_identity')
        lock.focus_correction_nm = float(tracker.focus_nm(actual[1]))
        log.update(accepted=True,pole_deg=np.degrees(final).tolist(),beta_height_nm=tracker.beta_nm,
                   focus_correction_nm=lock.focus_correction_nm,method='tracked_alpha')
        return final,actual,vec,chosen,metrics['phase'],uvw,'tracked_alpha'
    except Exception as exc:
        log['failure'] = str(exc)
        raise
    finally:
        (directory/'angles.json').write_text(json.dumps(angles))
        (out/'zones.json').write_text(json.dumps(log,indent=2,default=float))
