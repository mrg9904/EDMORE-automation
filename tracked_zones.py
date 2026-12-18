"""Alpha-first zone search and tracked arrival. No simulation state is queried."""
import json
import numpy as np

from adaptive_fit import (imbalance, log_imbalance, opposite_spots, pair_signal,
                          pooled_response, weak_response)
from adaptive_zones import SignalWatch, RestartSurvey, new_log
from alpha_index import estimate, verify_later_views
from axis_balance import balance, harmonic_balance, nearest_crossing, survey_pairs
from diffraction_peaks import measure_spots
from microscope import observe
from nanobeam import flu, length
from orientation import follow_beam, rot
from probe_lock import TargetLost
from tilt_tracking import TiltTracker, FineStepReverted
from zones_refine import UnreliableZone


def alpha_groups():
    # Test seven views over twelve degrees, then fill the gaps on the way
    # back through the centre. Reuse all the measured angles when extending.
    return [range(-4,9,2),(7,5),(3,1),(-1,-3),(-5,-6),(-7,-8),
            (-9,-10,-11,-12),(9,10,11,12),(14,16,18,20,-14,-16,-18,-20)]


def sufficient(metrics):
    """Stricter checks before completing the first angular sweep."""
    if metrics.get('requires_validation'):
        return False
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
    # Several harmonics of one row can dwarf a short, independent vector.
    # Check directions, not reciprocal lengths, for angular diversity.
    vectors=q[ids,:2]
    if len(ids)<4 or np.linalg.cond(vectors/np.linalg.norm(vectors,axis=1)[:,None])>6:
        return set()
    return set(ids)


def has_pair(spots, vector, *, minimum=250., tolerance=.055):
    """Require both measured signs close to a predicted reflection."""
    if len(spots)<2:
        return False
    for sign in (-1,1):
        distance=np.linalg.norm(spots[:,:2]-sign*vector,axis=1)
        nearest=distance.argmin()
        if not (distance[nearest]<tolerance and spots[nearest,2]>minimum):
            return False
    return True


def verify_lattice(pole,g,initial,reference,acquire,log):
    """Test a weak phase over symmetric alpha probes without counting flux twice."""
    ids=lattice_support(g,pole,initial)
    required=max(6,.5*len(initial))
    if abs(pole[0])>np.deg2rad(68.5) or len(ids)<4:
        raise UnreliableZone('Insufficient geometric support at arrival')
    if len(ids)<required:
        # A faint member of a pair can have a poor centroid. Require a
        # resolved in-zone pair and independent views of the missing spots.
        if len(ids)<.35*len(initial) or not any(has_pair(initial,q) for q in reference):
            raise UnreliableZone('No independent witness for the weak phase')
    confirmations=[]
    seen=set(ids)
    for sign in [-1,1]:
        target=pole+np.deg2rad([sign*.45,0.])
        actual,extra=acquire(target,'lattice_check')
        support=lattice_support(g,actual,extra)
        if not np.linalg.norm(actual-target)<=1.e-5 or len(ids & support)<4:
            raise UnreliableZone('Independent lattice check failed')
        confirmations.append(len(ids & support))
        seen.update(support)
    if len(seen)<required:
        raise UnreliableZone('Too few distinct lattice positions across the three views')
    log['lattice_checks']=confirmations
    log['lattice_distinct']=len(seen)


def crossing_candidates(initial,g,projected,primary):
    """Use a weak off-zone pair only to propose a new, independent measurement."""
    row=[v[:2] for v in projected if abs(v[2])<.035 and v[:2]@primary>0
         and 4.1<np.linalg.norm(v[:2])<23.6 and has_pair(initial,v[:2],minimum=1500.)]
    if len(row)<2 or np.ptp(np.linalg.norm(row,axis=1))<2.:
        return []
    candidates=[]
    for i,v in enumerate(projected):
        if not (.25<abs(v[2])<1.8 and v[1]>0 and 4.1<np.linalg.norm(v[:2])<22.8):
            continue
        if not has_pair(initial,v[:2],minimum=700.,tolerance=.075):
            continue
        # Both signs must brighten and localise more precisely at the crossing.
        ids=[np.linalg.norm(initial[:,:2]-sign*v[:2],axis=1).argmin() for sign in (-1,1)]
        candidates.append([*g[i],float(min(initial[ids,2]))])
    return candidates


def verify_sparse_pole(initial,pole,g,chosen,acquire,log,*,mixed=False,additional=False):
    """Confirm an indexed pair using an independent surveyed reflection at fixed beta."""
    if chosen is None or len(chosen)<4 or (not mixed and len(initial)!=2):
        return False
    sparse=False
    if mixed:
        support=len(lattice_support(g,pole,initial))
        if support<4 and not additional:
            return False
        sparse=support<.35*len(initial)
        if sparse and not additional:
            evidence=(log.get('fits') or [{}])[-1].get('validation',{})
            if (evidence.get('new_views',0)<4 or evidence.get('distinct',0)<10
                    or not log.get('balance',{}).get('accepted')):
                return False
    at_pole=g@rot(*pole).T
    primary=next((p[:2] for p in at_pole if abs(p[2])<.035
                  and 4.1<np.linalg.norm(p[:2])<23.6
                  and has_pair(initial,p[:2],minimum=700. if sparse else 250.)),None)
    if primary is None:
        return False
    if additional:
        chosen=crossing_candidates(initial,g,at_pole,primary)
    # Probe a previously strong reflection at its predicted rocking maximum.
    # Only step alpha, and insist on readback and a second non-parallel pair.
    for row in sorted(chosen,key=lambda x:-x[3]):
        if mixed and not additional and row[3]<4000.:
            continue
        distances=np.linalg.norm(g-row[:3],axis=1)
        i=distances.argmin()
        if distances[i]>.10 or abs(at_pole[i,2])<.12:
            continue
        if sparse or additional:
            # The reflection used to balance alpha is already counted. Use a
            # different, measured crossing for the independent confirmation.
            balanced=log['balance']['g']
            if min(np.linalg.norm(g[i]-balanced),np.linalg.norm(g[i]+balanced))<.12:
                continue
        alpha=nearest_crossing(g[i],pole[1],pole[0])
        if (alpha is None or abs(alpha)>np.deg2rad(68.8)
                or not .5<abs(np.degrees(alpha-pole[0]))<12.):
            continue
        v=rot(alpha,pole[1])@g[i]
        directions=np.array([primary,v[:2]])
        if additional:
            directions/=np.maximum(np.linalg.norm(directions,axis=1)[:,None],1.e-9)
        if (abs(v[2])>.025 or not 4.1<np.linalg.norm(v[:2])<(22.8 if mixed else 19.)
                or np.linalg.cond(directions)>4):
            continue
        # A minority phase can be much brighter away from the pole. Require
        # both signs on both sides of its predicted crossing in that case.
        for shift in ((-.001,.001) if mixed else (0.,)):
            target=np.array([alpha+shift,pole[1]])
            actual,spots=acquire(target,'independent_pair')
            expected=rot(*actual)@g[i]
            minimum=700. if mixed else 250.
            if additional:
                minimum=max(1800.,1.5*row[3])
            if (not np.linalg.norm(actual-target)<=1.e-5 or abs(expected[2])>.035
                    or not has_pair(spots,expected[:2],minimum=minimum)):
                if mixed:
                    raise UnreliableZone('Minority phase failed the independent reflection check')
                return False
        log['independent_pair']=dict(alpha_deg=float(np.degrees(alpha)),mixed=mixed,
                                     sparse=sparse,from_arrival=additional,
                                     primary=primary.tolist(),secondary=v[:2].tolist())
        return True
    return False


def measure_crossings(primary,pose,g,chosen,acquire,*,exclude=None,travel_limit=12.):
    """Look for a reversal of the dominant sign on a nonparallel row."""
    q=g@rot(*pose).T
    candidates=[]
    for row in chosen:
        distance=np.linalg.norm(g-row[:3],axis=1)
        i=distance.argmin()
        v=g[i]
        if distance[i]>.10 or row[3]<4000. or not 7.<np.linalg.norm(v)<23.5:
            continue
        if exclude is not None:
            b=np.asarray(exclude)
            if min(np.linalg.norm(v-b),np.linalg.norm(v+b))<.12:
                continue
        # In mrad the excitation of a reflection is approximately
        # q_z + |q|^2/2000. The Friedel mate has the opposite signed q_z.
        poses=[nearest_crossing(sign*v,pose[1],pose[0],height=-.0005*(v@v))
               for sign in (1,-1)]
        if None in poses or max(abs(np.asarray(poses)))>np.deg2rad(68.8):
            continue
        travel=np.max(abs(np.asarray(poses)-pose[0]))
        if (travel>np.deg2rad(travel_limit) or abs(poses[0]-poses[1])<.003
                or np.linalg.cond([primary,q[i,:2]])>4.):
            continue
        candidates.append((travel+.04*np.log1p(30000./row[3]),v,poses))
    if not candidates:
        return None
    _,v,poses=min(candidates,key=lambda t:t[0])
    def observe_sign(sign,alpha):
        target=np.array([alpha,pose[1]])
        actual,spots=acquire(target,'signed_bragg')
        if not np.linalg.norm(actual-target)<=1.e-5 or not len(spots):
            raise UnreliableZone('Missing signed Bragg observation')
        predicted=(rot(*actual)@(sign*v))[:2]
        if np.linalg.cond([primary,predicted])>4.:
            raise UnreliableZone('Signed Bragg observation is collinear')
        def strength(pos):
            dist=np.linalg.norm(spots[:,:2]-pos,axis=1)
            j=dist.argmin()
            return float(spots[j,2]) if dist[j]<.06 else 0.
        peak,opposite=strength(predicted),strength(-predicted)
        if not np.isfinite([peak,opposite]).all() or peak<1500.:
            raise UnreliableZone('The expected Bragg sign was not dominant')
        return [peak,opposite]

    signs=(1,-1)
    strengths=[]
    for sign,alpha in zip(signs,poses):
        peak,opposite=observe_sign(sign,alpha)
        if peak<1.3*opposite and (opposite<5000. or peak<1.10*opposite):
            raise UnreliableZone('The expected Bragg sign was not dominant')
        strengths.append([peak,opposite])
    extra={}
    if any(peak<1.3*opposite for peak,opposite in strengths):
        # A broad rocking response can leave two bright mates at each
        # Bragg angle. Both inner signs must already reverse. Reprobe
        # farther out on the same row and require stronger contrast
        # in both directions, without relaxing the acceptance threshold.
        if min(min(s) for s in strengths)<5000.:
            raise UnreliableZone('Insufficient intensity to confirm a broad crossing')
        outer=[nearest_crossing(sign*v,pose[1],pose[0],height=-.001*(v@v))
               for sign in signs]
        if (None in outer or max(abs(np.asarray(outer)))>np.deg2rad(68.8)
                or max(abs(np.asarray(outer)-pose[0]))>np.deg2rad(travel_limit)
                or max(abs(np.asarray(outer)-poses))>np.deg2rad(1.5)):
            raise UnreliableZone('Broad crossing exceeds the tilt interval')
        readings=[]
        for sign,alpha,(p,q0) in zip(signs,outer,strengths):
            peak,opposite=observe_sign(sign,alpha)
            if opposite<700. or peak<max(3000.,1.3*opposite,1.05*p/q0*opposite):
                raise UnreliableZone('Broad crossing failed its signed contrast check')
            readings.append([peak,opposite])
        extra=dict(inner_strengths=strengths,inner_alpha_deg=np.degrees(poses).tolist())
        poses,strengths=outer,readings
    return dict(alpha_deg=np.degrees(poses).tolist(),beta_deg=float(np.degrees(pose[1])),
                strengths=strengths,primary=primary.tolist(),reflection=v.tolist(),**extra)


def confirm_harmonics(initial,pole,g,chosen,acquire,log):
    """Validate a single row by a fresh independent reversal and a return."""
    fit=(log.get('fits') or [{}])[-1]
    if (chosen is None or len(chosen)<3 or fit.get('matched_views',0)<7
            or fit.get('fraction',0)<.4 or fit.get('flux',0)<.15):
        return None
    if not (log.get('balance',{}).get('accepted') or fit.get('validation')
            or (fit.get('matched_views',0)>=13 and fit.get('flux',0)>.85)):
        return None
    q=g@rot(*pole).T
    row=[v[:2] for v in q if v[1]>=0 and abs(v[2])<.035
         and 4.1<np.linalg.norm(v[:2])<23.6 and has_pair(initial,v[:2],minimum=1500.)]
    if len(row)<2:
        return None
    lengths=np.linalg.norm(row,axis=1)
    if np.ptp(lengths)<2. or np.linalg.cond(np.asarray(row)/lengths[:,None])<8.:
        return None
    # Use the best-conditioned measured order for the independent test.
    # The harmonics never count as independent rows. All tests stay at
    # arrival beta and the normal image tracker handles each alpha move.
    options=[]
    for x in chosen:
        distances=np.linalg.norm(g-x[:3],axis=1)
        i=int(distances.argmin())
        v=g[i]
        if not (distances[i]<.08 and x[3]>4000. and 7.<np.linalg.norm(v)<23.5):
            continue
        poses=[nearest_crossing(sign*v,pole[1],pole[0],height=-.0005*(v@v))
               for sign in (1.,-1.)]
        if (None in poses or np.max(abs(np.asarray(poses)))>np.deg2rad(68.8)
                or abs(poses[0]-poses[1])<.003):
            continue
        travel=max(abs(np.asarray(poses)-pole[0]))
        if travel>np.deg2rad(20.):
            continue
        for primary in row:
            test=[np.linalg.cond([primary,(rot(a,pole[1])@v)[:2]]) for a in [pole[0],*poses]]
            if max(test)>4.:
                continue
            # Angle and confidence of both earlier and predicted positions.
            cost=travel+.035*max(test)+.04*np.log1p(30000./x[3])
            options.append((cost,primary,x))
    if not options:
        return None
    _,primary,x=min(options,key=lambda t:t[0])
    log['harmonic_test']=dict(orders=len(row),lengths=lengths.tolist(),verified=False)
    checked=measure_crossings(primary,pole,g,[x],acquire,travel_limit=20.)
    if checked is None:
        return None
    # Require a second observation of the original order at the same pose
    # after the round trip. Do not use the second phase to centre a new target.
    actual,final=acquire(pole,'harmonic_return')
    if (not np.linalg.norm(actual-pole)<=1.e-5
            or not all(has_pair(final,v,minimum=1500.) for v in row)):
        raise UnreliableZone('Original orders missing on return')
    log['harmonic_test'].update(verified=True,crossing=checked)
    log['weak_response']='Harmonics reobserved after an independent sign reversal'
    return harmonic_balance(pole,g,final,acquire,log)


def measured_orders(initial,reference):
    """Require more than two opposite signs of the same reciprocal length."""
    orders=[np.linalg.norm(q) for q in reference
            if 4.1<np.linalg.norm(q)<23.6 and has_pair(initial,q,minimum=1500.)]
    return bool(len(orders)>=2 and np.ptp(orders)>2.)


def broad_survey(fit):
    return (fit.get('matched_views',0)>=13 and fit.get('support',0)>=7
            and fit.get('span',[0,0,0])[2]>.5 and sufficient(fit))


def signed_crossings(initial,pole,g,chosen,acquire,log):
    """Confirm an extinguished second row at its two signed Bragg conditions."""
    fit=(log.get('fits') or [{}])[-1]
    if chosen is None or len(chosen)<3 or fit.get('span',[0,0,0])[2]<.5:
        return False
    validation=fit.get('validation',{})
    minor=(validation.get('new_views',0)>=4 and validation.get('distinct',0)>=10
           and log.get('balance',{}).get('accepted',False))
    strong=(fit.get('matched_views',0)>=9 and fit.get('fraction',0)>.75
            and fit.get('flux',0)>.80)
    q=g@rot(*pole).T
    # In a mixed pattern, one row of harmonics can dominate all of the
    # indexed peaks. Use a fresh, non-parallel signed pair to test the
    # second direction after a well-supported, independently balanced fit.
    if (not minor and not strong and broad_survey(fit) and fit.get('fraction',0)>.5
            and fit.get('flux',0)>.3 and log.get('balance',{}).get('accepted')):
        minor=measured_orders(initial,q[abs(q[:,2])<.035,:2])
    if not (minor or strong):
        return False
    primary=next((v[:2] for v in q if abs(v[2])<.035 and 4.1<np.linalg.norm(v[:2])<23.6
                  and has_pair(initial,v[:2],minimum=700.)),None)
    if primary is None:
        return False
    checked=measure_crossings(primary,pole,g,chosen,acquire,
                              exclude=log['balance']['g'] if minor else None)
    if checked is None:
        return False
    log['signed_crossings']=checked
    return True


def single_observed_row(q,g,zone,chosen,fit):
    """Find multiple observed orders on just one in-zone direction."""
    if (fit.get('matched_views',0)<13 or fit.get('fraction',0)<.9
            or fit.get('flux',0)<.9):
        return None
    observed=[]
    for row in chosen:
        dist=np.linalg.norm(g[zone]-row[:3],axis=1)
        if row[3]>=4000. and dist.min()<.12:
            observed.append(zone[dist.argmin()])
    if len(observed)<2:
        return None
    lengths=np.linalg.norm(q[observed,:2],axis=1)
    if np.ptp(lengths)<=2.:
        return None
    k=np.argmin(abs(lengths-12.))
    i=observed[k]
    normal=q[i,[1,0]]*[1.,-1.]/lengths[k]
    return i if np.max(abs(q[observed,:2]@normal))<=.35 else None


def anticipate_single_row(pole,g,chosen,current,acquire,log,*,survey=None):
    """Verify the second direction while it is still reachable at survey beta."""
    fit=(log.get('fits') or [{}])[-1]
    bracket=log.get('balance',{})
    if (fit.get('matched_views',0)<7 or fit.get('support',0)<4
            or fit.get('fraction',0)<.8 or fit.get('flux',0)<.85
            or not (bracket.get('accepted') or bracket.get('centred'))):
        return
    q=g@rot(*pole).T
    length=np.linalg.norm(q,axis=1)
    zone=np.flatnonzero((abs(q[:,2])<.035)&(length>4.1)&(length<23.6))
    if len(zone)<4:
        return
    i=zone[np.argmin(abs(length[zone]-12.))]
    transverse=q[i,[1,0]]*[1.,-1.]/length[i]
    near=(length<23.6)&(abs(q[:,2])<2.)
    optional=bool(np.any(abs(q[near,:2]@transverse)>.35))
    if optional:
        # Some predicted directions are too dim to observe. Test a second
        # row while it is still accessible, unless the survey already
        # contains two independent measured sign changes.
        i=single_observed_row(q,g,zone,chosen,fit)
        if (i is None or survey is None or
                survey_reversals(pole,g,chosen,survey) is not None):
            return
    before=np.array([pole[0],current[1]])
    primary=(rot(*before)@g[i])[:2]
    try:
        checked=measure_crossings(primary,before,g,chosen,acquire,exclude=bracket['g'])
        if checked is None and optional:
            # Merging rocking maxima can hide a nonparallel lower order.
            # A mate present in multiple survey views can propose a test,
            # but only two fresh signed observations qualify it.
            recovered=survey_pairs(g,*survey,current[1])
            checked=measure_crossings(primary,before,g,recovered,acquire,exclude=bracket['g'])
            if checked is not None:
                checked['from_survey_pairs']=True
    except UnreliableZone as exc:
        if not optional:
            raise
        # The arrival may still supply two independent directions. Failed
        # intensity checks never qualify an otherwise inconclusive arrival.
        log['unconfirmed_crossing']=str(exc)
        return
    if checked is not None:
        checked['arrival_direction']=q[i,:2].tolist()
        log['before_beta_crossings']=checked


def survey_reversals(pole,g,chosen,survey):
    """Find two independent sign reversals at four recorded survey angles."""
    poses,patterns=survey
    if len(poses)!=len(patterns) or len(poses)<4 or np.ptp(np.asarray(poses)[:,1])>1.e-5:
        return None
    seen=[]
    for row in chosen:
        dist=np.linalg.norm(g-row[:3],axis=1)
        i=dist.argmin()
        v=g[i]
        q=rot(*pole)@v
        if (dist[i]>.10 or abs(q[2])<.25 or row[3]<4000.
                or not 7.<np.linalg.norm(v)<23.5):
            continue
        # Test both signs near their predicted Ewald intersections.
        height=.0005*(v@v)
        evidence={}
        for j,(ab,peaks) in enumerate(zip(poses,patterns)):
            p=rot(*ab)@v
            sign=-np.sign(p[2])
            if abs(abs(p[2])-height)>.5*height or not has_pair(peaks,p[:2],minimum=700.):
                continue
            positive,negative=[peaks[np.linalg.norm(peaks[:,:2]-s*p[:2],axis=1).argmin(),2]
                               for s in (sign,-sign)]
            if positive>max(4000.,1.5*negative):
                evidence[sign]=j
        if len(evidence)<2:
            continue
        ids=list(evidence.values())
        for direction,prior in seen:
            indices=prior+ids
            a=np.asarray(poses)[indices,0]
            if (np.linalg.cond([direction,q[:2]])<4.
                    and np.min(np.diff(np.sort(a)))>1.e-4):
                return dict(survey_views=indices,alpha_deg=np.degrees(a).tolist(),
                            beta_deg=float(np.degrees(poses[0][1])))
        seen.append((q[:2],ids))
    return None


def verified_orders(initial,reference,log,*,survey=None,pole=None,g=None,chosen=None):
    if len(initial)<4 or len(reference)<4:
        return False
    matches=np.linalg.norm(initial[:,None,:2]-reference[None,:,:],axis=2).min(axis=1)
    if np.max(matches)>.055 or not measured_orders(initial,reference):
        return False
    if 'before_beta_crossings' in log:
        direction=log['before_beta_crossings'].get('arrival_direction')
        return direction is None or has_pair(initial,np.asarray(direction),minimum=1500.)
    fit=(log.get('fits') or [{}])[-1]
    if (survey is None or chosen is None or fit.get('matched_views',0)<13
            or fit.get('fraction',0)<.9 or fit.get('flux',0)<.9
            or fit.get('support',0)<4):
        return False
    checked=survey_reversals(pole,g,chosen,survey)
    if checked is None:
        return False
    log['before_beta_crossings']=checked
    return True


def verified_correction(pole,delta,uncertainty,jac,sigma,initial,measure,record):
    """Take a bounded step and retain only an observed improvement."""
    large=np.linalg.norm(delta)>1.5
    best=pole
    before=np.linalg.norm(initial/sigma)
    change=delta
    for index in range(2 if large else 1):
        if large:
            change=change*min(1.,1.2/np.linalg.norm(change))
        trial=follow_beam(best,-change)
        if not np.isfinite(trial).all() or np.any(abs(trial)>np.deg2rad([69,29])):
            record['limited_by_stage']=True
            return best
        if abs(trial[1]-best[1])<2.e-5:
            trial[1]=best[1]
            record['alpha_only']=True
        try:
            actual,values=measure(trial,'verify' if index==0 else 'verify_residual')
        except FineStepReverted:
            record['fine_reverted']=True
            return best
        if not np.isfinite(values).all():
            record['missing_pair']=True
            record['rejected']=True
            return best
        after=np.linalg.norm(values/sigma)
        record.setdefault('steps',[]).append(dict(change_mrad=change.tolist(),
                    before=float(before),after=float(after)))
        if after>=before:
            record['rejected']=True
            return best
        best=trial
        record['verified']=True
        if not large or index:
            break
        # Predict the remaining error from the newly measured intensities.
        # The observed response must agree with the earlier slope estimate.
        residual=np.linalg.lstsq(jac/sigma[:,None],values/sigma,rcond=None)[0]
        record['residual_mrad']=residual.tolist()
        if (after>.75*before or np.linalg.norm(residual)<max(.23,2.5*uncertainty)
                or np.linalg.norm(residual)>1.35
                or np.linalg.norm(residual-(delta+actual))>max(.4,3*uncertainty)):
            break
        change=residual
        before=after
    return best


def local_refine(tracker, pole, g, acquire, log, chosen=None, *, survey=None):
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
            if verified_orders(initial,reference,log,survey=survey,pole=pole,g=g,chosen=chosen):
                log['weak_response']='Independent crossings before beta and multiple orders at arrival'
                return harmonic_balance(pole,g,initial,acquire,log)
            if verify_sparse_pole(initial,pole,g,chosen,acquire,log):
                log['weak_response']='Independent reflection verified at a second alpha'
                return harmonic_balance(pole,g,initial,acquire,log)
            if signed_crossings(initial,pole,g,chosen,acquire,log):
                log['weak_response']='Independent signed Bragg crossings verified'
                return harmonic_balance(pole,g,initial,acquire,log)
            extra=confirm_harmonics(initial,pole,g,chosen,acquire,log)
            if extra is not None:
                return extra
            raise
        share=initial[matches,2].sum()/initial[:,2].sum()
        fit=(log.get('fits') or [{}])[-1]
        validation=fit.get('validation',{})
        confirmed=(validation.get('new_views',0)>=3 and validation.get('distinct',0)>=10
                   and validation.get('median_cost',np.inf)<.02)
        broad=broad_survey(fit)
        few=(share<.8 and len(lattice_support(g,pole,initial))<.5*len(initial)
             and (confirmed or broad) and log.get('balance',{}).get('accepted'))
        if (share<.3 or few) and verify_sparse_pole(initial,pole,g,chosen,acquire,log,mixed=True):
            log['weak_response']='Minority phase verified at two independent alpha positions'
            return pole
        if (few and broad and verify_sparse_pole(initial,pole,g,chosen,acquire,log,
                                                 mixed=True,additional=True)):
            log['weak_response']='Off-zone pair confirmed at a second alpha'
            return pole
        if share<.3 and signed_crossings(initial,pole,g,chosen,acquire,log):
            log['weak_response']='Minority phase verified at signed Bragg crossings'
            return pole
        if share<.8:
            # A strong unrelated reflection can overwhelm a weaker phase.
            # Demand a unique geometric match at three distinct readbacks.
            verify_lattice(pole,g,initial,reference,acquire,log)
        log['arrival_matches'] = len(q)
        log['weak_response'] = 'Verified by lattice projections only'
        return harmonic_balance(pole,g,initial,acquire,log)
    centre,totals=pair_signal(initial,pairs)
    values = [centre]
    weakest=totals.copy()
    motion = [start]
    log['pairs'] = pairs.tolist()
    for d in (-1.2,1.2):
        x,spots = measure(pole+np.array([d*.001,0.]),'alpha_probe')
        measured,strength=pair_signal(spots,pairs)
        values.append(measured)
        weakest=np.minimum(weakest,strength)
        motion.append(x)
    motion,values=np.array(motion),np.array(values)
    mode='imbalance'
    pooled=pooled_response(pairs,motion,values,totals)
    try:
        fit=weak_response(pairs,motion,values,bounded=True)
    except UnreliableZone as exc:
        if pooled is not None:
            fit,mode=pooled,'pooled'
        else:
            # First use the conservative two-direction test. A larger or
            # shallower log-ratio estimate also needs a third bright pair
            # in all three views, then independent images at the new tilt.
            for bounded in (False,True):
                try:
                    fit=weak_response(pairs,motion,values,log_ratio=True,bounded=bounded)
                except UnreliableZone:
                    continue
                if not bounded or np.all(weakest[fit[1]]>=5000.):
                    mode='bounded_log_ratio' if bounded else 'log_ratio'
                    break
            else:
                log['weak_response'] = str(exc)
                return pole
    else:
        # The scatter of a single slope fit has just one residual degree
        # of freedom. A spuriously quiet pair can outweigh every other row.
        if pooled is not None and (fit[-1]>.065 or np.linalg.norm(fit[0]-pooled[0])>.4):
            fit,mode=pooled,'pooled'
    delta,ids,jac,sigma,uncertainty=fit
    if mode!='imbalance':
        values=log_imbalance(values)
    log['local'] = dict(delta_mrad=delta.tolist(),pairs=len(ids),uncertainty=uncertainty,
                        response=mode)
    threshold=max(.06 if mode.endswith('log_ratio') else .045,uncertainty)
    if mode=='pooled':
        threshold=max(.10,1.4*uncertainty)
    if np.linalg.norm(delta)<threshold:
        return pole
    def response(angle,kind):
        actual,peaks=measure(angle,kind)
        y=imbalance(peaks,pairs)[ids]
        return actual,log_imbalance(y) if mode!='imbalance' else y
    return verified_correction(pole,delta,uncertainty,jac,sigma,values[0][ids],response,log['local'])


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
        pending=[]
        for beta,group in survey_groups(start[1]):
            for degrees in group:
                target = np.array([np.deg2rad(degrees),beta])
                ab,spots = capture(target,'survey')
                if watch.check(ab,spots,lambda a,k:capture(a,k)[1]):
                    ab,spots = capture(target,'survey')
                poses.append(ab)
                patterns.append(spots)
            try:
                candidate = estimate(sample,np.array(poses),patterns,tau,start,
                                     allow_provisional=True)
            except UnreliableZone as exc:
                log['fits'].append(dict(views=len(poses),reason=str(exc)))
                candidate=None
            else:
                metrics = candidate[-1]
                log['fits'].append(metrics)
                if sufficient(metrics):
                    return candidate,(poses,patterns)
                metrics['continue_survey'] = True
            # A bright second phase may lower the integrated intensity
            # fraction even as fresh views confirm the original geometry.
            for prior in reversed(pending):
                if candidate is not None and (metrics['phase']!=prior[-1]['phase']
                        or np.linalg.norm(candidate[0]-prior[0])>.003):
                    continue
                evidence=verify_later_views(prior[1],prior[-1],poses,patterns,tau)
                if evidence is not None:
                    log['fits'].append(dict(prior[-1],continue_survey=False,
                                            requires_validation=False,validation=evidence))
                    return prior,(poses,patterns)
            if candidate is not None:
                pending.append(candidate)
        raise UnreliableZone('Neither survey determined a reliable target')

    observe('zones_start',views=len(alpha_groups()[0]))
    try:
        while True:
            try:
                (pole,g,vec,chosen,uvw,metrics),survey = sweep()
                break
            except RestartSurvey:
                log.setdefault('discarded_through',[]).append(log['frames'])
                tracker.last_checked = lock.angle()
                tracker.alpha_path = 0.
        log['survey_pole_deg'] = np.degrees(pole).tolist()
        observe('sparse_fit',phase=metrics['phase'],pole=pole,count=metrics['views'])
        pole,g = balance(pole,g,chosen,np.array(angles[-1]),capture,log,survey=survey)
        log['coarse_deg'] = np.degrees(pole).tolist()
        anticipate_single_row(pole,g,chosen,np.array(angles[-1]),capture,log,survey=survey)
        final = local_refine(tracker,pole,g,capture,log,chosen,survey=survey)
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
