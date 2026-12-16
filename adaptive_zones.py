"""Adaptive zone alignment. All samples share the acquisition and verification policy."""
import json
import time
import numpy as np
from scipy.spatial import cKDTree

from adaptive_fit import (sparse, refine_pairs, geometric_refine, projection_verified,
                          redundant_probe_allowed)
from diffraction_peaks import measure_spots
from mgo_templates import InsufficientSpots
from microscope import observe
from nanobeam import flu, length
from orientation import peaks, project, reflections, rot, index_mixture, intersections
from rocking import tilt, NoDiffraction
from probe_lock import TargetLost
from zones_refine import refine, UnreliableZone

PHASES = {'Au': 'Au', 'FeOx': 'Fe2O3', 'MgO': 'MgO', 'Ag': 'Ag',
          'nanotubes': 'graphite', 'needles': 'ZnO'}


def materials(sample):
    if sample.endswith('_powder'):
        return ('MgO','Au','ZnO')
    return (PHASES[sample.split('_')[0]],)


def scan_positions(sample):
    radius = .1643 if sample.startswith(('Au','FeOx','nanotubes','needles')) else .106
    angles = np.arange(88)*2*np.pi/88
    return radius*np.column_stack([np.cos(angles),np.sin(angles)])


def arc_indices(n):
    return np.rint(np.arange(n)*88/n).astype(int)


def sensitive_arcs(positions, rows, g, tau, width):
    """Select views predicted to cross the rocking maxima of observed planes."""
    dist, ids = cKDTree(g).query(rows[:,:3])
    observed = g[np.unique(ids[dist<.5])]
    stage = np.array([rot(*p) for p in positions])
    normals = np.r_[tau*.001,1.] @ stage
    z = observed @ normals.T
    mask = abs(abs(z)-.0005*np.sum(observed**2,axis=1)[:,None]) < width
    return np.nonzero(mask.any(0))[0]


def solve(sample, acquire, tau, log, *, remeasure=None):
    """Both live acquisition and recorded-frame replay use this decision tree."""
    phases = materials(sample)
    coverage = bool(log.get('check_coverage'))
    checked = log.get('extractor') == 'verified'
    enhanced = checked or log.get('extractor') == 'radial'
    positions = scan_positions(sample)
    cache = {}
    def extend(indices, kind='survey'):
        for i in indices:
            if i not in cache:
                cache[i] = acquire(positions[i],kind)
                log['scan_frames'][str(i)] = log['frames']-1
    def observations(indices=None):
        data = [cache[i] for i in sorted(cache if indices is None else indices)]
        ab = np.array([a for a,_ in data])
        return ab, project([p for _,p in data],ab,tau)

    extend(arc_indices(4))
    # A square MgO <001> pattern has a more constrained four-view fit.
    # It must prove itself on the measured data, including mixed powder.
    if 'MgO' in phases:
        def projection(pole):
            if not log.get('four_view_projection') or remeasure is None:
                return None
            from mgo_templates import square_projection
            ids=sorted(cache)
            return square_projection([cache[i][0] for i in ids],
                [remeasure(log['scan_frames'][str(i)]) for i in ids],pole,tau)
        def square(target,kind):
            if kind=='survey':
                return cache[int(np.argmin(np.linalg.norm(positions-target,axis=1)))]
            return acquire(target,kind)
        try:
            pole = refine(square,tau,log,projection=projection)
            empty = np.empty((0,4))
            return pole,empty,empty,'MgO',np.array([0,0,1]),'zones'
        except (UnreliableZone,InsufficientSpots) as exc:
            log['square_rejection'] = str(exc)
            if checked and remeasure is not None:
                for i,(angle,_) in cache.items():
                    cache[i] = angle,remeasure(log['scan_frames'][str(i)])

    seed = None
    refined = False
    counts=(8,12,20,32) if log.get('early_check') else (12,20,32)
    for n in counts:
        # The early views are a subset of the usual 12-view survey.
        # Keep all four antipodal pairs when growing the survey.
        indices=arc_indices(12)[[0,1,3,4,6,7,9,10]] if n==8 else arc_indices(n)
        extend(indices)
        ab,rows = observations()
        record = dict(views=len(ab))
        log['fits'].append(record)
        # A weak pattern can still support a geometric fit. Only a fully
        # empty survey, repeated on the raw frames, permits a new target.
        if (len(ab)>=28 and not len(rows) and log.get('check_empty')
                and remeasure is not None):
            for i,(angle,_) in cache.items():
                cache[i]=angle,remeasure(log['scan_frames'][str(i)])
            ab,rows=observations()
            record['rechecked_spots']=len(rows)
            if not len(rows):
                log['reason']=f'No off-axis spots in {len(ab)} distinct tilt views'
                raise NoDiffraction(log['reason'])
        try:
            fitted = sparse(rows,ab,phases,tau,record,check_coverage=coverage)
            if checked and fitted[3] is None:
                raise UnreliableZone('No indexed low-order pole yet')
            if n==8:
                evidence=record.get('coverage',{})
                if (evidence.get('distinct',0)<8 or evidence.get('span_mrad',0)<.5 or
                        evidence.get('flux_fraction',0)<.9 or record['observations']<32):
                    raise UnreliableZone('More angular coverage needed')
                pole,vec,chosen,mat,uvw,g=fitted
                pole,g=geometric_refine(rows,ab,g,pole,tau,record)
                if (record['weighted_rms_mrad']>=.002 or max(record['view_checks_mrad'])>.12):
                    raise UnreliableZone('Eight-view fit needs verification')
                fitted=pole,vec,chosen,mat,uvw,g
                refined=True
            seed = fitted
            break
        except (ValueError,np.linalg.LinAlgError) as exc:
            record['reason'] = str(exc)

    if seed is not None:
        pole,vec,chosen,mat,uvw,g = seed
        # An independent estimate is available even if very few spots
        # have a measurable Friedel imbalance gradient near this zone.
        if enhanced and mat is not None and not refined:
            try:
                pole,g = geometric_refine(rows,ab,g,pole,tau,record)
            except (ValueError,np.linalg.LinAlgError) as exc:
                record['projection_rejection'] = str(exc)
        log['coarse_deg'] = np.degrees(pole).tolist()
        observe('sparse_fit',phase=mat,pole=pole,count=len(cache))
        projected = g @ rot(*pole).T
        reference = projected[abs(projected[:,2])<(.012 if mat else .15),:2]
        try:
            final = refine_pairs(acquire,pole,tau,reference,log,
                                 conditional=(checked and 'view_checks_mrad' in record and
                                              'projection_rejection' not in record),
                                 redundant=bool(checked and log.get('redundant_probe')
                                                and redundant_probe_allowed(record)))
            if enhanced and projection_verified(record) and np.linalg.norm(final-pole)>.00085:
                raise UnreliableZone('Local symmetry disagrees with the multi-view fit')
            method = 'weak_pairs' if log.get('weak_fit',{}).get('verified') else 'pairs'
            if method=='weak_pairs' and log.get('prefer_directional') and log['weak_fit'].get('redundant'):
                method='directional'
            return final,vec,chosen,mat,uvw,method
        except UnreliableZone as exc:
            log['pair_rejection'] = str(exc)

        if enhanced and mat is not None:
            if projection_verified(record):
                return pole,vec,chosen,mat,uvw,'projection'
            if len(cache)<28:
                extend(arc_indices(20),'bragg')
                more_ab, more_rows = observations()
                extra = dict(views=len(more_ab))
                log['fits'].append(extra)
                try:
                    r,v,c,m,u,other = sparse(more_rows,more_ab,phases,tau,extra,check_coverage=coverage)
                    if m==mat:
                        r,_ = geometric_refine(more_rows,more_ab,other,r,tau,extra)
                        extra['agreement_mrad'] = float(np.linalg.norm(r-pole)*1000)
                        if projection_verified(extra) and extra['agreement_mrad']<1.5:
                            return r,v,c,m,u,'projection'
                except (ValueError,np.linalg.LinAlgError) as exc:
                    extra['projection_rejection'] = str(exc)

        # Sparse high-index zones may not have two independent visible
        # opposite pairs. Use two nested excitation windows for confirmation.
        if mat is not None:
            inner = set(cache).union(sensitive_arcs(positions,rows,g,tau,.09))
            outer = inner.union(sensitive_arcs(positions,rows,g,tau,.14))
            if len(outer)<=65 and len(outer-inner)>=3:
                extend(sorted(outer),'bragg')
                try:
                    narrow = reflections(observations(inner)[1])
                    broad = reflections(observations()[1])
                    m1,a1,v1,_,_ = index_mixture(narrow,phases)
                    m2,a2,v2,direction,_ = index_mixture(broad,phases)
                    diff = float(np.linalg.norm(a1-a2)*1e3)
                    log['windows'] = dict(counts=[len(inner),len(outer)],difference_mrad=diff)
                    if (mat==m1==m2 and min(len(v1),len(v2))>=6 and diff<.24
                            and np.linalg.norm(a2-pole)<.002):
                        return a2,broad,v2,m2,direction,'bragg'
                except ValueError as exc:
                    log['window_rejection'] = str(exc)
    log['reason'] = log.get('pair_rejection') or log['fits'][-1].get('reason','Unconfirmed pole')
    observe('zones_fallback',reason=log['reason'])
    extend(range(88),'fill')
    ab,rows = observations()
    if checked:
        record = dict(views=len(ab))
        log['fits'].append(record)
        try:
            r,v,c,m,u,other = sparse(rows,ab,phases,tau,record,check_coverage=coverage)
            if m is not None:
                r,_ = geometric_refine(rows,ab,other,r,tau,record)
                if projection_verified(record):
                    return r,v,c,m,u,'projection'
        except (ValueError,np.linalg.LinAlgError) as exc:
            record['projection_rejection'] = str(exc)
    vec = reflections(rows)
    try:
        mat,pole,chosen,uvw,_ = index_mixture(vec,phases)
    except ValueError:
        pole,chosen = intersections(vec)
        mat,uvw = None,None
    return pole,vec,chosen,mat,uvw,'rocking'


def new_log():
    return dict(frames=0,stages=[],lengths_m=[],exposure_s=[],scan_frames={},
                fits=[],pairs=[],centers=[],accepted=False)


class RestartSurvey(Exception):
    """Discard an interrupted fit without losing the raw acquisition history."""


def shared_spots(reference,current):
    """One-to-one matches at identical stage angles, in mrad."""
    if not len(reference) or not len(current):
        return 0
    distances,index=cKDTree(current[:,:2]).query(reference[:,:2])
    return len(np.unique(index[distances<.25]))


class SignalWatch:
    def __init__(self,lock,log):
        self.lock,self.log=lock,log
        self.events=log.setdefault('signal_checks',[])
        self.empty=0
        self.anchor=None
        self.recoveries=0
        self.threshold=3

    def check(self,angle,spots,read):
        if len(spots):
            self.empty=0
            self.threshold=3
            if self.anchor is None or len(spots)>len(self.anchor[1]):
                self.anchor=(angle.copy(),spots.copy(),self.log['frames'])
            return False
        self.empty+=1
        if self.empty<(6 if self.anchor is None else self.threshold):
            return False
        event=dict(frame=self.log['frames'],empty=self.empty,verified=False)
        self.events.append(event)
        observe('signal_loss',empty=self.empty,has_anchor=self.anchor is not None)
        self.empty=0
        if self.anchor is not None:
            ab,known,index=self.anchor
            event.update(reference_frame=index,reference_spots=len(known))
            required=min(3,len(known))
            matches=shared_spots(known,read(ab,'reference_check'))
            event['before_matches']=matches
            if matches>=required:
                # A weak angular interval is not loss of the original field.
                event.update(verified=True,action='reference_visible')
                self.threshold=8
                observe('signal_verified',matches=matches,recovered=False)
                return True
        elif self.recoveries:
            raise TargetLost('No measurable reflections after registration and six fresh views')
        if self.recoveries>=2:
            event['action']='recovery_limit'
            raise TargetLost('Repeated diffraction loss after two recoveries')
        self.recoveries+=1
        event['action']='recenter'
        self.lock.verify('signal_loss')
        if self.anchor is not None:
            matches=shared_spots(known,read(ab,'recovery_verify'))
            event['after_matches']=matches
            if matches<required:
                raise TargetLost('Original diffraction pattern did not return after registration')
            event['verified']=True
            observe('signal_verified',matches=matches,recovered=True)
        else:
            event['action']='retry_empty_field'
        self.threshold=3
        # Keep a proven anchor across restarts. An initially empty survey
        # cannot claim a verified recovery until its first real reflection.
        raise RestartSurvey


def acquire_adaptive(m,out,proj,tau,*,sample,lock=None):
    start = time.perf_counter()
    directory = out/'series'
    directory.mkdir()
    cl = length(m,.295)
    if not np.isclose(cl,.295):
        raise ValueError('Unexpected camera length')
    exposure = 6. if sample.startswith('nanotubes') else 2.
    previous = np.zeros(2)
    angles = []
    log = new_log()
    log['extractor'] = 'verified'
    log['check_coverage'] = True
    log['early_check'] = True
    log['four_view_projection'] = True
    log['check_empty'] = True
    log['redundant_probe'] = True
    log['prefer_directional'] = True
    def remeasure(i):
        return measure_spots(np.load(directory/f'{i}.npy'),cl,proj,tau)
    watch=SignalWatch(lock,log) if lock is not None else None
    def capture(target,kind):
        nonlocal previous
        if not np.isfinite(target).all() or np.any(abs(target)>np.deg2rad([69,29])):
            raise UnreliableZone('Outside working range')
        # Move in small increments, then verify both axes after reversal.
        for mid in np.linspace(previous,target,int(np.linalg.norm(target-previous)/.03)+2)[1:-1]:
            tilt(m,mid)
        previous = tilt(m,target,True)
        if np.linalg.norm(previous-target)>.0002:
            raise UnreliableZone('Stage readback outside tolerance')
        seconds = .18 if kind=='bracket' else exposure
        image,_ = flu(m,seconds,512)
        np.save(directory/f"{log['frames']}.npy",image.astype('uint16'))
        angles.append(previous.tolist())
        log['stages'].append(kind)
        log['lengths_m'].append(cl)
        log['exposure_s'].append(seconds)
        log['frames'] += 1
        square = ('MgO' in materials(sample) and 'square_rejection' not in log
                  and kind not in ('reference_check','recovery_verify'))
        spots = (peaks if square else measure_spots)(image,cl,proj,tau)
        observe('zones_frame',kind=kind,number=log['frames'],ab=previous,spots=len(spots),image=image)
        return previous,spots,image

    def check_view(target,kind):
        return capture(target,kind)[1]

    def acquire(target,kind):
        ab,spots,image=capture(target,kind)
        if watch is not None and kind!='bracket':
            measured=(measure_spots(image,cl,proj,tau) if 'MgO' in materials(sample)
                      and 'square_rejection' not in log else spots)
            if watch.check(ab,measured,check_view):
                # The reference visit changed the angle and the last frame ID.
                ab,spots,_=capture(target,kind)
        return ab,spots

    observe('zones_start')
    try:
        while True:
            try:
                pole,vec,chosen,mat,uvw,method = solve(sample,acquire,tau,log,remeasure=remeasure)
                break
            except RestartSurvey:
                # Never mix stale, partially illuminated measurements with
                # measurements after recovery, including opposite-pair ratios.
                keep=('frames','stages','lengths_m','exposure_s','signal_checks','attempts',
                      'extractor','check_coverage','early_check','four_view_projection',
                      'check_empty','redundant_probe','prefer_directional')
                log.setdefault('attempts',[]).append({k:v for k,v in log.items() if k not in keep})
                state={k:log[k] for k in keep}
                log.clear()
                log.update(new_log(),**state)
                observe('survey_restart')
        log.update(method=method,phase=mat,accepted=method!='rocking',pole_deg=np.degrees(pole).tolist())
        return pole,previous,vec,chosen,mat,uvw,method
    except (TargetLost,NoDiffraction) as exc:
        log['reason']=str(exc)
        raise
    finally:
        log.update(seconds=time.perf_counter()-start,scan_views=len(log['scan_frames']))
        (directory/'ab.json').write_text(json.dumps(angles))
        (out/'zones.json').write_text(json.dumps(log,indent=2))
        print('Adaptive',log.get('method'),log['frames'],log.get('reason',''),flush=True)
