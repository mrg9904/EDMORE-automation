"""Keep the registered field and the selected diffraction area together."""
import json
import time
from dataclasses import dataclass
import cv2
import numpy as np

from microscope import acquire, blanker, observe, set_mag, move_nm, SearchSeries
from nanobeam import DIFF, aperture, condense, ellipse, flu, length, point, xy
from rocking import calibrate, centre as direct_spot
from diffraction_alignment import centre_pixels
from illumination import calibrate_hole, survey, select_c2, change, steer
from targets import (field_registration, local_registration, compact_registration, register_final, matrix, contrast_envelope,
                     outline_registration, untilt_field, needle_relock, NEEDLE_MAG)


class TargetLost(RuntimeError):
    """The original target can no longer be verified. Never index another one silently."""


class WeakField(TargetLost):
    """No reliable image match. There is no evidence of a different particle."""


def stage_readback(m):
    p=m.specimen.stage.position
    return (p.x,p.y,p.z,p.a,p.b)


def remember_xy(lock,step):
    """Keep the last measured translation for the post-tilt drift model."""
    delta=np.asarray(step,float)
    if delta.shape==(2,) and np.isfinite(delta).all() and np.linalg.norm(delta)>.5:
        lock.xy_move=(time.monotonic(),delta.tolist())


@dataclass
class ArrivalFrame:
    """The image just registered by the beta tracker on the survey camera."""
    image: np.ndarray
    scale: float
    info: dict
    source: str
    measured_at: float
    stage: tuple
    settings: tuple

    def current(self,m,mag):
        if (mag not in (17500,28500) or self.image.shape!=(512,512)
                or self.info.get('detector')!='BM-Ceta' or not self.settings
                or not 0.<=time.monotonic()-self.measured_at<=3.):
            return False
        return (stage_readback(m)==self.stage and m.optics.magnification.value.nominal==mag
                and self.settings==(mag,512,.5,SearchSeries().illumination(m)))


def footprint(image,px,radius):
    """Require a valid disc even if the specimen obscures the half-height edge."""
    def valid(c,r,ast):
        return (np.isfinite([*c,r,*ast]).all() and abs(r-radius)<=4.
                and np.linalg.norm(ast)<=3. and np.linalg.norm(c)+r<=.46*len(image)*px)
    if not np.isfinite(image).all() or image.max()>=65535:
        raise TargetLost('Invalid Flucam footprint')
    standard=None
    try:
        result=ellipse(image,px)
        if valid(*result):
            standard=result
            if abs(result[1]-radius)<1.25 and np.linalg.norm(result[2])<.9:
                return (*result,'standard')
    except ValueError:
        pass
    # Bragg contrast can cut a notch in the bright part of a disc. Accept
    # only two neighbouring contours that agree on centre and width and
    # independently pass the original radius, astigmatism and clipping gates.
    prior=None
    candidates=[]
    for level in (.35,.28,.21,.15,.10):
        if image.max()*level<12.:
            break
        try:
            current=ellipse(image,px,level=level)
        except ValueError:
            prior=None
            continue
        if not valid(*current):
            prior=None
            continue
        if (prior is not None and np.linalg.norm(prior[0]-current[0])<.65
                and abs(prior[1]-current[1])<.85 and np.linalg.norm(prior[2]-current[2])<.85):
            candidates.append(prior)
        prior=current
    if candidates:
        # A partly obscured small contour can have an apparently valid
        # diameter while its centre is biased. Prefer an adjacent pair of
        # round, stable edges at the calibrated probe radius.
        def cost(fit):
            return abs(fit[1]-radius)+2.*np.linalg.norm(fit[2])
        best=min(candidates,key=cost)
        if standard is None or cost(best)<cost(standard):
            return (*best,'multiple_contours')
    if standard is not None:
        return (*standard,'standard')
    raise TargetLost('Unreliable illumination footprint')


def fresh_screen(m, *, hold=False):
    # The Twin retains pixels outside the screen disc after Ceta imaging.
    # Clear the whole field with the beam blanked before changing modes.
    blanker(m).blank()
    m.detectors.screen.retract()
    m.detectors.screen.insert()
    if not hold:
        blanker(m).unblank()


def prealign(m,out):
    """Measure the projector correction before the first specimen reference."""
    observe('prealign')
    start=time.monotonic()
    log={}
    try:
        # The unknown height can change the apparent beam radius by tens
        # of nm. Use broad illumination here and defer probe tuning.
        o=m.optics
        d=o.deflectors
        fresh_screen(m,hold=True)
        set_mag(m,8300)
        aperture(m,50)
        o.spot_size_index=5
        o.intensity=.513
        blanker(m).unblank()
        frame,px=flu(m,.15,256)
        delta,r,ast=ellipse(frame,px)
        observe('beam',image=frame,radius=r,mag=8300,distance=np.linalg.norm(delta),
                astig=np.linalg.norm(ast))
        d.beam_shift=point(-delta,1e-9)
        o.stigmators.condenser_stigmator=point(-ast/304)
        # Set an intermediate cone for the direct-beam measurement.
        # Its crossover at the specimen is independent of display defocus.
        o.intensity=.4786+65/8732.8
        o.projector_mode=DIFF
        p,t=calibrate(m,adaptive_log=log)
        observe('calibrated',tau=t)
        observe('align_diffraction',tau=t,center=centre_pixels(p,t))
        d.beam_tilt=point(-t,1e-3)
        d.image_shift=point(-250.*p,1e-9)
        proj,tau=calibrate(m,(.235,.59,.295),near_axis=True)
        center=centre_pixels(proj,tau)
        ok=bool(np.linalg.norm(tau)<.1 and np.linalg.norm(center)<1.)
        record=dict(accepted=ok,initial_tilt_mrad=t.tolist(),initial_proj_mm=p.tolist(),
                    measured_tilt_mrad=tau.tolist(),measured_center_px=center.tolist())
        (out/'optics.json').write_text(json.dumps(record,indent=2))
        observe('optics_checked',record=record)
        if not ok:
            raise ValueError('Initial alignment could not be verified')
        image=xy(d.image_shift)*1e9
        setting=xy(d.beam_tilt)*1e3
        log.update(verified=True,projector_shift_nm=image.tolist(),
                   tilt_setting_mrad=setting.tolist(),survey_tilt_mrad=tau.tolist())
        return dict(image=image,setting=setting,proj=proj,tau=tau,initial=t,profiles={})
    finally:
        survey(m)
        log['seconds']=time.monotonic()-start
        (out/'prealignment.json').write_text(json.dumps(log,indent=2))


def parallax_position(points,poses,ab,wide):
    """Interpolate a support-height bias using independent bracketing tilts."""
    if ab is None or len(points)<3 or any(p is None for p in poses):
        return None
    angles=np.asarray(poses)
    if (not np.isfinite(angles).all() or not np.isfinite(points).all()
            or not np.isfinite([ab,wide]).all() or len(np.unique(angles[:,0].round(3)))<3
            or np.ptp(angles[:,1])>.001 or np.ptp(angles[:,0])<np.radians(6.)
            or not angles[:,0].min()<ab[0]<angles[:,0].max()
            or np.ptp(points[:,0])>1.5):
        return None
    # Untilted y contains a height-dependent tan(alpha) term. A genuine
    # parallax trend must explain every measured position at fixed beta.
    design=np.column_stack([np.ones(len(angles)),np.tan(angles[:,0])-np.tan(ab[0])])
    fit=np.linalg.lstsq(design,points[:,1],rcond=None)[0]
    centre=np.array([np.median(points[:,0]),fit[0]])
    if (abs(fit[1])>60. or np.max(abs(design@fit-points[:,1]))>.75
            or np.linalg.norm(centre-wide)>5. or np.max(np.linalg.norm(points-centre,axis=1))>8.):
        return None
    return centre


def corroborate(anchors,view,px,angle,offset,wide_position=None,poses=None,ab=None):
    """Use independently verified views when contrast at the first tilt fades."""
    votes=[]
    measured=[]
    for i,(image,pos) in enumerate(anchors):
        field=field_registration(image,view,px,angle,pos,offset)
        if not field or field['score']<.22:
            continue
        patch,score=register_final(image,view,px,angle,pos)
        centre=np.asarray(field['centre_nm'])
        if patch is None or score<.16 or np.linalg.norm(patch-centre)>max(2.,2*px):
            continue
        votes.append((centre,field['score']))
        measured.append(None if poses is None else poses[i])
    if len(votes)<2:
        return None
    points=np.asarray([v[0] for v in votes])
    if np.linalg.norm(points[:,None]-points[None,:],axis=2).max()>max(3.,2*px):
        # If the original image loses contrast, require an independently
        # measured wide position and account for systematic parallax first.
        wide=np.asarray(wide_position)
        if (px>1. or wide.shape!=(2,) or len(votes)<3 or not np.isfinite(wide).all()):
            raise TargetLost('Previously verified fields disagree')
        corrected=parallax_position(points,measured,ab,wide)
        if corrected is not None:
            return dict(centre_nm=corrected,score=min(v[1] for v in votes),parallax=True)
        if not np.max(np.linalg.norm(points-wide,axis=1))<=2.5:
            raise TargetLost('Previously verified fields disagree')
        points=np.vstack([points,wide])
    return dict(centre_nm=np.median(points,axis=0),score=min(v[1] for v in votes))


def arrival_consensus(before,view,px,angle,offset,anchors,wide_position):
    """Resolve a weak local match only after wide-field centring at this tilt."""
    if wide_position is None or len(anchors)<3 or px>1.:
        return None
    wide=np.asarray(wide_position)
    if wide.shape!=(2,) or not np.isfinite(wide).all() or np.linalg.norm(wide)>8.:
        return None
    return reciprocal_consensus(before,view,px,angle,offset,anchors,wide,8.,5.)


def reciprocal_consensus(before,view,px,angle,offset,anchors,expected,limit,central_limit,
                         *,minimum=.55,spread=8.,min_anchors=3):
    """Corroborate a position from the original and recent direct registrations."""
    if len(anchors)<min_anchors:
        return None
    # All patches must independently match in both directions. A narrow
    # crop can have competing peaks when the particle contrast changes.
    votes=[]
    scores=[]
    for image,point in [(before,offset),*anchors[-3:]]:
        pos,score=register_final(image,view,px,angle,point)
        if pos is None or not score>=minimum or not np.linalg.norm(pos-expected)<=limit:
            return None
        reverse,confidence=register_final(view,image,px,angle,pos)
        if reverse is None or not confidence>=minimum or not np.linalg.norm(reverse-point)<=1.5:
            return None
        votes.append(pos)
        scores.extend([score,confidence])
    points=np.array(votes)
    if (np.linalg.norm(points[:,None]-points[None,:],axis=2).max()>spread
            or np.median(scores)<.55):
        return None
    centre=np.median(points,axis=0)
    if np.linalg.norm(centre-expected)>central_limit:
        return None
    return dict(centre_nm=centre,score=min(scores))


def recent_field(before,view,px,angle,offset,anchors):
    """Check drift using the original and three direct registrations."""
    if len(anchors)<3:
        return None
    recent=anchors[-1][1]
    if px<=1.:
        # At a rocking zero the contrast of a small grain can disappear.
        # Accept only a tight four-way match near the last direct observation.
        return reciprocal_consensus(before,view,px,angle,offset,anchors,recent,8.,5.,
                                    minimum=.65,spread=4.)
    result=reciprocal_consensus(before,view,px,angle,offset,anchors,recent,12.,10.)
    if result is None and px>5.:
        # Binning weakens the original correlation. Demand sub-half-pixel
        # agreement of all positions, including the original, in both directions.
        result=reciprocal_consensus(before,view,px,angle,offset,anchors,recent,10.,9.,
                                    minimum=.50,spread=2.5)
    return result


def phase_patch(before,view,px,angle,offset,anchor):
    """Confirm a compact object on a long support edge in two independent views."""
    if not 0.<px<=1. or before.shape!=view.shape:
        return None
    axes=matrix(angle)@np.diag([px,-px])
    def band(frame):
        frame=frame.astype('float32')
        return cv2.GaussianBlur(frame,(0,0),1.)-cv2.GaussianBlur(frame,(0,0),6.)
    votes=[]
    scores=[]
    for frame,pos in [(before,offset),anchor]:
        centre,q=register_final(frame,view,px,angle,pos)
        if centre is None or not q>=.55:
            return None
        old,rev=register_final(view,frame,px,angle,centre)
        if old is None or not rev>=.55 or not np.linalg.norm(old-pos)<=1.:
            return None
        # Taper around the particle. A support strand can run across the
        # entire field and move differently from the particle on top of it.
        a,b=band(frame),band(view)
        qualities=[]
        for size in (3*len(view)//8,len(view)//2):
            lo=(len(view)-size)//2
            crop=np.s_[lo:lo+size,lo:lo+size]
            window=cv2.createHanningWindow((size,size),cv2.CV_32F)
            shift,quality=cv2.phaseCorrelate(a[crop].copy(),b[crop].copy(),window)
            phase=pos+axes@shift
            if not quality>=.2 or not np.linalg.norm(phase-centre)<=1.5:
                return None
            votes.append(phase)
            qualities.append(quality)
        if max(qualities)<.25:
            return None
        votes.append(centre)
        scores.extend([q,rev])
    points=np.asarray(votes)
    mid=np.median(points,axis=0)
    if (np.linalg.norm(points[:,None]-points,axis=2).max()>2.
            or np.linalg.norm(mid-anchor[1])>12.):
        return None
    return dict(centre_nm=mid,score=min(scores))


def outline_consensus(view,px,angle,anchors,wide_position):
    """Check the same edges in at least two verified views and at beta arrival."""
    if wide_position is None or len(anchors)<2 or px>1.:
        return None
    wide=np.asarray(wide_position)
    if wide.shape!=(2,) or not np.linalg.norm(wide)<=8.:
        return None
    centres=[]
    for frame,pos in anchors:
        fit=outline_registration(frame,view,px,angle,pos,wide)
        if fit is None:
            continue
        centre=np.asarray(fit['centre_nm'])
        if (not np.linalg.norm(centre-wide)<=5. or
                not np.linalg.norm(fit['reference_nm']-pos)<=4.):
            return None
        centres.append(centre)
    if len(centres)<2 or np.max(np.ptp(centres,axis=0))>2.:
        return None
    return dict(centre_nm=np.median(centres,axis=0))


def verify_compact(before,view,px,angle,offset,anchors=(),wide_position=None):
    """Check a weak compact field using its particle crop or a closed boundary."""
    patch,score=register_final(before,view,px,angle,offset)
    if patch is None or not score>=.55 or not np.linalg.norm(patch-offset)<=25.:
        return None
    reverse,quality=register_final(view,before,px,angle,patch)
    if reverse is None or not quality>=.55 or not np.linalg.norm(reverse-offset)<=1.5:
        return None
    # An extended edge can dominate the broad patch. Confirm the particle
    # in both directions at a smaller scale or match its closed outline.
    tight=compact_registration(before,view,px,angle,offset,patch)
    if tight is not None:
        # Gate the actual probe coordinates. The support-dominated patch
        # is a proposal and must already agree with this crop within 1.5 nm.
        if wide_position is not None and not np.linalg.norm(tight['centre_nm']-wide_position)<=5.:
            return None
        return dict(tight,method='compact_patch')
    if wide_position is not None and not np.linalg.norm(patch-wide_position)<=5.:
        return None
    outline=outline_registration(before,view,px,angle,offset,patch)
    if outline is None:
        return None
    ref=np.asarray(outline['reference_nm'])
    centre=np.asarray(outline['centre_nm'])
    if (not np.linalg.norm(ref-offset)<=3. or not np.linalg.norm(centre-patch)<=3.
            or not np.linalg.norm((centre-ref)-(patch-offset))<=2.5):
        return None
    if anchors or wide_position is not None:
        # After tilting, require the original outline and agreement of
        # the reciprocal shifts from at least one other measured pose.
        return reciprocal_consensus(before,view,px,angle,offset,anchors,patch,2.,2.,
                                    spread=2.,min_anchors=1)
    return dict(centre_nm=patch,score=min(score,quality))


def compact_consensus(before,view,px,angle,offset,anchors,poses,wide_position):
    """Resolve a small drift between wide and tight views using three direct references."""
    if (not 0.<px<=1. or wide_position is None or len(anchors)<2 or poses is None
            or len(poses)!=len(anchors) or any(p is None for p in poses[-2:])):
        return None
    wide=np.asarray(wide_position)
    baseline=np.asarray(poses[-2:])
    if (wide.shape!=(2,) or not np.linalg.norm(wide)<=7. or baseline.shape!=(2,2)
            or not np.linalg.norm(baseline[0]-baseline[1])>=np.deg2rad(1.)):
        return None
    # The wide view measures motion from its own first image. The original
    # high-magnification reference may have drifted before that first image.
    # All three references must match at two scales in both directions.
    votes=[]
    for frame,pos in [(before,offset),*anchors[-2:]]:
        fit=verify_compact(frame,view,px,angle,pos)
        if (not fit or fit.get('method')!='compact_patch' or not fit['score']>=.75
                or not np.linalg.norm(fit['centre_nm']-wide)<=8.):
            return None
        votes.append(fit)
    points=np.array([v['centre_nm'] for v in votes])
    if np.max(np.linalg.norm(points[:,None]-points[None,:],axis=2))>2.:
        return None
    return dict(centre_nm=np.median(points,axis=0),score=min(v['score'] for v in votes))


def confirmed_arrival(before,view,px,angle,offset,field,patch,score,anchors,wide_position):
    """Resolve an ambiguous crop only if independent observations support the field."""
    if not 0.<px<=1. or wide_position is None or len(anchors)<2 or patch is None:
        return None
    pos=np.asarray(field['centre_nm'])
    wide=np.asarray(wide_position)
    if (wide.shape!=(2,) or not np.linalg.norm(wide)<=7.
            or not np.linalg.norm(pos-wide)<=3. or not np.linalg.norm(pos-patch)<=1.5
            or not field['score']>=.25 or not score>=.30):
        return None
    back,quality=register_final(view,before,px,angle,patch)
    if back is None or not quality>=.30 or not np.linalg.norm(back-offset)<=1.:
        return None
    # Require at least two direct references with agreeing global shifts
    # and patches. Do not use the wide estimate to resolve a second tie.
    support=corroborate(anchors,view,px,angle,offset)
    if support is None:
        return None
    prior=np.asarray(support['centre_nm'])
    if not np.linalg.norm(prior-pos)<=2. or not np.linalg.norm(prior-wide)<=3.:
        return None
    return dict(centre_nm=np.median([pos,prior,patch],axis=0),
                score=min(field['score'],support['score'],score,quality))


def locate(reference,after,ab,anchors=(),*,wide_position=None,poses=None):
    before,px,offset,mag,angle=reference
    if before.shape!=after.shape or not np.isfinite(after).all() or np.median(after)<=0:
        raise TargetLost('Unusable verification image')
    view=untilt_field(after,ab,angle,shear=True)
    # Require either reciprocal registration of the field or agreement
    # across multiple resolution scales on the original particle patch.
    field=field_registration(before,view,px,angle,offset,offset)
    local=local_registration(before,view,px,angle,offset,offset)
    tips=needle_relock(before,after,px,angle,ab,offset,offset,profile_view=view) if mag==NEEDLE_MAG else None
    if tips is not None:
        match,method=tips,'tips'
    elif local and field:
        mismatch=np.subtract(local['centre_nm'],field['centre_nm'])
        if np.linalg.norm(mismatch)>max(4.,3*px):
            # Particle relief can separate the central patch from the support
            # along alpha. Require a reciprocal match and a second crop.
            centre=np.array(local['centre_nm'])
            reverse=local_registration(view,before,px,angle,centre,offset)
            patch,score=register_final(before,view,px,angle,offset)
            # A few nm of parallax along alpha can be resolved differently
            # at different scales. Bound the uncertainty of the midpoint.
            close=np.linalg.norm(mismatch)<=8.5
            support=patch is not None and (np.linalg.norm(patch-centre)<=max(2.,2*px)
                    or (close and np.linalg.norm(patch-field['centre_nm'])<=max(2.,2*px)))
            if (abs(mismatch[0])>max(3.,3*px) or abs(mismatch[1])>3.+60.*abs(np.sin(ab[0]))
                    or reverse is None or min(local['score'],reverse['score'])<.22
                    or np.linalg.norm(reverse['centre_nm']-offset)>max(2.,2*px)
                    or not support or score<.18):
                match=confirmed_arrival(before,view,px,angle,offset,field,patch,score,
                                        anchors,wide_position) if close else None
                if match is None:
                    raise TargetLost('Particle and field registrations disagree')
                method='confirmed_arrival'
            elif close:
                match=dict(centre_nm=centre-.5*mismatch,score=min(local['score'],field['score']))
                method='reciprocal_midpoint'
            else:
                match,method=local,'reciprocal_local'
        else:
            match,method=local,'local+field'
    elif local or field:
        match,method=(local,'local') if local else (field,'field')
    else:
        match=corroborate(anchors,view,px,angle,offset,wide_position,poses,ab)
        method='parallax' if match and match.get('parallax') else 'prior_fields'
        if (match is None and px<=1. and (anchors or abs(ab[0])<1.e-5)):
            match=verify_compact(before,view,px,angle,offset,anchors,wide_position)
            if match is not None:
                method=match.get('method','outline_and_patch')
        if match is None and anchors:
            # At the first checkpoint only one verified secondary image
            # exists. Demand a strong reciprocal original patch as well.
            patch,score=register_final(before,view,px,angle,offset)
            if patch is not None and score>=.55:
                reverse,confidence=register_final(view,before,px,angle,patch)
                anchor,pos=anchors[-1]
                independent=local_registration(anchor,view,px,angle,pos,patch)
                if (reverse is not None and confidence>=.55
                        and np.linalg.norm(reverse-offset)<=max(1.5,px)
                        and independent and independent['score']>=.35):
                    if not np.linalg.norm(patch-independent['centre_nm'])<=max(2.,2*px):
                        raise TargetLost('Independent target positions disagree')
                    match=dict(centre_nm=patch,score=score)
                    method='reciprocal_patch'
        if match is None and wide_position is not None:
            match=arrival_consensus(before,view,px,angle,offset,anchors,wide_position)
            method='wide_consensus'
        if match is None and wide_position is not None:
            match=compact_consensus(before,view,px,angle,offset,anchors,poses,wide_position)
            method='compact_consensus'
        if match is None and anchors and wide_position is None:
            match=phase_patch(before,view,px,angle,offset,anchors[-1])
            method='phase_patch'
        if match is None and anchors:
            # Changing Bragg contrast can obscure the signed local patch.
            # The last verified frame can have weaker contrast than earlier
            # views. Require the original and at least one direct match, and
            # reject conflicting positions even if other views agree.
            first=contrast_envelope(before,view,px,angle,offset)
            if first is not None:
                votes=[first]
                for prior,pos in anchors:
                    fit=contrast_envelope(prior,view,px,angle,pos)
                    if fit is not None:
                        votes.append(fit)
                points=np.array([v['centre_nm'] for v in votes])
                if (len(votes)>=2 and np.linalg.norm(points[:,None]-points,axis=2).max()<3.
                        and (wide_position is None or
                             np.linalg.norm(points-wide_position,axis=1).max()<8.)):
                    match=dict(centre_nm=np.median(points,axis=0),
                               score=min(v['score'] for v in votes))
                    method='contrast_envelope'
        if match is None:
            match=outline_consensus(view,px,angle,anchors,wide_position)
            method='outline_consensus'
        if match is None:
            match=recent_field(before,view,px,angle,offset,anchors)
            method='recent_consensus'
            if (match is not None and wide_position is not None
                    and np.linalg.norm(match['centre_nm']-wide_position)>(5. if px<=1. else 12.)):
                raise TargetLost('Previous views disagree with the wide field')
        if match is None:
            raise WeakField('Original particle could not be registered')
    position=np.asarray(match['centre_nm'])
    if not np.isfinite(position).all():
        raise TargetLost('Motion exceeds the registration range')
    if np.linalg.norm(position-offset)>45.:
        # A wide survey can start 32 nm to one side of centre. After XY
        # centring, cumulative motion may exceed the original capture range
        # even if the last incremental displacement is small.
        if (px<=1. or len(anchors)<3 or np.linalg.norm(position)>30.
                or np.linalg.norm(position-offset)>60.):
            raise TargetLost('Motion exceeds the registration range')
        recent=match if method=='recent_consensus' else recent_field(
            before,view,px,angle,offset,anchors)
        if (recent is None or np.linalg.norm(recent['centre_nm']-position)>3.
                or (wide_position is not None and np.linalg.norm(position-wide_position)>12.)):
            raise TargetLost('Unconfirmed displacement beyond the first field')
        position,match,method=recent['centre_nm'],recent,'recent_consensus'
    return position,method,match.get('score')


def match_field(reference,image,scale,ab,anchors,wide_position):
    """Compare like sampling only, with an extra crop check on binned images."""
    before,px,offset,mag,angle=reference
    n=len(image)
    if not np.isclose(n*scale,len(before)*px):
        raise TargetLost('Verification changed the survey field')
    def resized(frame):
        if len(frame)==n:
            return frame
        return cv2.resize(frame.astype(np.float32),(n,n),interpolation=cv2.INTER_AREA)
    keep=[item for item in anchors if len(item[0])>=n]
    comparable=[(resized(item[0]),item[1]) for item in keep]
    poses=[item[2] if len(item)>2 else None for item in keep]
    if len(before)==n:
        return locate(reference,image,ab,comparable,wide_position=wide_position,poses=poses)
    if mag!=17500 or len(before)!=1024 or n!=512:
        raise TargetLost('Unexpected verification sampling')
    reduced=resized(before)
    ref=(reduced,scale,offset,mag,angle)
    pos,method,score=locate(ref,image,ab,comparable,wide_position=wide_position)
    view=untilt_field(image,ab,angle,shear=True)
    patch,quality=register_final(reduced,view,scale,angle,offset)
    if (patch is None or score is None or not score>=.45 or not quality>=.4
            or not np.linalg.norm(patch-pos)<=3.):
        raise TargetLost('Weak binned particle check')
    return pos,method,score


class ProbeLock:
    def __init__(self,m,out,reference,df,radius,optics):
        self.m,self.out,self.reference,self.df=m,out,reference,df
        self.optics,self.radius=optics,radius
        self.history=[]
        self.anchors=[]
        self.follow=False
        self.recovered=None
        self.xy_move=None
        self.folder=out/'probe'
        self.folder.mkdir()

    def angle(self):
        p=self.m.specimen.stage.position
        return np.array([p.a,p.b])

    def prepare(self):
        # Stage Z has changed since optical alignment. Re-find the footprint
        # under the new illumination before saving the narrow-beam settings.
        o=self.m.optics
        steer(o.deflectors,'image_shift',np.zeros(2))
        profile=calibrate_hole(self.m,self.out,self.optics['profiles'],50)
        change(o,'spot_size_index',5)
        steer(o.deflectors,'beam_shift',np.array(profile['beam_nm'])*1.e-9)
        r=condense(self.m,self.radius,compact=True,calibrated=True)
        self.beam=xy(o.deflectors.beam_shift)
        self.stig=xy(o.stigmators.condenser_stigmator)
        self.intensity=o.intensity
        self.verify('before_survey')
        return r

    def _field(self,name,sequence,ab,record,wide_position=None):
        before,px,_,mag,_=self.reference
        preview=self.follow and mag==17500 and len(before)==1024
        for size in ([512,1024] if preview else [len(before)]):
            image,scale,info=acquire(self.m,size,series=sequence)
            measured_at=time.monotonic()
            if image.shape!=(size,size) or not np.isclose(size*scale,len(before)*px):
                raise TargetLost('Verification changed the survey scale')
            try:
                match=match_field(self.reference,image,scale,ab,self.anchors,wide_position)
            except TargetLost as exc:
                if size==len(before):
                    np.save(self.folder/f'{name}.npy',image)
                    raise
                record.setdefault('previews',[]).append(dict(reason=str(exc),camera=info))
                np.save(self.folder/f'{name}-preview.npy',image)
                # The changed frame size requires a fresh Flucam preflight.
                continue
            np.save(self.folder/f'{name}.npy',image)
            record['size']=size
            return image,measured_at,info,match

    def _arrival(self,frame,ab,record,index):
        before,px,_,mag,_=self.reference
        if (frame is None or not frame.current(self.m,mag)
                or not np.isclose(len(before)*px,len(frame.image)*frame.scale)):
            return None
        # The wide estimate and the verification now share an exposure. Do
        # not count them as independent votes. Require a direct registration
        # against the original survey or take a separate verification image.
        try:
            match=match_field(self.reference,frame.image,frame.scale,ab,[],None)
        except TargetLost:
            return None
        _,method,score=match
        if method!='tips' and (method not in ('local+field','field','local')
                               or not (score or 0.)>=.45):
            return None
        np.save(self.folder/f'field-{index}.npy',frame.image)
        record.update(size=len(frame.image),tracking_image=frame.source)
        return frame.image,frame.measured_at,frame.info,match

    def verify(self,reason,*,wide_position=None,arrival=None):
        m,o=self.m,self.m.optics
        before,px,offset,mag,angle=self.reference
        ab=self.angle()
        record=dict(reason=reason,tilt_deg=np.degrees(ab).tolist(),accepted=False,
                    reference_nm=offset.tolist())
        self.history.append(record)
        index=len(self.history)
        try:
            observe('target_check',reason=reason)
            survey(m,self.optics['profiles'][150],intensity=.65 if mag<46000 else .62,
                   focus=self.df*1e-9,mag=mag)
            # No reuse of a preflight after a change of illumination.
            sequence=SearchSeries() if self.follow else None
            if wide_position is not None:
                if reason!='beta_arrival' or not self.follow:
                    raise TargetLost('Unexpected wide-field confirmation')
                record['wide_position_nm']=np.asarray(wide_position).tolist()
            if arrival is not None and (reason!='beta_arrival' or not self.follow):
                raise TargetLost('Unexpected arrival exposure')
            checked=self._arrival(arrival,ab,record,index)
            if checked is None:
                checked=self._field(f'field-{index}',sequence,ab,record,wide_position)
            a,measured_at,info,(pos,method,score)=checked
            # Keep the original template within its search radius even when
            # the optics are slow and a long alpha series accumulates drift.
            if self.follow and reason in ('alpha_interval','alpha_recovery','signal_loss') and (
                    np.linalg.norm(pos-offset)>17. or np.linalg.norm(pos)>30.):
                stage=m.specimen.stage
                previous=stage.position
                aim=offset*.4
                step=(pos-aim)/.85
                move_nm(m,*np.where(abs(step)>4.,step,0.))
                current=stage.position
                delta=1.e9*np.array([current.x-previous.x,current.y-previous.y])
                remember_xy(self,delta)
                predicted=pos-.85*delta
                record.update(before_xy_nm=pos.tolist(),xy_readback_nm=delta.tolist())
                a,measured_at,info,(pos,method,score)=self._field(
                    f'field-{index}-xy',sequence,ab,record)
                if np.linalg.norm(pos-predicted)>max(12.,.3*np.linalg.norm(delta)):
                    raise TargetLost('Inconsistent target after XY correction')
            record.update(method=method,score=score,position_nm=pos.tolist(),camera=info,
                          displacement_nm=(pos-offset).tolist())
            observe('target_found',image=a,position=pos,drift=pos-offset,method=method,
                    tracking_image=record.get('tracking_image'))
            fresh_screen(m,hold=True)
            o.focusing.tem.defocus=0.
            o.spot_size_index=5
            select_c2(m,50,self.optics['profiles'][50])
            o.intensity=self.intensity
            if not np.allclose(xy(o.stigmators.condenser_stigmator),self.stig,atol=1.e-6):
                raise TargetLost('Unexpected shared condenser stigmation change')
            set_mag(m,190000)
            # Compare the disc and the re-identified particle in the same
            # specimen coordinates, before applying the projector correction.
            d=o.deflectors
            target=pos+self.df*.001*self.optics['tau']
            d.beam_shift=point(self.beam+target*1e-9)
            blanker(m).unblank()
            for i in range(2):
                im,unit=flu(m,.15,512)
                try:
                    center,r,ast,edge=footprint(im,unit,self.radius)
                except TargetLost:
                    np.save(self.folder/f'footprint-{index}-{i}.npy',im)
                    raise
                record.setdefault('contours',[]).append(edge)
                delta=target-center
                error=float(np.linalg.norm(delta))
                record.setdefault('footprints',[]).append(
                    dict(centre_nm=center.tolist(),radius_nm=r,astig_nm=ast.tolist(),
                         target_nm=target.tolist(),error_nm=error))
                if edge!='standard' or error>=1.5:
                    np.save(self.folder/f'footprint-{index}-{i}.npy',im)
                if not np.isfinite(error):
                    raise TargetLost('Cannot verify the illumination centre')
                observe('footprint',image=im,error=error,radius=r)
                if error<1.5:
                    break
                if i==0:
                    d.beam_shift=point(xy(d.beam_shift)+delta*1e-9)
            if error>=1.5:
                raise TargetLost('Beam missed the registered position')
            image=self.optics['image']
            d.image_shift=point(image*1e-9)
            d.beam_shift=point(xy(d.beam_shift)+.209e-9*matrix(84.2129-120.3)@image)
            o.projector_mode=DIFF
            for v in (.295,.235,.295):
                cl=length(m,v)
                check,_=flu(m,.025,512)
                np.save(self.folder/f'direct-{index}-{len(record.get("readings",[]))}.npy',check)
                attempt=dict(cl=cl,peak=float(check.max()),mean=float(check.mean()))
                record.setdefault('readings',[]).append(attempt)
                try:
                    origin=direct_spot(check,cl,near_axis=True)
                except ValueError:
                    observe('direct_weak',image=check,cl=cl)
                    if len(record['readings'])==3:
                        raise
                    continue
                observe('length',image=check,cl=cl,center=origin)
                difference=np.linalg.norm(origin-self.optics['proj']/cl-self.optics['tau'])*512*cl/20
                if np.isclose(cl,.295):
                    break
            if not np.isfinite(difference) or difference>1. or np.linalg.norm(self.angle()-ab)>1e-6:
                raise TargetLost('Diffraction origin or stage changed during verification')
            record.update(accepted=True,radius_nm=r,footprint_error_nm=error,
                          direct_change_px=float(difference))
            # Never propagate an indirect match into the template bank.
            if method not in ('prior_fields','parallax','reciprocal_patch','wide_consensus','compact_consensus',
                               'confirmed_arrival',
                               'contrast_envelope','recent_consensus','phase_patch','outline_consensus'):
                self.anchors.append((untilt_field(a,ab,angle,shear=True),pos.copy(),ab.copy()))
                self.anchors=self.anchors[-5:]
            if reason in ('signal_loss','beta_arrival','final_identity'):
                self.recovered=(measured_at,(pos-offset).tolist())
            observe('target_verified',error=error,change=difference)
        except Exception as exc:
            record['failure']=str(exc)
            raise
        finally:
            (self.folder/'checks.json').write_text(json.dumps(self.history,indent=2,default=float))
