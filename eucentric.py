"""Signed tilt-walk measurement on the Titan 3217 Twin (46 kx)."""
import json
import math
from pathlib import Path

import cv2
import numpy as np
from autoscript_tem_microscope_client.structures import StagePosition

from microscope import (acquire, move_nm, set_mag, observe, HeightSeries,
                        InsufficientField, leave_dark_field)


# Direction of positive stage Y in the image (right, down) from the 46 kx
# calibration. The XY drive scale is NOT part of the geometric tilt walk.
ALPHA_DIRECTION = np.array([-0.994, 0.109])
ALPHA_DIRECTION /= np.linalg.norm(ALPHA_DIRECTION)
SURVEY_DEFOCUS = -16e-6


class RegistrationError(ValueError):
    """Tilt pair lacks enough common features to drive a Z move."""


def _features(image):
    a = np.asarray(image, np.float32)
    # Keep particle edges and lacey carbon, suppress illumination and shot noise.
    band = cv2.GaussianBlur(a, (0, 0), 0.7) - cv2.GaussianBlur(a, (0, 0), 7)
    y, x = np.ogrid[:len(a), :len(a)]
    c = (len(a)-1)/2
    band[np.hypot(x-c, y-c) > 0.47*len(a)] = 0
    return band


def _subpixel(left, centre, right):
    curvature = float(left) + float(right) - 2*float(centre)
    return 0.5*(float(left)-float(right))/curvature if curvature < -1e-8 else 0.


def _height_weight(peak, gradient):
    """Relative precision along the height-sensitive direction of the peak."""
    # A long needle can give a sharp maximum across its edge but a very
    # broad one along it. Project the inverse peak curvature onto dZ/dshift.
    p = np.asarray(peak, float)
    xx = 2*p[1, 1] - p[1, 0] - p[1, 2]
    yy = 2*p[1, 1] - p[0, 1] - p[2, 1]
    xy = (p[2, 0] + p[0, 2] - p[2, 2] - p[0, 0])/4
    if xx <= 0 or xx*yy <= xy*xy:
        return 0.
    return float(1 / (gradient @ np.linalg.solve([[xx, xy], [xy, yy]], gradient)))


def diagonal_measurement(a, b, peak, shift):
    """Keep both dimensions of a correlation peak, including its long axis."""
    from lens_drift import phase_motion
    from scipy.fft import rfft2
    n=len(a)
    p=np.asarray(peak,float)
    xx=2*p[1,1]-p[1,0]-p[1,2]
    yy=2*p[1,1]-p[0,1]-p[2,1]
    xy=(p[0,2]+p[2,0]-p[0,0]-p[2,2])/4
    eig,vec=np.linalg.eigh([[xx,xy],[xy,yy]])
    if eig[1]<=1e-5:
        return None
    precision=(vec*np.maximum(eig,.01*eig[1]))@vec.T
    # Align to the nearest pixel first. Use the same tapered common area
    # in both images so a hole or the boundary cannot supply a phase ramp.
    x,y=np.rint(shift).astype(int)
    t=np.arange(n)-(n-1)/2
    w=np.clip((.47-np.hypot(t[:,None],t)/n)/.08,0,1)
    w=np.sin(w*np.pi/2).astype(np.float32)**2
    w*=np.roll(w,(-y,-x),axis=(0,1))
    g=rfft2(a*w)
    f=rfft2(np.roll(b,(-y,-x),axis=(0,1))*w)
    sub=phase_motion(f*np.conj(g),n,limit=.23,percentile=75,cap=20.,
                     initial=shift-[x,y])
    if sub is not None and sub[1]>.35 and np.linalg.norm(sub[0])<1.2:
        shift=sub[0]+[x,y]
    return dict(shift_px=shift.tolist(),precision=precision.tolist(),
                coherence=None if sub is None else sub[1])


def joint_height(fine, verify):
    """Solve both crossed tilt pairs for holder Z and feature relief.

    At fixed stage XY, changing holder Z moves both components of the
    projection in concert. A feature above the reference plane contributes
    with opposite signs. Account for the Z change between the two pairs.
    """
    if (not fine.get('diagonal') or not verify.get('diagonal') or
            not np.allclose(fine['after']['xy_m'],verify['before']['xy_m'],atol=1e-10)):
        return None
    v=ALPHA_DIRECTION
    u=np.array([-v[1],v[0]])
    def jac(frame):
        a,b=frame['alpha_rad'],frame['beta_rad']
        ca,sa,cb,sb=np.cos(a),np.sin(a),np.cos(b),np.sin(b)
        return np.column_stack([v*ca*sa+u*(cb+sa**2)*sb,v*sa-u*ca*sb])/frame['px_nm']

    z=verify['after']['z_m']
    normal,rhs=np.zeros((2,2)),np.zeros(2)
    # Verification follows the large Z correction and typically sees
    # less displacement, less defocus change and a larger common area.
    for pair,w in ((fine,1.),(verify,2.)):
        diag=pair['diagonal']
        j=jac(pair['after'])-jac(pair['before'])
        delta=(pair['after']['z_m']-z)*1e9
        measured=diag['shift_px']-j[:,0]*delta
        weight=w*np.array(diag['precision'])
        normal+=j.T@weight@j
        rhs+=j.T@weight@measured
    cond=np.linalg.cond(normal)
    if not np.isfinite(cond) or cond>80:
        return None
    remaining,relief=np.linalg.solve(normal,rhs)
    if not np.isfinite([remaining,relief]).all() or abs(remaining)>80 or abs(relief)>90:
        return None
    return dict(remaining_nm=float(remaining),relief_nm=float(relief),condition=float(cond))


def measure(before, after, px_nm, alpha0, alpha1, beta0=None, beta1=None, *, joint=False):
    """Estimate signed Z error from equal-scale frames and *read-back* radians."""
    lever = math.sin(alpha1) - math.sin(alpha0)
    if not math.isfinite(lever) or abs(lever) < 0.002:
        raise ValueError("Insufficient alpha motion")
    if (before.shape != after.shape or before.ndim != 2 or before.shape[0] != before.shape[1]
            or not math.isfinite(px_nm) or px_nm <= 0):
        raise ValueError("Invalid tilt pair")
    a, b = _features(before), _features(after)
    # A central patch can lie entirely inside a hole. Register the whole disc.
    pad = len(a)//3
    corr = cv2.matchTemplate(np.pad(b, pad), a, cv2.TM_CCORR_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(corr)
    # A long, nearly parallel edge can have a ridge of equally good
    # matches. Only a narrow band around the measured alpha direction
    # represents possible height motion at this magnification.
    constrained=False
    if joint and beta0 is None:
        vx,vy=ALPHA_DIRECTION
        transverse=abs(vx*(y-pad)-vy*(x-pad))
        if transverse>1.4:
            dy,dx=np.ogrid[-pad:pad+1,-pad:pad+1]
            allowed=np.uint8(abs(vx*dy-vy*dx)<=1.)
            _,best,_,(u,v)=cv2.minMaxLoc(corr,mask=allowed)
            if not np.isfinite(best) or best<max(.10,.85*score):
                raise RegistrationError(f'Off-axis motion ({transverse:.2f} px)')
            x,y,score=u,v,best
            constrained=True
    if not math.isfinite(score) or max(abs(x-pad), abs(y-pad)) >= pad:
        raise RegistrationError(f"Unreliable tilt registration ({score:.3f})")
    if score < .22:
        # A sparse field can have a single unambiguous peak far above noise
        # despite low normalized correlation. Reject competing translations.
        sidelobes = corr.copy()
        sidelobes[max(0,y-10):y+11,max(0,x-10):x+11] = 0
        if (score < .035 or score < 10*float(sidelobes.std())
                or score < 2*float(sidelobes.max())):
            raise RegistrationError(f"Unreliable tilt registration ({score:.3f})")
    sub = np.array([_subpixel(*corr[y, x-1:x+2]),_subpixel(*corr[y-1:y+2, x])])
    shift = np.array([x-pad,y-pad])+np.clip(sub,-.5,.5)
    along = float(shift @ ALPHA_DIRECTION)
    off = float(np.linalg.norm(shift - along*ALPHA_DIRECTION))
    if beta0 is not None:
        # At opposing diagonal stage tilts the height of a particle above
        # the support shifts its alpha and beta estimates in opposite directions.
        beta_lever = math.sin(beta1)-math.sin(beta0)
        if not math.isfinite(beta_lever) or abs(beta_lever) < .002:
            raise ValueError("Insufficient beta motion")
        beta_direction = np.array([-ALPHA_DIRECTION[1], ALPHA_DIRECTION[0]])
        height_b = float(shift @ beta_direction)*px_nm/beta_lever
        height_a = along*px_nm/lever
        if abs(height_a-height_b) > 100 + .05*abs(height_a):
            raise RegistrationError("Inconsistent alpha and beta walks")
        gradient = .5*px_nm*(ALPHA_DIRECTION/lever + beta_direction/beta_lever)
        weight = _height_weight(corr[y-1:y+2, x-1:x+2], gradient)
        pair=dict(height_nm=(height_a+height_b)/2, height_weight=weight, alpha_nm=height_a,
                  beta_nm=height_b, shift_px=shift.tolist(), correlation=score)
        if joint:
            pair['diagonal']=diagonal_measurement(a,b,corr[y-1:y+2,x-1:x+2],shift)
        return pair
    if off > 2.5 + abs(along)*0.04:
        raise RegistrationError(f"Off-axis motion ({off:.2f} px)")
    result=dict(height_nm=along*px_nm/lever, shift_px=shift.tolist(), correlation=score,
                transverse_px=off, delta_sin=lever, constrained=constrained,
                height_weight=_height_weight(corr[y-1:y+2,x-1:x+2],px_nm*ALPHA_DIRECTION/lever))
    if joint:
        competitors=corr.copy()
        competitors[max(0,y-10):y+11,max(0,x-10):x+11]=0
        result['runner_up']=float(competitors.max())
    return result


def reliable_coarse(pair):
    """Skip the short recheck only for an unambiguous, on-axis match."""
    if pair.get('constrained') or pair.get('error'):
        return False
    score=pair['correlation']
    if score>.65:
        return True
    # Large shifts reduce the overlap even for a unique peak. Retain the
    # check near the search boundary and for barely resolved displacements.
    shift=np.abs(pair.get('shift_px',[0.,0.]))
    return bool(score>=.50 and 12.<=shift.max()<150. and
                pair.get('runner_up',1.)<.55*score and
                pair.get('transverse_px',np.inf)<1.0)


def _return_alpha(stage, alpha):
    # Reversing can leave up to 0.08 degrees of backlash on the first move.
    for _ in range(2):
        if abs(stage.position.a-alpha) < 1e-6:
            return
        stage.absolute_move(StagePosition(a=alpha))
    if abs(stage.position.a-alpha) >= 1e-6:
        raise RuntimeError("Alpha did not return to the starting tilt")


def screen_height_frame(m):
    """Measure specimen texture directly on the inserted screen, without BM-Ceta."""
    from nanobeam import flu
    m.detectors.screen.insert()
    current=m.detectors.screen.measure_current()
    if not math.isfinite(current) or current<=0:
        raise ValueError('Invalid survey current')
    seconds=min(.5, max(.05, 2.2e-10/current))
    frame,px=flu(m,seconds,512)
    y,x=np.ogrid[:len(frame),:len(frame)]
    c=(len(frame)-1)/2
    disc=(x-c)**2+(y-c)**2 < (.485*len(frame))**2
    inside=frame[disc]
    median=float(np.median(inside))
    if not np.isfinite(inside).all() or median<12 or inside.max()>=65535:
        raise RegistrationError('Screen intensity outside usable range')
    # Keep the stationary circular screen edge out of the displacement fit.
    frame[~disc]=median
    frame=cv2.GaussianBlur(frame,(0,0),1.0)
    return frame,px,dict(detector='Flucam',screen_s=seconds,current_A=current)


def adjust(m, out_dir, *, precise=False,screen_first=False,joint=False,enter_search=False,
           alpha_only=True):
    """Set the alpha eucentric height. The crossed-axis path is for baseline comparisons."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stage = m.specimen.stage
    initial = stage.position
    fixed_beta = initial.b if precise and alpha_only else None
    set_mag(m, 46000)
    m.optics.spot_size_index = 1
    m.optics.intensity = 0.62
    focus = m.optics.focusing.tem
    old_focus = focus.defocus
    trace = []
    use_screen=screen_first
    series=HeightSeries()
    fine_pair = None
    repeated = False
    complete = False

    def take(m):
        if use_screen:
            return screen_height_frame(m)
        return acquire(m,series=series)

    def capture(label):
        image, px, camera = take(m)
        # A fixed illumination rim can dominate the correlation. Enlarge the
        # beam before a pair, then keep its settings fixed for both frames.
        if (precise and label.endswith('_before') and m.optics.intensity < .69
                and np.mean(image < .4*np.percentile(image,75)) > .10):
            observe("expand")
            m.optics.intensity=.70
            image, px, camera = take(m)
        pos = stage.position
        if fixed_beta is not None and abs(pos.b - fixed_beta) > 1.e-6:
            raise RuntimeError("Beta changed during alpha height measurement")
        observe("height_frame", label=label, image=image, position=pos,
                detector=camera.get('detector','BM-Ceta'),camera=camera)
        np.save(out / (label+".npy"), image)
        return image, dict(name=label, px_nm=px, alpha_rad=pos.a,
                           beta_rad=pos.b if precise else None, z_m=pos.z,
                           xy_m=[pos.x, pos.y],
                           defocus_m=focus.defocus, camera=camera)

    def tilt_pair(label, angle):
        nonlocal use_screen
        start = stage.position.a
        wide = precise and label in ('fine','verify')
        diagonal = wide and not alpha_only
        if diagonal:
            from rocking import tilt
            sign = 1 if label == 'fine' else -1
            tilt(m, [-angle, -sign*angle], True)
        elif wide:
            # -5 to +5 degrees for the fine pair, then reverse for verification.
            start = -angle
            _return_alpha(stage, start)
        tries = (5 if precise else 2) + int(use_screen)
        for attempt in range(tries):
            name = label + ("_other_field" if repeated else "") + (f"_retry{attempt}" if attempt else "")
            pair = dict(step=label)
            if repeated:
                pair['other_field']=True
            trace.append(pair)
            try:
                a, first = capture(name+"_before")
                pair['before']=first
                if diagonal:
                    tilt(m, [angle, sign*angle], True)
                elif wide or label == 'verify':
                    _return_alpha(stage, angle)
                else:
                    stage.absolute_move(StagePosition(a=angle))
                b, second = capture(name+"_after")
                pair['after']=second
                if not math.isclose(first["px_nm"], second["px_nm"], rel_tol=1e-5):
                    raise ValueError("Magnification changed during tilt")
                beta = [first["beta_rad"], second["beta_rad"]] if diagonal else []
                pair.update(measure(a, b, first["px_nm"], first["alpha_rad"], second["alpha_rad"],
                                    *beta,joint=joint))
                if use_screen and pair['correlation']<.20:
                    raise RegistrationError('Weak screen registration')
                return pair
            except (RegistrationError,InsufficientField) as exc:
                pair["error"] = str(exc)
                observe("retry", reason=str(exc))
                dark=isinstance(exc,InsufficientField)
                if attempt == tries-1 or (dark and not joint):
                    raise
                # Large holes can fill the registration disc. Shift to an
                # overlapping field before acquiring a completely new pair.
                if diagonal:
                    tilt(m, [-angle, -sign*angle], True)
                else:
                    _return_alpha(stage, start)
                if dark:
                    # An opaque area invalidates the entire tilt pair.
                    # Do not reuse the first frame or its exposure plan.
                    pair['blocked_field']=True
                    leave_dark_field(m)
                elif use_screen:
                    use_screen=False
                    pair['fallback']='BM-Ceta'
                    observe('height_fallback')
                else:
                    move_nm(m, 0.55*len(a)*first["px_nm"], 0)

    # In a series the preceding run can leave the stage tens of microns
    # from zero. Keep the expected excursion inside one third of the field.
    probe = math.radians(0.48) * 45 / (45 + abs(initial.z)*1e6)
    fine = initial.a - math.copysign(math.radians(3), initial.a)
    if precise:
        fine = math.radians(5)
    try:
        steps=[('coarse', initial.a + probe, 50000 + abs(initial.z)*1e9)]
        if precise:
            steps.append(('check', initial.a - math.radians(1.3), 9500))
        steps.extend([('fine', fine, 2500), ('verify', -fine if precise else initial.a, 80)])
        while steps:
            label,angle,bound=steps.pop(0)
            if label=='check':
                skip=reliable_coarse(trace[-1]) if joint else trace[-1]['correlation']>.65
                trace[-1]['recheck_required']=not skip
                if skip:
                    continue
            focus.defocus = -initial.z if label == 'coarse' else SURVEY_DEFOCUS
            observe("pair", label=label, angle=angle)
            pair = tilt_pair(label, angle)
            height = pair["height_nm"]
            observe("estimate", pair=pair)
            print(f"{label}: Z error {height:+.1f} nm, correlation {pair['correlation']:.3f}", flush=True)
            if (joint and precise and label=='verify' and not repeated and
                    10.<abs(height)<=2500.):
                # The verification pair should agree after the fine move.
                # A long edge can give a high but ambiguous maximum. Get
                # both pairs on a different patch before trusting this Z.
                pair['discarded']='Inconsistent fine and verification walks'
                observe('retry', reason=pair['discarded'])
                repeated=True
                move_nm(m,.55*512*pair['before']['px_nm'],0.)
                steps=[('fine',fine,2500.),('verify',-fine,80.)]
                continue
            if not math.isfinite(height) or abs(height) > bound:
                raise ValueError(f"{label}: Z estimate exceeds {bound:.0f} nm")
            if label == 'fine':
                fine_pair = pair
            correction = height
            fit=joint_height(fine_pair,pair) if not alpha_only and joint and precise and label=='verify' else None
            if fit is not None:
                pair['joint']=fit
                correction=fit['remaining_nm']
            elif label == 'verify' and precise and not screen_first and abs(height) <= 10:
                # The fine correction has already been applied. Combine the
                # two independent estimates of the absolute eucentric Z.
                w1, w2 = fine_pair['height_weight'], pair['height_weight']
                if w1 + w2 > 0:
                    pair['verify_fraction'] = w2 / (w1 + w2)
                    previous = fine_pair['after']['z_m'] - fine_pair['height_nm'] * 1e-9
                    remaining = (pair['after']['z_m'] - previous)*1e9
                    correction = remaining + pair['verify_fraction']*(height - remaining)
            threshold = .1 if 'verify_fraction' in pair or fit is not None else 3.
            if label != 'verify' or (precise and abs(correction)>threshold):
                target = pair["after"]["z_m"] - correction*1e-9
                if abs(target) > 50e-6:
                    raise ValueError("Z outside the calibrated range")
                stage.absolute_move(StagePosition(z=target))
                pair["correction_nm"] = correction
                pair["new_z_m"] = stage.position.z
                observe("height_move", value=pair["new_z_m"], correction=correction,
                        fraction=pair.get("verify_fraction"),joint=fit)
        complete=True
        return dict(residual_nm=trace[-1]["height_nm"], z_m=stage.position.z,
                    preflights=series.checks,ceta_images=series.images,
                    trace=str(out/"height.json"))
    finally:
        try:
            if precise and complete and enter_search:
                # Let the search choose its own starting angle.
                pass
            elif precise and not alpha_only:
                from rocking import tilt
                tilt(m, [initial.a,initial.b], True)
            else:
                _return_alpha(stage, initial.a)
        finally:
            focus.defocus = old_focus
            (out/"height.json").write_text(json.dumps(trace, indent=2))
