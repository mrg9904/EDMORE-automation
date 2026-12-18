"""Calibrated image displacement and short-term drift from held-tilt images."""
import cv2
import numpy as np
from scipy.fft import rfft2, rfftfreq, fftfreq

# Dimensionless image displacement per half field. Measured with alternating
# approaches on the local 300 kV profile (measure_lens_shift.py).
MAG_GAIN = np.array([.00203, .00150])


def magnification_walk(reference_mag, half_field, final_mag):
    """Particle shift on going from the relock view to high magnification.

    Survey below 190 kx is approached from above after diffraction. At 190 kx
    the last condenser adjustment already approached the same step from below.
    """
    final_radius = {660000:44.77, 830000:35.51}.get(final_mag)
    if final_radius is None or reference_mag>190000:
        return np.zeros(2)
    direction = -1 if reference_mag < 190000 else 1
    return MAG_GAIN*(direction*half_field-final_radius)


def short_motion(before, after):
    """Local subpixel displacement from phase agreement at mid frequencies."""
    if (before.shape!=after.shape or before.ndim!=2 or before.shape[1]!=len(before)
            or len(before)<64):
        return None
    n=len(before)
    t=np.arange(n)-(n-1)/2
    # Keep endpoints and off-centre support texture. A crop containing
    # only a long parallel edge cannot constrain its tangential velocity.
    win=np.clip((.495-np.hypot(t[:,None],t)/n)/.10,0,1)
    win=np.sin(win*np.pi/2).astype('float32')**2
    def fft(frame):
        a=frame.astype('float32')
        if not np.isfinite(a).all():return None
        a-=cv2.GaussianBlur(a,(0,0),6.)
        return rfft2(a*win)
    g,f=fft(before),fft(after)
    if g is None or f is None:return None
    motion=phase_motion(f*np.conj(g),n,percentile=90,cap=100.)
    if motion is None:return None
    shift,coherence=motion
    if coherence<.68 or np.linalg.norm(shift)>1.6:return None
    return shift,coherence


def held_motion(before,after):
    """Measure drift from two images at the same tilt and survey scale."""
    if (before.shape!=after.shape or before.ndim!=2 or before.shape[0]!=before.shape[1]
            or len(before)<64 or not np.isfinite(before).all() or not np.isfinite(after).all()):
        return None
    n=len(before)
    win=cv2.createHanningWindow((n,n),cv2.CV_32F)
    def texture(frame):
        a=frame.astype('float32')
        return a-cv2.GaussianBlur(a,(0,0),6.)
    a,b=texture(before),texture(after)
    coarse,q=cv2.phaseCorrelate(a,b)
    initial,quality=cv2.phaseCorrelate(a.copy(),b.copy(),win)
    if (not min(q,quality)>.18 or not np.linalg.norm(np.subtract(coarse,initial))<.95
            or not np.linalg.norm(initial)<.055*n):
        return None
    # Remove the integral shift before measuring the residual phase. A
    # displacement of several pixels would wrap the high-frequency phase.
    integer=np.rint(initial).astype(int)
    aligned=np.roll(b,-integer[::-1],axis=(0,1))
    cross=rfft2(aligned*win)*np.conj(rfft2(a*win))
    fine=phase_motion(cross,n,percentile=90,cap=100.,initial=initial-integer)
    if fine is None:
        return None
    residual,coherence=fine
    shift=integer+residual
    if (not coherence>=.72 or not np.linalg.norm(shift-initial)<.85
            or not np.linalg.norm(shift-coarse)<.85):
        return None
    return shift,coherence


def phase_motion(cross, n, *, limit=.27, percentile=85, cap=12., initial=(0.,0.)):
    """Fit residual xy translation to phases of a windowed real cross spectrum."""
    y=fftfreq(n)[:,None]
    x=rfftfreq(n)[None,:]
    radius=np.hypot(x,y)
    # Use the energetic Fourier components. A drift below one pixel gives
    # less than half a turn of phase in this band.
    power=np.abs(cross)
    window=(radius>.03)&(radius<=limit)
    top=np.percentile(power[window],percentile)
    if not np.isfinite(top) or top<=1.e-6:return None
    window &= power>=top
    iy,ix=np.nonzero(window)
    k=2*np.pi*np.column_stack([x[0,ix],y[iy,0]])
    w=np.minimum(power[window]/top,cap)
    if len(k)<16 or np.linalg.cond((k.T*w)@k)>80:return None
    phase=np.angle(cross[window])
    shift=np.array(initial,float)
    for _ in range(4):
        diff=phase+k@shift
        valid=w/(1+(diff/.40)**2)
        shift-=np.linalg.solve((k.T*valid)@k,(k.T*valid)@diff)
    coherence=float(np.average(np.cos(phase+k@shift),weights=w))
    return shift,coherence


def velocity(displacement, elapsed, quality, recent, interval):
    """Fuse the drift measured over the tilt cycle and the last interval."""
    long=np.asarray(displacement,float)/max(elapsed,1.)
    if not np.all(np.isfinite(long)) or np.linalg.norm(long)>.8 or elapsed<8:
        long=np.zeros(2)
    local=np.asarray(recent,float)/max(interval,.1) if recent is not None else None
    weight=0.
    if local is not None and interval>=.4 and np.linalg.norm(local)<.5:
        precision=min(interval/1.5,1.)
        agreement=np.linalg.norm(local-long)<.21
        weight=precision*(.82 if agreement or quality<.15 else .22)
    speed=(1-weight)*long
    if weight:
        speed+=weight*local
    elif quality<.15:
        speed*=.35
    # One more magnification change follows the drift pair. Allow a small
    # increase in speed in the same direction and bound outliers.
    speed*=1.15
    return speed*min(1.,.27/max(np.linalg.norm(speed),1.e-9)),weight


def setup_delay(preflight,interval):
    """Forecast the delay to exposure from the latest screen and camera timings."""
    # Allow for the magnification change and current measurement. The screen
    # read at the survey scale and the last camera interval both reflect load.
    valid=[t for t in (preflight,interval) if t is not None and np.isfinite(t) and t>0.]
    return 2.+float(np.clip(np.mean(valid),1.,10.)) if valid else 6.


def drift_position(speed, seconds, *, limit=22.):
    """Displacement for a decaying drift velocity on the calibrated column."""
    tau=120.
    v=np.asarray(speed,float)
    if v.shape!=(2,) or not np.isfinite(v).all() or not np.isfinite(seconds):
        return np.zeros(2)
    move=v*(-tau*np.expm1(-max(0.,seconds)/tau))
    return move*min(1.,limit/max(np.linalg.norm(move),1.e-9))


def drift_components(displacement,elapsed,recent,interval,last_xy):
    """Separate short mechanical settling from slower thermal motion.

    Model the measured velocity as a slowly decaying vector minus the
    contribution of the latest stage translation. The gain and relaxation
    times are calibrated for this column, independently of specimen type.
    """
    delta=np.asarray(displacement,float)
    if (delta.shape!=(2,) or not np.isfinite(delta).all() or not 7.<elapsed<65.
            or np.linalg.norm(delta)>.55*elapsed):
        return None
    settling=np.zeros(2)
    if last_xy is not None:
        direction=np.asarray(last_xy['step_nm'],float)
        age=last_xy['age_s']
        if (not np.isfinite(age) or age<0. or direction.shape!=(2,)
                or not np.isfinite(direction).all() or np.linalg.norm(direction)<.5):
            return None
        settling=.19*np.exp(-(age+elapsed)/30.)*direction/np.linalg.norm(direction)
    # Convert average velocities on the preceding interval to their values
    # at the time of the first relock exposure.
    thermal=(delta+settling*30.*np.expm1(elapsed/30.))/(155.*np.expm1(elapsed/155.))
    corroborated=False
    if recent is not None and .4<interval<10.:
        local=np.asarray(recent,float)/interval+settling
        if local.shape==(2,) and np.linalg.norm(local-thermal)<.23:
            # Reserve the rapid-drift path for two independent measurements.
            # Both measured rates must exceed the single-rate cap, agree in
            # direction and remain below the original outlier limit.
            long=delta/elapsed
            short=local-settling
            a,b=np.linalg.norm(long),np.linalg.norm(short)
            corroborated=bool(.27<a<=.55 and .27<b<=.55 and long@short>.9*a*b)
            thermal+=.30*(local-thermal)
    # A final magnification change adds a small thermal transient.
    thermal*=1.08
    rapid=bool(np.linalg.norm(thermal)>.55)
    if not np.isfinite(thermal).all() or (rapid and not corroborated):
        return None
    thermal*=min(1.,.44/max(np.linalg.norm(thermal),1.e-9))
    model=dict(thermal_nm_s=thermal.tolist(),settling_nm_s=settling.tolist())
    if rapid:
        model['rapid_confirmed']=True
    return model


def forecast(motion,seconds):
    """Integrate both fitted drift rates up to the planned exposure or readout."""
    model=motion.get('components')
    if not model or not np.isfinite(seconds) or seconds<0.:
        return drift_position(motion['velocity_nm_s'],seconds)
    slow=np.asarray(model['thermal_nm_s'])
    fast=np.asarray(model['settling_nm_s'])
    if (slow.shape!=(2,) or fast.shape!=(2,) or not np.isfinite([slow,fast]).all()
            or np.linalg.norm(slow)>.441 or np.linalg.norm(fast)>.191):
        return drift_position(motion['velocity_nm_s'],seconds)
    move=-slow*155.*np.expm1(-seconds/155.)+fast*30.*np.expm1(-seconds/30.)
    limit=motion.get('forecast_limit_nm',22.)
    if not 0.<limit<=40.:
        limit=22.
    return move*min(1.,limit/max(np.linalg.norm(move),1.e-9))


def delayed_exposure(motion, elapsed, screen_seconds):
    """Forecast the position after a slow screen check and a fresh qualification."""
    if (not np.isfinite([elapsed,screen_seconds]).all() or screen_seconds<15.
            or elapsed<screen_seconds):
        return None
    age=motion['age_s']+elapsed
    speed=np.asarray(motion['velocity_nm_s'])
    old=np.asarray(motion['exposure_lead_nm'])
    if (speed.shape!=(2,) or old.shape!=(2,) or not np.isfinite(age) or age<0.
            or not np.isfinite([speed,old]).all() or np.linalg.norm(speed)>.271):
        return None
    # A slow first screen frame can move the target by several nm. Any
    # change to image shift requires an additional screen qualification.
    remaining=forecast(motion,age)-old
    if not np.linalg.norm(remaining)>=3.:
        return None
    estimate=forecast(motion,age+screen_seconds)
    if not np.isfinite(estimate).all():
        return None
    return estimate


def update_position(motion, elapsed, exposure_lead):
    """Keep the field centred after a long readout, including on a slow PC."""
    old=np.asarray(exposure_lead,float)
    seconds=motion['age_s']+elapsed
    new=forecast(motion,seconds)
    delta=new-old
    model=motion.get('components') or {}
    if (model.get('rapid_confirmed') and 'screen_step_nm' in motion
            and motion.get('forecast_limit_nm') in (32.,40.) and np.isfinite(seconds) and seconds>0):
        # Only the incremental readout adjustment is applied at this point.
        # Keep its 12 nm limit, independent of the bounded exposure lead.
        thermal=np.asarray(model['thermal_nm_s'])
        settling=np.asarray(model['settling_nm_s'])
        if (thermal.shape==(2,) and settling.shape==(2,) and
                np.linalg.norm(thermal)<=.441 and np.linalg.norm(settling)<=.191):
            full=-155.*thermal*np.expm1(-seconds/155.)+30.*settling*np.expm1(-seconds/30.)
            delta=full-old
    distance=np.linalg.norm(delta)
    if distance<.75 or not np.isfinite(distance):
        return np.zeros(2)
    return delta*min(1.,12./distance)

