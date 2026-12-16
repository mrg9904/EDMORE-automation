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


def drift_position(speed, seconds, *, limit=22.):
    """Displacement for a decaying drift velocity on the calibrated column."""
    tau=120.
    v=np.asarray(speed,float)
    if v.shape!=(2,) or not np.isfinite(v).all() or not np.isfinite(seconds):
        return np.zeros(2)
    move=v*(-tau*np.expm1(-max(0.,seconds)/tau))
    return move*min(1.,limit/max(np.linalg.norm(move),1.e-9))


def update_position(motion, elapsed, exposure_lead):
    """Keep the field centred after a long readout, including on a slow PC."""
    old=np.asarray(exposure_lead,float)
    seconds=motion['age_s']+elapsed
    new=drift_position(motion['velocity_nm_s'],seconds)
    delta=new-old
    distance=np.linalg.norm(delta)
    if distance<.75 or not np.isfinite(distance):
        return np.zeros(2)
    return delta*min(1.,12./distance)

