"""TEM Twin imaging with scoped screen preflights for height and search."""
import math
import time
from contextvars import ContextVar
import cv2
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode
from autoscript_tem_microscope_client.structures import CameraAcquisitionSettings, StagePosition

NATIVE = 4096
WELL = 2500
LIMIT = 100_000


class InsufficientField(ValueError):
    """The inserted screen cannot confirm a broad illuminated survey field."""


# The normal solver has no display dependencies. A local demonstration may
# subscribe to observations for the duration of a single run.
observer = ContextVar("observer", default=None)


def observe(event, **data):
    callback = observer.get()
    if callback is not None:
        callback(event, **data)


def blanker(m):
    """Use the dedicated AutoScript blanker when the client exposes it."""
    optics=m.optics
    return getattr(optics,'blanker',optics)


def plan(screen, current, seconds=0.05, max_exposure=0.5):
    # Flucam covers a round region of the full frame. Use both its calibrated
    # brightness and the measured current divided by the effective lit area.
    a = np.asarray(screen, float)
    if not (math.isfinite(current) and current >= 0 and np.isfinite(a).all()
            and a.ndim == 2 and a.size and a.shape[0] == a.shape[1] and a.max() < 65535):
        raise ValueError("Unreliable current or Flucam signal")
    if current==0 or a.max()<=10:
        raise InsufficientField("Unreliable current or Flucam signal")
    smooth = cv2.GaussianBlur(a, (0,0), 3)
    if smooth.max() < 5:
        raise InsufficientField("Too little signal on the screen")
    # Fresnel fringes can be much brighter than the direct illumination.
    # Estimate support from the broad plateau but use the raw maximum for flux.
    plateau = np.percentile(smooth, 85)
    if plateau < 4:
        raise InsufficientField("No reliable broad illumination plateau")
    area = np.count_nonzero(smooth > 0.5 * plateau) * (NATIVE / len(a)) ** 2
    if area < 0.20 * NATIVE**2:
        raise InsufficientField("Only broad illumination is supported")
    rate = max(current / 1.602176634e-19 / area,
               a.max() * 20 / seconds * (len(a) / NATIVE)**2)
    # Reserve headroom for screen blur and local contrast.
    # Bright Fresnel peaks can exceed the illuminated background manyfold.
    # Use the peak itself plus a larger safety factor in those fields.
    upper = (12 if a.max() > 15 * plateau else 3) * float(rate)
    if upper >= LIMIT:
        raise ValueError(f"Unsafe peak rate estimate {upper:.1f} e/px/s")
    frames = 4
    exposure = min(max_exposure, 0.4 * WELL * frames / upper)
    if exposure < 0.01:
        raise ValueError("No safe exposure")
    return dict(current_A=current, lit_fraction=area/NATIVE**2,
                upper_rate=upper, exposure_s=exposure, frames=frames)


def set_mag(m, nominal):
    values = list(m.optics.magnification.available_values)
    m.optics.magnification.value = next(v for v in values if v.nominal == nominal)


def move_nm(m, dx, dy):
    p = m.specimen.stage.position
    m.specimen.stage.absolute_move(StagePosition(x=p.x + float(dx)*1e-9, y=p.y + float(dy)*1e-9))
    observe("move", dx=dx, dy=dy)


def leave_dark_field(m):
    """Move diagonally across a possible support bar before picking a target.

    Only use while the screen is inserted. A subsequent acquisition must
    qualify again with the full current, area, peak and exposure tests.
    """
    m.detectors.screen.insert()
    p=m.specimen.stage.position
    # Move inward on both axes by about five height-survey fields. This
    # also keeps the move away from travel limits without a grid map.
    step=5*512*2.5231
    move_nm(m,-math.copysign(step,p.x),-math.copysign(step,p.y))


def preflight(m, size, max_exposure, *, for_series=False):
    m.detectors.screen.insert()
    current = m.detectors.screen.measure_current()
    if current==0:
        raise InsufficientField("Invalid screen current")
    if not math.isfinite(current) or current < 0:
        raise ValueError("Invalid screen current")
    # Aim for 15 Flucam counts/pixel even on dim, high-magnification fields.
    # A very dim final field may need a longer *screen* integration.
    # The ordinary qualification, Ceta time and flux limits still apply.
    cap = 25.0 if max_exposure > 1.0 and not for_series else 5.0
    seconds = min(cap, max(0.05, 15 * 20 * 256**2 * 1.602176634e-19 / current))
    flu = m.acquisition.acquire_camera_image(CameraType.FLUCAM, 256, seconds)
    info = plan(flu.data, m.detectors.screen.measure_current(), seconds, max_exposure)
    info["screen_s"] = seconds
    if for_series:
        # Qualify the sequence at twice the estimated peak and at the
        # largest allowed current. A full Flucam disc covers about pi/4.
        factor = 1.25 if info["lit_fraction"] >= .70 else 1.1
        upper = 2 * factor * info["upper_rate"]
        exposure = min(info["exposure_s"], .4 * WELL * info["frames"] / upper)
        info["current_factor"] = None
        if upper < LIMIT and exposure >= .01:
            info.update(current_factor=factor, upper_rate=upper, exposure_s=exposure)
    observe("preflight", info=info, size=size, image=flu.data)
    return info


class _ImagingSeries:
    """A single sequence with at most one current exposure plan."""
    allowed = frozenset()

    def __init__(self):
        self.base = self.pending = self.key = None
        self.peak = None
        self.checks = self.images = 0

    def illumination(self, m):
        o = m.optics
        shift, tilt = o.deflectors.beam_shift, o.deflectors.beam_tilt
        return (o.spot_size_index, o.intensity,
                o.aperture_mechanisms.get_mechanism("C2").aperture.name,
                shift.x, shift.y, tilt.x, tilt.y)

    def exposure(self, m, size, max_exposure):
        base = self.base
        # Only a completed, valid BM-Ceta frame can qualify the next one.
        self.base = self.pending = None
        mag = m.optics.magnification.value.nominal
        if (mag, size) not in self.allowed:
            raise ValueError("Unsupported magnification or frame size for this sequence")
        key = (mag, size, max_exposure, self.illumination(m))
        if base is not None and key == self.key:
            # The Twin exposes a live current readback with the screen up.
            current = m.detectors.screen.measure_current()
            # Always compare with the initial measurement, not the last frame.
            ratio = current / base['current_A']
            if 1/base['current_factor'] <= ratio <= base['current_factor']:
                self.pending = base
                return dict(base, current_A=current, screen_s=0., preflight_reused=True)
        info = preflight(m, size, max_exposure, for_series=True)
        self.checks += 1
        info.update(preflight_reused=False, preflight_id=self.checks)
        self.key = key
        self.peak = None
        self.pending = info.copy() if info['current_factor'] is not None else None
        return info

    def record(self, img, info):
        self.images += 1
        peak = float(np.max(img.data))
        # A large brightness change invalidates the original profile.
        if math.isfinite(peak) and peak > 0 and (self.peak is None or peak <= 2*self.peak):
            self.base = self.pending
        if self.peak is None:
            self.peak = peak
        info.update(detector="BM-Ceta", peak_counts=peak)


class HeightSeries(_ImagingSeries):
    """A 46 kx height sequence deliberately changes defocus and stage tilt."""
    allowed = {(46000, 512)}


class SearchSeries(_ImagingSeries):
    """One particle search. Only XY translation may vary within a plan."""
    allowed = {(94000, 512), (190000, 512), (28500, 512), (17500, 1024), (17500, 512)}

    def __init__(self):
        super().__init__()
        self.frames = []

    def illumination(self, m):
        image_shift = m.optics.deflectors.image_shift
        return super().illumination(m) + (m.optics.focusing.tem.defocus,
                                         image_shift.x, image_shift.y)

    def record(self, img, info):
        super().record(img, info)
        mag, size, _, _ = self.key
        self.frames.append(dict(info, mag=mag, size=size))


def acquire(m, size=512, *, max_exposure=0.5,series=None,timing=None):
    if m.optics.projector_mode != ProjectorMode.IMAGING:
        raise ValueError("Expected TEM imaging")
    t0=time.perf_counter()
    info=(preflight(m,size,max_exposure) if series is None else
          series.exposure(m,size,max_exposure))
    t1=time.perf_counter()
    settings = CameraAcquisitionSettings(camera_detector=CameraType.BM_CETA, size=size,
                                         exposure_time=info["exposure_s"], frame_combining=info["frames"])
    if not info.get('preflight_reused'):
        m.detectors.screen.retract()
    img = m.acquisition.acquire_camera_image_advanced(settings)
    if timing is not None:
        timing.update(preflight_s=t1-t0,ceta_s=time.perf_counter()-t1)
    if series is not None:
        series.record(img,info)
    return img.data, float(img.metadata.binary_result.pixel_size.x)*1e9, info
