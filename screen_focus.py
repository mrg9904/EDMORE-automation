"""Measure total defocus from a symmetric C2 sweep on the Titan 3217 Twin."""
import json
import time

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from microscope import observe, set_mag
from nanobeam import flu

# Calibrated for spot 1 and the 150 um C2 hole at 190 kx. The diameters
# exchange principal axes across crossover. Average the two semi-axes.
CROSSOVER = .4786
DELTA = .0032
SEMI_ANGLE = .0048
SCHERZER_NM = -60.71  # -1.2 sqrt(Cs * lambda) for the Titan 3217 profile


def axes(degrees):
    c,s = np.cos(np.radians(degrees)),np.sin(np.radians(degrees))
    return np.array([[c,-s],[s,c]])


def disc(image, px):
    a = np.asarray(image,dtype=np.float32)
    if (a.shape!=(512,512) or not np.isfinite(a).all() or a.max()>=65535
            or not .60<px<.62):
        raise ValueError('Incorrect Flucam sampling or saturated frame')
    plateau = np.percentile(a,93)
    if plateau<300:
        raise ValueError('Insufficient illumination')
    edges,_ = cv2.findContours((a>.5*plateau).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    contour = max(edges,key=cv2.contourArea)
    if len(contour)<300:
        raise ValueError('Missing disc edge')
    (x,y),(u,v),angle = cv2.fitEllipse(contour)
    if u<130 or v>420 or np.hypot(x-255.5,y-255.5)+v/2>243:
        raise ValueError('Clipped or distorted illumination')
    # Subpixel crossings on the normals to the rough contour. Each image
    # has its own illumination level, centre and astigmatism.
    t = np.linspace(0,2*np.pi,960,endpoint=False)
    ray = np.array([np.cos(t),np.sin(t)])
    edge = np.array([x,y])[:,None]+axes(angle)@(ray*[[u/2],[v/2]])
    normal = axes(angle)@(ray/[[u],[v]])
    normal /= np.linalg.norm(normal,axis=0)
    z = np.arange(-5,6,.5)
    coords = edge[:,:,None]+normal[:,:,None]*z
    band = map_coordinates(a,coords[::-1],order=3)
    radii = []
    for level in (.4,.5,.6):
        hit = (band<=level*plateau).argmax(axis=1).clip(1,len(z)-1)
        i = np.arange(len(hit))
        q = band[i,hit-1]
        shift = z[hit-1]+.5*(q-level*plateau)/np.maximum(1.,q-band[i,hit])
        points = edge+normal*shift.clip(-5,5)
        good = abs(shift-np.median(shift))<1.25
        for _ in range(3):
            if good.mean()<.70:
                raise ValueError('Insufficient coherent edge')
            (x,y),(u,v),angle = cv2.fitEllipse(points[:,good].T.astype('float32').copy())
            coord = axes(angle).T@(points-np.array([x,y])[:,None])
            residual = (np.linalg.norm(coord/[[u/2],[v/2]],axis=0)-1)*(u+v)/4
            mad = np.median(abs(residual))
            good = abs(residual)<max(.1,5*mad)
        if mad>.09 or good.mean()<.75:
            raise ValueError('Unstable illumination contour')
        radii.append(float((u+v)/4*px))
    if abs(radii[1]-84)>5 or not radii[0]>radii[1]>radii[2]:
        raise ValueError('Unexpected crossover response')
    return np.array(radii)


def estimate(positive,negative,px,predicted):
    radii = np.stack([disc(frame,px) for frame in (positive,negative)])
    values = (radii[0]-radii[1])/(2*SEMI_ANGLE)
    measured = float(np.median(values))
    if (not np.isfinite(values).all() or np.ptp(values)>1.8 or
            abs(measured-predicted)>65.):
        raise ValueError('Focus measurement outside calibrated range')
    return measured,dict(radii_nm=radii.tolist(),estimates_nm=values.tolist())


def autofocus(m,out,predicted):
    """Call after undoing survey underfocus at the final tilt, before relock."""
    t0 = time.monotonic()
    o = m.optics
    initial = o.intensity
    start = o.focusing.tem.defocus
    bias = 0.
    entry = dict(accepted=False,predicted_nm=predicted)
    try:
        m.detectors.screen.insert()
        if (o.spot_size_index!=1 or abs(o.focusing.tem.defocus)>1.e-10 or
                o.aperture_mechanisms.get_mechanism('C2').aperture.name!='150'):
            raise ValueError('Focus optics unavailable')
        set_mag(m,190000)
        if abs(predicted)>100.:
            # Keep both discs in their calibrated range after a large
            # beta walk. Approach the biased setting from below, just as
            # for the final image, and measure only the remaining defocus.
            bias=float(np.clip(-predicted,-2500.,2500.))
            if bias<0.:
                o.focusing.tem.defocus=(bias-200.)*1.e-9
            o.focusing.tem.defocus=bias*1.e-9
            readback=o.focusing.tem.defocus*1.e9
            if not abs(readback-bias)<.5:
                raise ValueError('Focus bias readback outside tolerance')
            bias=readback
            entry['bias_nm']=bias
            observe('focus_bias',nm=bias)
        frames = []
        for sign in (1,-1):
            o.intensity = CROSSOVER+sign*DELTA
            frame,scale = flu(m,.10,512)
            if frames and not np.isclose(scale,px):
                raise ValueError('Flucam focus scale changed')
            px = scale
            frames.append(frame)
            observe('focus_disc',sign=sign,image=frame)
        np.save(out/'focus_discs.npy',np.asarray(frames,dtype='uint16'))
        residual,fit = estimate(*frames,px,predicted+bias)
        measured=residual-bias
        if bias:
            entry['residual_nm']=residual
        entry.update(accepted=True,measured_nm=measured,px_nm=px,**fit)
    except ValueError as exc:
        entry['reason'] = str(exc)
        measured = predicted
    finally:
        if bias:
            o.focusing.tem.defocus=start
            observe('focus_restore',nm=start*1.e9)
        o.intensity = initial
        entry['seconds'] = time.monotonic()-t0
        (out/'focus.json').write_text(json.dumps(entry,indent=2))
    observe('focus_fit',record=entry)
    return entry


def focus_target(entry):
    """Use the measured error on the rising branch, or the calibrated fallback."""
    if entry['accepted']:
        return SCHERZER_NM-entry['measured_nm']
    return -57.7-entry['predicted_nm']
