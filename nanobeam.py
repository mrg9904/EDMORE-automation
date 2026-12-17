"""Titan twin Flucam-only diffraction and condenser calibration."""
import math
import numpy as np
import cv2
from autoscript_tem_microscope_client.structures import Point, StagePosition
from microscope import CameraType, ProjectorMode, set_mag, observe

IMG, DIFF = ProjectorMode.IMAGING, ProjectorMode.DIFFRACTION

def point(xy, unit=1):
    return Point(*(float(v)*unit for v in xy))

def xy(p):
    return np.array([p.x,p.y])

def flu(m, t=.05, n=256):
    f = m.acquisition.acquire_camera_image(CameraType.FLUCAM,n,float(t))
    return f.data.astype('float32'), f.metadata.binary_result.pixel_size.x*1e9

def ellipse(image, px, *, level=.46):
    peak = float(np.max(image))
    if peak < 25:
        raise ValueError(f'Beam outside screen ({peak})')
    mask = np.uint8(image > peak*level)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    contour=max(contours,key=cv2.contourArea)
    if len(contour)<5:
        raise ValueError('Too few points to locate the beam')
    (u,v),(a,b),th=cv2.fitEllipse(contour)
    centre=(np.array([u,v])-(len(image)-1)/2)*px*[1,-1]
    phi=-math.radians(2*th)
    astig=np.array([math.cos(phi),math.sin(phi)])*(a-b)*px/4
    return centre, (a+b)*px/4, astig

def aperture(m,name):
    c=m.optics.aperture_mechanisms.get_mechanism("C2")
    c.aperture=next(a for a in c.apertures if a.name==str(name))

def condense(m, radius=16, spot=5, *, compact=False, calibrated=False):
    o=m.optics
    m.detectors.screen.insert()
    if not calibrated:
        o.projector_mode=IMG
        o.focusing.tem.defocus=0.
        o.spot_size_index=spot
        aperture(m,50)
        o.stigmators.condenser_stigmator=Point(0.,0.)
        o.deflectors.beam_shift=Point(0.,0.)
    steps=[(8300,300),(46000,90),(190000,32),(190000,radius),(190000,radius)]
    if compact:
        # Measure residual astigmatism and translation at an intermediate
        # aperture image. Only continue directly if the beam fits at 190 kx.
        steps=[(8300,300),(46000,70),(190000,radius),(190000,radius)]
        if calibrated:
            # The C2 sweep has already centred a broad disc at 28.5 kx.
            steps.pop(0)
    while steps:
        mag,r=steps.pop(0)
        set_mag(m,mag)
        o.intensity=float(.4786+r/8732.8)
        im,px=flu(m,.15)
        c,rad,ast=ellipse(im,px)
        observe("beam", image=im, mag=mag, radius=rad, distance=np.linalg.norm(c), astig=np.linalg.norm(ast))
        print('beam',mag,im.max(),c,rad,ast,flush=True)
        o.deflectors.beam_shift=point(xy(o.deflectors.beam_shift)-c*1e-9)
        if r>radius and (not calibrated or np.linalg.norm(ast)>.25):
            o.stigmators.condenser_stigmator=point(xy(o.stigmators.condenser_stigmator)-ast/304)
        if compact and mag==46000 and (np.linalg.norm(c)>265 or
                                       np.linalg.norm(ast)>14 or abs(rad-r)>8):
            steps.insert(0,(190000,32))
    if np.linalg.norm(c)>4 or abs(rad-radius)>5:
        raise ValueError('Beam centering failed')
    if not calibrated:
        o.projector_mode=DIFF
    return rad

def length(m, target):
    lens=m.optics.camera_length
    v=min(lens.available_values,key=lambda v:abs(v.nominal-target))
    lens.value=v
    return v.nominal

