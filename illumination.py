"""Shared illumination settings and optical centring of each C2 hole on Flucam."""
import json
import time
import numpy as np
from microscope import observe, set_mag
from nanobeam import IMG, aperture, ellipse, flu, point, xy

# Approximate response measured with 4 um X/Y moves on the Titan 3217.
# Units are nm of beam motion per um of travel per unit of intensity.
# A fresh low/high pair must independently verify every correction.
C2_GAIN = 349.
GOAL_NM = 1.5
LIMIT_NM = 3.


def change(owner, name, value):
    if getattr(owner, name) != value:
        setattr(owner, name, value)


def steer(owner, name, metres):
    if np.linalg.norm(xy(getattr(owner, name))-metres) > 1.e-12:
        setattr(owner,name,point(metres))


def select_c2(m, hole, profile=None):
    mech=m.optics.aperture_mechanisms.get_mechanism('C2')
    if mech.aperture.name!=str(hole):
        aperture(m,hole)
    if mech.aperture.name!=str(hole):
        raise ValueError('Wrong C2 aperture selected')
    if profile is not None:
        target=np.asarray(profile['final_um'])
        if np.linalg.norm(xy(mech.position)*1e6-target)>.05:
            mech.position=point(target,1e-6)
        if not np.allclose(xy(mech.position)*1e6,target,atol=.05,rtol=0):
            raise ValueError('C2 position was not restored')
    return mech


def survey(m, profile=None, *, intensity=.62, focus=0.):
    """Restore the broad illumination without resetting beam tilt or stigmation."""
    o=m.optics
    m.detectors.screen.insert()
    change(o,'projector_mode',IMG)
    select_c2(m,150,profile)
    change(o,'spot_size_index',1)
    change(o,'intensity',intensity)
    steer(o.deflectors,'image_shift',np.zeros(2))
    if profile is not None:
        steer(o.deflectors,'beam_shift',np.asarray(profile['beam_nm'])*1e-9)
    change(o.focusing.tem,'defocus',focus)


def correction(jac, walk):
    if not np.isfinite(jac).all() or not np.isfinite(walk).all():
        raise ValueError('Invalid C2 measurement')
    sv=np.linalg.svd(jac,compute_uv=False)
    if sv[-1]<2 or sv[0]>25 or sv[0]>2*sv[-1]:
        raise ValueError('C2 motion could not be calibrated reliably')
    step=np.linalg.solve(jac,-walk)
    if np.linalg.norm(step)>80:
        raise ValueError('C2 correction outside measured range')
    return step


def centre_hole(m, hole, record, frames):
    """Minimise brightness-dependent beam motion at fixed beam shift and focus."""
    o=m.optics
    mech=select_c2(m,hole)
    change(o,'spot_size_index',5 if hole==50 else 1)
    if o.magnification.value.nominal!=8300:
        set_mag(m,8300)
    initial=xy(mech.position)*1e6
    record.update(hole_um=hole,start_um=initial.tolist(),accepted=False,measurements=[])
    levels=(.4906,.514) if hole==50 else (.498,.524)
    def read(level, label, n=512):
        o.intensity=level
        image,px=flu(m,.2,n)
        frames.append(image.astype('uint16'))
        pos,r,ast=ellipse(image,px)
        if (not np.isfinite([*pos,r,*ast]).all() or r<3*px or
                np.linalg.norm(ast)>.35*r or
                np.linalg.norm(pos)+r+np.linalg.norm(ast)>.47*px*n):
            raise ValueError('Clipped or invalid C2 disc')
        record['measurements'].append(dict(label=label,intensity=level,px_nm=px,centre_nm=pos.tolist(),
            radius_nm=r,stig_nm=ast.tolist(),position_um=(xy(mech.position)*1e6).tolist()))
        observe('c2_disc',hole=hole,image=image,level=level,pos=pos,label=label)
        return pos
    # Recentre once before the sweep. Never cancel the measured walk with a deflector.
    pos=read(.510,'prepare')
    d=o.deflectors
    d.beam_shift=point(xy(d.beam_shift)-pos*1e-9)
    if hole==50:
        set_mag(m,28500)
    def sweep(label):
        start=xy(d.beam_shift)
        lo=read(levels[0],label)
        hi=read(levels[1],label)
        if not np.allclose(xy(d.beam_shift),start,atol=1.e-12,rtol=0):
            raise ValueError('Beam shift changed during C2 measurement')
        record.setdefault('sweeps',[]).append(dict(label=label,walk_nm=(hi-lo).tolist(),
                                                    beam_nm=(start*1.e9).tolist()))
        return hi-lo
    def position(p):
        mech.position=point(p,1e-6)
        if np.linalg.norm(xy(mech.position)*1e6-p)>.05:
            raise ValueError('C2 readback outside tolerance')
    baseline=sweep('baseline')
    record['before_nm']=float(np.linalg.norm(baseline))
    try:
        walk=baseline
        cur=initial
        jac=C2_GAIN*(levels[1]-levels[0])*np.eye(2)
        record['initial_jacobian_nm_um']=jac.tolist()
        for i in range(3):
            if np.linalg.norm(walk)>GOAL_NM:
                cur=cur+correction(jac,walk)
                if np.linalg.norm(cur-initial)>85:
                    raise ValueError('Excessive C2 travel')
                position(cur)
            previous=walk
            walk=sweep('verify')
            if np.linalg.norm(walk)<=GOAL_NM:
                break
            if i==0 and np.linalg.norm(walk)>max(LIMIT_NM,.1*np.linalg.norm(previous)):
                # If the measured response differs from the profile, identify both
                # columns locally. The measured walk is relative to cur, not to Y.
                resp=[]
                for k,v in enumerate(np.eye(2)):
                    position(cur+4.*v)
                    resp.append((sweep('probe'+str(k))-walk)/4.)
                position(cur)
                jac=np.array(resp).T
                record['measured_jacobian_nm_um']=jac.tolist()
        record.update(after_nm=float(np.linalg.norm(walk)),final_um=cur.tolist())
        if not np.isfinite(walk).all() or np.linalg.norm(walk)>LIMIT_NM:
            raise ValueError('Residual C2 walk exceeds 3 nm')
        # The tilt and stigmator are shared. Centre the mean disc separately
        # for the spot size used with this aperture, after verifying its walk.
        centre=np.mean([f['centre_nm'] for f in record['measurements'][-2:]],axis=0)
        steer(d,'beam_shift',xy(d.beam_shift)-centre*1.e-9)
        record['beam_nm']=(xy(d.beam_shift)*1e9).tolist()
        record['accepted']=True
        observe('c2_aligned',hole=hole,before=record['before_nm'],after=record['after_nm'])
    finally:
        if not record['accepted']:
            position(initial)


def calibrate_hole(m,out,profiles,hole):
    """Measure a hole at first use after height adjustment, then reuse its settings."""
    if hole in profiles:
        if not profiles[hole].get('accepted'):
            raise ValueError('C2 calibration failed')
        select_c2(m,hole,profiles[hole])
        return profiles[hole]
    o=m.optics
    change(o,'projector_mode',IMG)
    change(o.focusing.tem,'defocus',0.)
    row=profiles[hole]={}
    frames=[]
    start=time.monotonic()
    observe('c2_start',hole=hole)
    try:
        centre_hole(m,hole,row,frames)
    except Exception as exc:
        row['failure']=str(exc)
        raise
    finally:
        row['seconds']=time.monotonic()-start
        if frames:
            row['frames']=f'c2-{hole}.npy'
            np.save(out/row['frames'],np.stack(frames))
        (out/'apertures.json').write_text(json.dumps(profiles,indent=2))
        observe('c2_end',hole=hole)
    return row
