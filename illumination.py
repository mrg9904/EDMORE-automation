"""Shared illumination settings and optical centring of each C2 hole on Flucam."""
import json
import time
import cv2
import numpy as np
from microscope import blanker, observe, set_mag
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


def survey(m, profile=None, *, intensity=.62, focus=0., mag=None):
    """Restore the broad illumination without resetting beam tilt or stigmation."""
    o=m.optics
    # Suppress illumination of intermediate projector and condenser settings.
    # A failed aperture or magnification change leaves the beam blanked.
    blanker(m).blank()
    m.detectors.screen.insert()
    change(o,'projector_mode',IMG)
    select_c2(m,150,profile)
    change(o,'spot_size_index',1)
    change(o,'intensity',intensity)
    steer(o.deflectors,'image_shift',np.zeros(2))
    if profile is not None:
        steer(o.deflectors,'beam_shift',np.asarray(profile['beam_nm'])*1e-9)
    change(o.focusing.tem,'defocus',focus)
    if mag is not None and o.magnification.value.nominal!=mag:
        set_mag(m,mag)
    blanker(m).unblank()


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


def refine_disc(image, px, centre, radius):
    """Interpolate the disc edge before fitting the centre on a coarse screen."""
    # The first fit is on an integer contour. Keep it when the rim is
    # obscured or a second feature could move the interpolated fit.
    width=radius/px
    if width<10:
        return centre
    angles=np.arange(512)*(2*np.pi/512)
    directions=np.column_stack((np.cos(angles),np.sin(angles)))
    radii=width+np.arange(-8.,8.01,.2)
    origin=centre/px*[1.,-1.]+(len(image)-1)/2
    samples=origin+directions[:,None,:]*radii[None,:,None]
    values=cv2.remap(image.astype('float32',copy=False),samples.astype('float32'),
                     None,cv2.INTER_LINEAR)
    above=values>.46*float(image.max())
    good=above[:,0]&~above[:,-1]&(np.count_nonzero(np.diff(above,axis=1),axis=1)==1)
    if good.sum()<.9*len(angles):
        return centre
    last=above[good].sum(axis=1)-1
    a,b=values[good,last],values[good,last+1]
    edge=radii[last]+.2*(a-.46*float(image.max()))/(a-b)
    points=edge[:,None]*directions[good]
    delta=np.array(cv2.fitEllipse(points.astype('float32'))[0])
    if np.linalg.norm(delta)<=.3:
        return centre+delta*[px,-px]
    return centre


def centre_hole(m, hole, record, frames):
    """Minimise brightness-dependent beam motion at fixed beam shift and focus."""
    o=m.optics
    blanker(m).blank()
    mech=select_c2(m,hole)
    change(o,'spot_size_index',5 if hole==50 else 1)
    initial=xy(mech.position)*1e6
    record.update(hole_um=hole,start_um=initial.tolist(),accepted=False,measurements=[])
    levels=(.4906,.514) if hole==50 else (.498,.524)
    # The first *pair* measures both the beam centre and the intensity walk.
    # The narrower field is safe only after centring, for independent verification.
    available={v.nominal for v in o.magnification.available_values}
    wide=28500 if hole==50 and 28500 in available else 8300
    tight=46000 if hole==50 else 17500
    size=256 if tight in available else 512
    record['size']=size
    if o.magnification.value.nominal!=wide:
        set_mag(m,wide)
    change(o,'intensity',levels[0])
    blanker(m).unblank()
    def read(level, label):
        change(o,'intensity',level)
        image,px=flu(m,.2,size)
        frames.append(image.astype('uint16'))
        record['frame_width_px']=len(image)
        pos,r,ast=ellipse(image,px)
        if (not np.isfinite([*pos,r,*ast]).all() or r<3*px or
                np.linalg.norm(ast)>.35*r or
                np.linalg.norm(pos)+r+np.linalg.norm(ast)>.47*px*len(image)):
            raise ValueError('Clipped or invalid C2 disc')
        pos=refine_disc(image,px,pos,r)
        record['measurements'].append(dict(label=label,intensity=level,px_nm=px,centre_nm=pos.tolist(),
            mag=o.magnification.value.nominal,
            radius_nm=r,stig_nm=ast.tolist(),position_um=(xy(mech.position)*1e6).tolist()))
        observe('c2_disc',hole=hole,image=image,level=level,pos=pos,label=label)
        return pos
    d=o.deflectors
    def sweep(label):
        start=xy(d.beam_shift)
        try:
            lo=read(levels[0],label)
            hi=read(levels[1],label)
        except ValueError:
            mag=o.magnification.value.nominal
            if mag==8300:
                raise
            # Re-measure both levels in the wider field, at fixed beam shift.
            set_mag(m,wide if mag==tight else 8300)
            record['wider_field']=label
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
    # Interpolate at the former preparation intensity. Moving the deflector
    # between completed sweeps leaves each measured difference independent.
    lo=np.asarray(record['measurements'][-2]['centre_nm'])
    pos=lo+(.510-levels[0])/(levels[1]-levels[0])*baseline
    d.beam_shift=point(xy(d.beam_shift)-pos*1e-9)
    if tight in available:
        set_mag(m,tight)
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
