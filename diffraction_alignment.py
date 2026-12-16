"""Pre-align the optical axis and projected direct beam on the Titan 300 Twin."""
import json
import numpy as np
from microscope import observe, set_mag
from nanobeam import IMG, DIFF, ellipse, flu, point, xy
from rocking import calibrate, length
from targets import matrix


def projector_steps(proj, tau, df_nm):
    # The Twin has a 10 mm detector radius and 2.5 um of image shift per
    # screen radius. The same deflector also changes the selected specimen
    # point. Counter-steer the probe using the 190 kx imaging calibration.
    image_nm = -250.*np.asarray(proj)
    beam_nm = .209*matrix(84.2129-120.3)@image_nm + np.asarray(tau)*df_nm*.001
    return image_nm,beam_nm


def centre_pixels(proj,tau,cl=.295):
    return (np.asarray(proj)+cl*np.asarray(tau))*[1,-1]*512/20


def align_diffraction(m,out,proj,tau,df_nm,radius,*,compact=False):
    """Change physical settings, then independently measure both residuals.

    Restore the last usable state if the beam walks out of view or the
    residuals cannot be verified. All exposures use the inserted screen.
    """
    o=m.optics
    d=o.deflectors
    initial=np.array([xy(d.beam_tilt),xy(d.image_shift),xy(d.beam_shift)])
    def restore():
        d.beam_tilt,d.image_shift,d.beam_shift=map(point,initial)
        set_mag(m,190000)
        o.projector_mode=DIFF
        length(m,.295)
    record=dict(accepted=False,initial_tilt_mrad=tau.tolist(),initial_proj_mm=proj.tolist(),
                initial_center_px=centre_pixels(proj,tau).tolist(),walk_nm=[])
    observe('align_diffraction',tau=tau,center=centre_pixels(proj,tau))
    try:
        d.beam_tilt=point(initial[0]-.001*tau)
        o.projector_mode=IMG
        # A non-ideal tilt pivot can put the beam hundreds of nm away.
        # On the calibrated instrument the 28.5 kx screen covers the
        # pivot walk. Verify containment before using the coarse centre.
        sequence = [28500,190000,190000] if compact else [8300,46000,190000,190000]
        while sequence:
            mag=sequence.pop(0)
            set_mag(m,mag)
            im,px=flu(m,.15,512)
            try:
                delta,rad,ast=ellipse(im,px)
                if mag==28500 and (np.linalg.norm(delta)+rad>.46*len(im)*px
                                   or not .6*radius<rad<1.5*radius):
                    raise ValueError('Partial pivot walk on screen')
            except ValueError:
                if mag!=28500:
                    raise
                record['wide_recovery']=True
                sequence=[8300,46000,190000,190000]
                continue
            if not np.isfinite([*delta,rad]).all():
                raise ValueError('Invalid beam position')
            record['walk_nm'].append(delta.tolist())
            observe('beam',image=im,mag=mag,radius=rad,distance=np.linalg.norm(delta),
                    astig=np.linalg.norm(ast))
            d.beam_shift=point(xy(d.beam_shift)-delta*1e-9)
            # A first 190 kx verification within 1 nm already meets the
            # tolerance. Retain the extra verification if in doubt.
            if (compact and mag==190000 and np.linalg.norm(delta)<1. and
                    abs(rad-radius)<2. and np.linalg.norm(ast)<1.5):
                break
        if np.linalg.norm(delta)>2 or abs(rad-radius)>5:
            raise ValueError('Failed to recover the illumination spot')
        o.projector_mode=DIFF
        image_nm,beam_nm=projector_steps(proj,tau,df_nm)
        d.image_shift=point(initial[1]+image_nm*1e-9)
        d.beam_shift=point(xy(d.beam_shift)+beam_nm*1e-9)
        if compact:
            p,t=calibrate(m,(.235,.59,.295),near_axis=True)
        else:
            p,t=calibrate(m,(.235,.59,.295))
        center=centre_pixels(p,t)
        record.update(image_step_nm=image_nm.tolist(),beam_step_nm=beam_nm.tolist(),
                      measured_tilt_mrad=t.tolist(),measured_center_px=center.tolist())
        if np.linalg.norm(t)>.1 or np.linalg.norm(center)>1:
            raise ValueError('Residual tilt or direct beam offset too large')
        record['accepted']=True
    except ValueError as exc:
        record['reason']=str(exc)
        restore()
        p,t=proj,tau
    (out/'optics.json').write_text(json.dumps(record,indent=2))
    print('Optics',record,flush=True)
    observe('optics_checked',record=record)
    return p,t,record['accepted']
