"""Keep the registered field and the selected diffraction area together."""
import json
import time
import numpy as np

from microscope import acquire, observe, set_mag, move_nm, SearchSeries
from nanobeam import DIFF, aperture, condense, ellipse, flu, length, point, xy
from rocking import calibrate, centre as direct_spot
from diffraction_alignment import centre_pixels
from illumination import calibrate_hole, survey, select_c2, change, steer
from targets import (field_registration, local_registration, register_final, matrix,
                     untilt_field, needle_relock, NEEDLE_MAG)


class TargetLost(RuntimeError):
    """The original target can no longer be verified. Never index another one silently."""


def footprint(image,px,radius):
    """Require a valid disc even if the specimen obscures the half-height edge."""
    def valid(c,r,ast):
        return (np.isfinite([*c,r,*ast]).all() and abs(r-radius)<=4.
                and np.linalg.norm(ast)<=3. and np.linalg.norm(c)+r<=.46*len(image)*px)
    if not np.isfinite(image).all() or image.max()>=65535:
        raise TargetLost('Invalid Flucam footprint')
    try:
        result=ellipse(image,px)
        if valid(*result):
            return (*result,'standard')
    except ValueError:
        pass
    # Bragg contrast can cut a notch in the bright part of a disc. Accept
    # only two neighbouring contours that agree on centre and width and
    # independently pass the original radius, astigmatism and clipping gates.
    prior=None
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
            return (*prior,'multiple_contours')
        prior=current
    raise TargetLost('Unreliable illumination footprint')


def fresh_screen(m):
    # The Twin retains pixels outside the screen disc after Ceta imaging.
    # Clear the whole field with the beam blanked before changing modes.
    m.optics.blank()
    m.detectors.screen.retract()
    m.detectors.screen.insert()
    m.optics.unblank()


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
        fresh_screen(m)
        set_mag(m,8300)
        aperture(m,50)
        o.spot_size_index=5
        o.intensity=.513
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


def corroborate(anchors,view,px,angle,offset):
    """Use independently verified views when contrast at the first tilt fades."""
    votes=[]
    for image,pos in anchors:
        field=field_registration(image,view,px,angle,pos,offset)
        if not field or field['score']<.22:
            continue
        patch,score=register_final(image,view,px,angle,pos)
        centre=np.asarray(field['centre_nm'])
        if patch is None or score<.16 or np.linalg.norm(patch-centre)>max(2.,2*px):
            continue
        votes.append((centre,field['score']))
    if len(votes)<2:
        return None
    points=np.asarray([v[0] for v in votes])
    if np.linalg.norm(points[:,None]-points[None,:],axis=2).max()>max(3.,2*px):
        raise TargetLost('Previously verified fields disagree')
    return dict(centre_nm=np.median(points,axis=0),score=min(v[1] for v in votes))


def arrival_consensus(before,view,px,angle,offset,anchors,wide_position):
    """Resolve a weak local match only after wide-field centring at this tilt."""
    if wide_position is None or len(anchors)<3 or px>1.:
        return None
    wide=np.asarray(wide_position)
    if wide.shape!=(2,) or not np.isfinite(wide).all() or np.linalg.norm(wide)>8.:
        return None
    # All four patches must independently match in both directions. A narrow
    # crop can have competing peaks when the particle contrast changes.
    votes=[]
    scores=[]
    for image,point in [(before,offset),*anchors[-3:]]:
        pos,score=register_final(image,view,px,angle,point)
        if pos is None or not score>=.55 or not np.linalg.norm(pos-wide)<=8.:
            return None
        reverse,confidence=register_final(view,image,px,angle,pos)
        if reverse is None or not confidence>=.55 or not np.linalg.norm(reverse-point)<=1.5:
            return None
        votes.append(pos)
        scores.extend([score,confidence])
    points=np.array(votes)
    if np.linalg.norm(points[:,None]-points[None,:],axis=2).max()>8.:
        return None
    centre=np.median(points,axis=0)
    if np.linalg.norm(centre-wide)>5.:
        return None
    return dict(centre_nm=centre,score=min(scores))


def locate(reference,after,ab,anchors=(),*,wide_position=None):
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
                raise TargetLost('Particle and field registrations disagree')
            match,method=local,'reciprocal_local'
            if close:
                match=dict(centre_nm=centre-.5*mismatch,score=min(local['score'],field['score']))
                method='reciprocal_midpoint'
        else:
            match,method=local,'local+field'
    elif local or field:
        match,method=(local,'local') if local else (field,'field')
    else:
        match,method=corroborate(anchors,view,px,angle,offset),'prior_fields'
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
                        and independent and independent['score']>=.35
                        and np.linalg.norm(patch-independent['centre_nm'])<=max(2.,2*px)):
                    match=dict(centre_nm=patch,score=score)
                    method='reciprocal_patch'
        if match is None and wide_position is not None:
            match=arrival_consensus(before,view,px,angle,offset,anchors,wide_position)
            method='wide_consensus'
        if match is None:
            raise TargetLost('Original particle could not be registered')
    position=np.asarray(match['centre_nm'])
    if not np.isfinite(position).all() or np.linalg.norm(position-offset)>45.:
        raise TargetLost('Motion exceeds the registration range')
    return position,method,match.get('score')


class ProbeLock:
    def __init__(self,m,out,reference,df,radius,optics):
        self.m,self.out,self.reference,self.df=m,out,reference,df
        self.optics,self.radius=optics,radius
        self.history=[]
        self.anchors=[]
        self.follow=False
        self.recovered=None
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

    def verify(self,reason,*,wide_position=None):
        m,o=self.m,self.m.optics
        before,px,offset,mag,angle=self.reference
        ab=self.angle()
        record=dict(reason=reason,tilt_deg=np.degrees(ab).tolist(),accepted=False)
        self.history.append(record)
        index=len(self.history)
        try:
            observe('target_check',reason=reason)
            survey(m,self.optics['profiles'][150],intensity=.65 if mag<46000 else .62,
                   focus=self.df*1e-9)
            set_mag(m,mag)
            # No reuse of a preflight after a change of illumination.
            sequence=SearchSeries() if self.follow else None
            a,scale,info=acquire(m,len(before),series=sequence)
            measured_at=time.monotonic()
            np.save(self.folder/f'field-{index}.npy',a)
            if not np.isclose(scale,px):
                raise TargetLost('Verification changed the survey scale')
            if wide_position is not None:
                if reason!='beta_arrival' or not self.follow:
                    raise TargetLost('Unexpected wide-field confirmation')
                record['wide_position_nm']=np.asarray(wide_position).tolist()
            pos,method,score=locate(self.reference,a,ab,self.anchors,wide_position=wide_position)
            # Keep the original template within its search radius even when
            # the optics are slow and a long alpha series accumulates drift.
            if self.follow and reason in ('alpha_interval','signal_loss') and (
                    np.linalg.norm(pos-offset)>17. or np.linalg.norm(pos)>30.):
                stage=m.specimen.stage
                previous=stage.position
                aim=offset*.4
                step=(pos-aim)/.85
                move_nm(m,*np.where(abs(step)>4.,step,0.))
                current=stage.position
                delta=1.e9*np.array([current.x-previous.x,current.y-previous.y])
                predicted=pos-.85*delta
                record.update(before_xy_nm=pos.tolist(),xy_readback_nm=delta.tolist())
                a,scale,info=acquire(m,len(before),series=sequence)
                measured_at=time.monotonic()
                np.save(self.folder/f'field-{index}-xy.npy',a)
                if not np.isclose(scale,px):
                    raise TargetLost('Magnification changed after XY correction')
                pos,method,score=locate(self.reference,a,ab,self.anchors)
                if np.linalg.norm(pos-predicted)>max(12.,.3*np.linalg.norm(delta)):
                    raise TargetLost('Inconsistent target after XY correction')
            record.update(method=method,score=score,position_nm=pos.tolist(),camera=info,
                          displacement_nm=(pos-offset).tolist())
            observe('target_found',image=a,position=pos,drift=pos-offset,method=method)
            fresh_screen(m)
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
            for i in range(2):
                im,unit=flu(m,.15,512)
                try:
                    center,r,ast,edge=footprint(im,unit,self.radius)
                except TargetLost:
                    np.save(self.folder/f'footprint-{index}-{i}.npy',im)
                    raise
                record.setdefault('contours',[]).append(edge)
                if edge!='standard':
                    np.save(self.folder/f'footprint-{index}-{i}.npy',im)
                delta=target-center
                error=float(np.linalg.norm(delta))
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
            if method not in ('prior_fields','reciprocal_patch','wide_consensus'):
                self.anchors.append((untilt_field(a,ab,angle,shear=True),pos.copy()))
                self.anchors=self.anchors[-5:]
            if reason in ('signal_loss','beta_arrival','final_identity'):
                self.recovered=(measured_at,(pos-offset).tolist())
            observe('target_verified',error=error,change=difference)
        except Exception as exc:
            record['failure']=str(exc)
            raise
        finally:
            (self.folder/'checks.json').write_text(json.dumps(self.history,indent=2,default=float))
