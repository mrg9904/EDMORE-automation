"""Local Titan 300 challenge solution. Never access the simulator configuration here."""
from pathlib import Path
import sys
import json
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from nanobeam import IMG,point,xy,condense,aperture,set_mag
    from microscope import acquire, StagePosition, blanker, observe, move_nm, preflight
    from targets import centre, optical_centre, matrix, relock
    from rocking import tilt, calibrate, series, NoDiffraction
    from orientation import peaks, project, reflections, intersections, index, index_mixture, follow_beam
    from eucentric import adjust
    from screen_focus import autofocus, focus_target
    from diffraction_alignment import align_diffraction
    from lens_drift import magnification_walk, update_position, delayed_exposure
    from probe_lock import ProbeLock, prealign, fresh_screen
    from illumination import calibrate_hole, survey, steer
finally:
    sys.path.pop(0)

def reset(m):
    m.detectors.screen.insert()
    o=m.optics
    o.projector_mode=IMG
    o.deflectors.beam_shift=point([0,0])
    o.deflectors.image_shift=point([0,0])
    o.stigmators.condenser_stigmator=point([0,0])
    aperture(m,150)
    o.spot_size_index=1
    o.intensity=.62
    o.focusing.tem.defocus=0.

def orient(m,out,sample,df,size,limit=None,short_method=None,correct_optics=False,
           follow_initial=False,adaptive=False,*,early=None,reference=None):
    start=time.perf_counter()
    o=m.optics
    # Blank the column for a screen cycle before condensing. Keep the
    # fluorescent screen inserted throughout the diffraction series.
    # Initial aperture calibration opens the beam after its first level
    # is configured. A previously verified profile skips that calibration.
    fresh_screen(m,hold=early is not None and 50 not in early['profiles'])
    radius=21 if sample.startswith('nanotubes') else 17 if size<20 else 23
    observe("condense", radius=radius)
    calibration={}
    lock=None
    if early is not None:
        lock=ProbeLock(m,out,reference,df,radius,early)
        actual_radius=lock.prepare()
        proj,tau,initial_tilt=early['proj'],early['tau'],early['initial']
        aligned=True
        calibration.update(prealigned=True)
    else:
        actual_radius=condense(m,radius,compact=adaptive)
        observe("calibrate")
        proj,tau=calibrate(m,adaptive_log=calibration) if adaptive else calibrate(m)
        observe("calibrated", tau=tau)
        initial_tilt=tau.copy()
        aligned=False
        if correct_optics:
            proj,tau,aligned=align_diffraction(m,out,proj,tau,df,radius,compact=adaptive)
    survey_tilt=tau if early is not None else initial_tilt
    offset=survey_tilt*df*.001 if aligned or df < -10000 else np.zeros(2)
    if not aligned and np.any(offset):
        o.deflectors.beam_shift=point(xy(o.deflectors.beam_shift)+offset*1e-9)
    np.save(out/'cal.npy',[proj,tau])
    if adaptive:
        calibration.update(seconds=time.perf_counter()-start,verified=bool(aligned))
        (out/'calibration.json').write_text(json.dumps(calibration,indent=2))
    t0=time.perf_counter()
    options=dict(lock=lock) if lock is not None else {}
    short = short_method(m,out,proj,tau,**options) if short_method is not None else None
    method='rocking'
    if short is None:
        goal,last,vec,chosen,mat,uvw = full_scan(m,out,sample,proj,tau)
    elif adaptive:
        goal,last,vec,chosen,mat,uvw,method = short
    else:
        goal,last = short
        method='zones'
        mat,uvw = 'MgO',np.array([0,0,1])
        vec=chosen=np.empty((0,4))
    pole=goal.copy()
    # Keep the optical pole even if post-alignment verification failed
    # and indexing used the original measured beam. A failed check must
    # never add the illumination error to an already indexed stage tilt.
    optical=adaptive and not follow_initial
    residual=np.zeros(2) if optical else (initial_tilt.copy() if follow_initial else tau.copy())
    if limit is not None and not optical:
        residual*=min(1.,limit/max(np.linalg.norm(residual),1e-9))
        goal=follow_beam(pole,residual)
    observe("indexed", mat=mat, uvw=uvw, used=len(chosen), goal=goal, pole=pole, residual=residual,
            short=method!='rocking',method=method,optical=optical)
    if method=='tracked_alpha':
        final=lock.angle()
    else:
        for step in np.linspace(last,goal,int(np.linalg.norm(goal-last)/.03)+2)[1:-1]:
            tilt(m,step)
        final=tilt(m,goal,True)
    if correct_optics and np.linalg.norm(final-goal)>.0002:
        raise ValueError('Final stage readback outside tolerance')
    observe("tilted", actual=final)
    print('target',np.degrees(goal),'actual',np.degrees(final))
    recovery={}
    if lock is not None and lock.recovered is not None:
        measured,delta=lock.recovered
        recovery=dict(recovered_offset_nm=delta,recovery_age_s=time.monotonic()-measured)
        if method=='tracked_alpha':
            recovery['focus_correction_nm']=lock.focus_correction_nm
            recovery['arrival_check']=len(lock.history)
            recovery['arrival_tilt_rad']=np.radians(lock.history[-1]['tilt_deg']).tolist()
            if lock.xy_move:
                when,step=lock.xy_move
                recovery['last_xy']=dict(step_nm=step,age_s=measured-when)
    # A verified illumination axis applies to both projector modes. Keep its
    # actual readback through the final exposure, including the measured residual.
    imaging_tilt=(early['setting'] if early is not None and optical else
                  residual-initial_tilt-(tau if aligned else 0))
    return dict(alpha_beta_rad=final.tolist(),vectors=vec.tolist(),used=chosen.tolist(),
                phase=mat,uvw=uvw.tolist() if uvw is not None else None,
                method=method,orientation_s=time.perf_counter()-t0,
                pole_rad=pole.tolist(),residual_mrad=residual.tolist(),optical_target=optical,
                tilt_mrad=initial_tilt.tolist(),optics_aligned=aligned,
                survey_tilt_mrad=survey_tilt.tolist(),
                imaging_setting_mrad=imaging_tilt.tolist(),
                beam_radius_nm=actual_radius,offset_nm=offset.tolist(),**recovery)


def full_scan(m,out,sample,proj,tau):
    p=np.arange(88)*2*np.pi/88
    sweep=.106*np.stack([np.cos(p),np.sin(p)],1)
    if sample.startswith(('Au','FeOx','needles','nanotubes')):
        sweep*=1.55
    folder=out/'series'
    observe("sweep", radius=np.linalg.norm(sweep[0]), count=len(sweep))
    ab=series(m,folder,sweep,t=6 if sample.startswith('nanotubes') else 2)
    spots=[peaks(np.load(folder/f'{i}.npy'),.295,proj,tau) for i in range(len(ab))]
    rows=project(spots,ab,tau)
    np.save(out/'rows.npy',rows)
    vec=reflections(rows)
    observe("vectors", spots=len(rows), count=len(vec))
    print('vectors',len(vec),vec[:5])
    mat={'Au':'Au','FeOx':'Fe2O3','MgO':'MgO','Ag':'Ag','nanotubes':'graphite',
         'needles':'ZnO'}[sample.split('_')[0]]
    try:
        if sample.endswith('_powder'):
            mat,goal,chosen,uvw,R=index_mixture(vec)
        else:
            goal,chosen,uvw,R=index(vec,mat)
        print('indexed',mat,uvw,len(chosen))
    except ValueError:
        goal,chosen=intersections(vec)
        mat,uvw=None,None
    return goal,ab[-1],vec,chosen,mat,uvw

def run(microscope,sample,out_dir):
    return align(microscope,sample,out_dir)


def select_magnification(reference_mag, size, result, available):
    """Keep a wider field for extended objects and uncertain registration."""
    check=result.get('relock',{})
    if reference_mag < 94000 or not 0 < size <= 35:
        return 660000,'wide survey or large object'
    if not result['optics_aligned'] or not check.get('accepted') or not check.get('hold_tilt'):
        return 660000,'unverified optics or position'
    delta=np.linalg.norm(np.subtract(check['measured_nm'],check['expected_nm']))
    if not (check['score']>=.25 and delta<14 and np.linalg.norm(check['lead_nm'])<7):
        return 660000,'registration or drift margin'
    return (830000,'compact and tracked') if 830000 in available else (660000,'830 kx unavailable')


class FinalExposure:
    """One protected BM-Ceta acquisition after any long screen readout."""
    def __init__(self,motion,registered_at):
        self.motion=motion
        self.registered_at=registered_at

    def exposure(self,m,size,max_exposure):
        start=time.monotonic()
        info=preflight(m,size,max_exposure)
        now=time.monotonic()
        revised=delayed_exposure(self.motion,now-self.registered_at,now-start)
        if revised is None:
            return info
        previous=np.asarray(self.motion['exposure_lead_nm'])
        shift=revised-previous
        optical_centre(m,matrix(84.21-90)@shift)
        self.motion.update(initial_lead_nm=previous.tolist(),screen_elapsed_s=now-start,
                           screen_step_nm=shift.tolist(),exposure_lead_nm=revised.tolist())
        observe('screen_drift',seconds=now-start,shift=shift)
        # Never use the old dose estimate at a new projector setting.
        current=preflight(m,size,max_exposure)
        current['prior_check']=info
        return current

    def record(self,img,info):
        info.update(detector='BM-Ceta',peak_counts=float(np.max(img.data)))


def screen_illumination(m):
    """Find sufficient flux on the inserted screen without over-spreading."""
    m.detectors.screen.insert()
    options=[]
    for intensity in (.59,.62,.65):
        if intensity!=.59:
            m.optics.intensity=intensity
        current=m.detectors.screen.measure_current()
        if not np.isfinite(current) or current<0:
            raise ValueError('Invalid screen current')
        options.append((current,intensity))
        if current>=4.e-13:
            break
    best=max(options,key=lambda q:q[0])
    if best!=options[-1]:
        m.optics.intensity=best[1]
    return dict(selected=best[1],probes=options)


def next_field(m, reference, out, existing):
    """Preserve a failed empty survey, then leave its field with optics reset."""
    root=out.resolve()
    files=[f for pattern in ('series','cal.npy','calibration.json','probe',
                            'zones.json','search_camera.json','search[0-9]*.npy',
                            'search[0-9]*.png','wide.npy','wide[0-9]*.png','track[0-9]*.npy')
           for f in root.glob(pattern)]
    if any(f.name in existing or f.resolve().parent!=root or f.is_symlink() for f in files):
        raise ValueError('A previous run already used this output directory')
    failed=root/'no_signal'
    failed.mkdir(exist_ok=False)
    for f in files:
        f.rename(failed/f.name)
    ab=m.specimen.stage.position
    start=np.array([ab.a,ab.b])
    for step in np.linspace(start,np.zeros(2),int(np.linalg.norm(start)/.03)+2)[1:-1]:
        tilt(m,step)
    if np.linalg.norm(tilt(m,np.zeros(2),True))>.0002:
        raise ValueError('Tilt readback before a fresh survey outside tolerance')
    # Use one survey width and allow for stage under-travel. Z is retained.
    width=max(640.,len(reference[0])*reference[1])
    observe('empty_field',width=width)
    move_nm(m,1.12*width,0.)


def align(microscope,sample,out_dir,limit=None,check_position=False,
          final_mag=660000, image_size=1024, short_method=None,correct_optics=False,
          hold_tilt=False,screen_height=False,follow_initial=False,adaptive=False,tracked=False):
    # Process CPU excludes the separate Twin. Wall times include all client
    # calls and are segmented without inserting delays or extra exposures.
    profile={}
    tick=time.perf_counter(),time.process_time()
    def mark(phase):
        nonlocal tick
        end=time.perf_counter(),time.process_time()
        entry=profile.setdefault(phase,dict(wall_s=0.,client_cpu_s=0.))
        entry['wall_s']+=end[0]-tick[0]
        entry['client_cpu_s']+=end[1]-tick[1]
        tick=end
    m=microscope
    out=Path(out_dir)
    out.mkdir(exist_ok=True,parents=True)
    reset(m)
    if limit is not None:
        m.optics.deflectors.beam_tilt=point([0,0])
    m.specimen.stage.absolute_move(StagePosition(z=0.))
    early=None
    if adaptive and correct_optics:
        early=prealign(m,out)
        mark('initial_optical_alignment')
    observe("height",screen_first=screen_height)
    height=adjust(m,out,precise=True,screen_first=screen_height,joint=adaptive,enter_search=True)
    mark('initialization_and_height')
    if early is not None:
        fresh_screen(m,hold=150 not in early['profiles'])
        broad=calibrate_hole(m,out,early['profiles'],150)
        survey(m,broad)
        mark('aperture_imaging')
    existing={f.name for f in out.iterdir()}
    for attempt in range(2):
        observe("search")
        if tracked:
            from eucentric import _return_alpha
            stage=m.specimen.stage
            for a in np.linspace(stage.position.a,0.,6)[1:]:
                _return_alpha(stage,a)
        elif np.linalg.norm(tilt(m,[0,0],True))>.0002:
            raise ValueError('Search tilt outside tolerance')
        df,size,reference=centre(m,sample,out)
        reference_time=time.monotonic()
        mark('survey_and_center')
        shift=xy(m.optics.deflectors.image_shift)
        try:
            result=orient(m,out,sample,df,size,limit,short_method,correct_optics,follow_initial,adaptive,
                          early=early,reference=reference)
            if 'recovery_age_s' in result:
                reference_time=time.monotonic()-result['recovery_age_s']
        except NoDiffraction:
            if tracked or not adaptive or attempt:
                raise
        else:
            break
        finally:
            if early is not None:
                survey(m,broad)
            else:
                reset(m)
                if correct_optics:
                    m.optics.deflectors.beam_tilt=point([0,0])
            mark('optics_diffraction_and_tilt')
        next_field(m,reference,out,existing)
    result['empty_surveys']=attempt
    if tracked:
        result['geometric_focus_nm']=result['focus_correction_nm']
        result['screen_focus']=autofocus(m,out,result['geometric_focus_nm'])
        result['focus_setpoint_nm']=focus_target(result['screen_focus'])
        result['focus_correction_nm']=result['screen_focus'].get('measured_nm',result['geometric_focus_nm'])
        mark('screen_focus')
    if check_position:
        observe("relock",hold_tilt=hold_tilt)
    corrected=relock(m,reference,df,result,out,hold_tilt=hold_tilt,
                     reference_time=reference_time,predict=adaptive,
                     shared_optics=early is not None) if check_position else None
    registered_at=time.monotonic()
    if tracked and (corrected is None or not result['relock']['accepted']):
        raise ValueError('Original target not verified at final angle')
    mark('registration_and_drift')
    result.update(height=height,size_nm=size)
    if adaptive:
        available=[v.nominal for v in m.optics.magnification.available_values]
        final_mag,reason=select_magnification(reference[3],size,result,available)
        result.update(final_mag=final_mag,magnification_reason=reason)
        if corrected is not None and result['relock']['accepted']:
            before,px,_,mag,_=reference
            walk=magnification_walk(mag,len(before)*px/2,final_mag)
            corrected=corrected+walk
            result['relock']['lens_nm']=walk.tolist()
    (out/'orientation.json').write_text(json.dumps(result,indent=2))
    observe("hrtem", mag=final_mag, size=image_size,lens=result.get('relock',{}).get('lens_nm'))
    if tracked:
        # Keep the camera protected while changing the image scale. Measure
        # the new illumination only after the final settings are in place.
        blanker(m).blank()
        m.detectors.screen.insert()
    set_mag(m,final_mag)
    if early is not None:
        # The same calibrated beam tilt is already active for the held view.
        steer(m.optics.deflectors,'beam_tilt',np.asarray(result['imaging_setting_mrad'])*1e-3)
    elif limit is not None:
        m.optics.deflectors.beam_tilt=point(result['imaging_setting_mrad'],1e-3)
    m.optics.intensity=.59
    if corrected is None:
        m.optics.deflectors.image_shift=point(matrix(84.21-90)@shift)
        corrected=np.array(result['offset_nm'])
    optical_centre(m,matrix(84.21-90)@corrected)
    if not result.get('screen_focus',{}).get('accepted'):
        m.optics.focusing.tem.defocus=result.get('focus_setpoint_nm',-57.7)*1.e-9
    if tracked:
        blanker(m).unblank()
    # A large off-axis condenser offset can leave the high-magnification
    # field dark. Broaden on the screen before the normal camera preflight.
    illumination=screen_illumination(m)
    mark('imaging_setup')
    timing={}
    motion=result.get('relock',{}).get('motion')
    if motion is not None:
        # Limit a forecast to less than half the selected field.
        motion['forecast_limit_nm']=32. if final_mag>=830000 else 40.
    exposure=FinalExposure(motion,registered_at) if tracked and motion else None
    a,px,info=acquire(m,image_size,max_exposure=8,timing=timing,series=exposure)
    mark('preflight_and_capture')
    info['illumination']=illumination
    if px>.2:raise ValueError('Insufficient sampling for HRTEM')
    np.save(out/'hrtem.npy',a)
    # The specimen keeps drifting during camera readout. Update image
    # shift only after saving the unmodified image. Keep both tilts fixed.
    if adaptive and motion:
        elapsed=time.monotonic()-registered_at
        original=np.asarray(motion['exposure_lead_nm'])
        step=update_position(motion,elapsed,original)
        if np.any(step):
            optical_centre(m,matrix(84.21-90)@step)
        motion.update(capture_s=elapsed,readout_step_nm=step.tolist())
        result['relock']['lead_nm']=(original+step).tolist()
        (out/'orientation.json').write_text(json.dumps(result,indent=2))
    observe("saved", image=a, px=px,motion=motion)
    mark('save_and_update')
    (out/'frame.json').write_text(json.dumps(dict(px_nm=px,camera=info,mag=final_mag,
                                                  timing=timing,profile=profile),indent=2))
    return dict(images=[str(out/'hrtem.npy')],**result)

