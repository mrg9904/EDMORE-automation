"""English observation layer for the Twin. No extra stage moves or exposures."""
import math
from pathlib import Path
import numpy as np

STAGES = ['Load and pre-align', 'Set alpha eucentric height', 'Find and centre the target',
          'Verify the probe on target', 'Survey diffraction', 'Refine the zone axis',
          'Measure focus and check the target', 'Record HRTEM', 'Evaluate the result']
TABS = ['Setup', 'Height', 'Search', 'Probe', 'Survey', 'Zone axis', 'Relock', 'HRTEM', 'Score']
PROBES = {
    'arrival': 'Check the predicted lattice after tracking to the proposed zone.',
    'arrival_retry': 'Check the pattern again after realigning the probe.',
    'alpha_probe': 'Measure the response of opposite reflections at fixed beta.',
    'lattice_check': 'Verify a weaker lattice using a different alpha angle.',
    'independent_pair': 'Check a second, non-parallel reflection at its predicted alpha angle.',
    'balance': 'Find the angle where the opposite reflections have equal intensity at fixed beta.',
    'signed_bragg': 'Check which member of an independent pair is brighter on each side of its crossing.',
    'harmonic_return': 'Confirm that the original row of reflections returns at the starting tilt.',
    'survey': 'Sample a distinct orientation for lattice indexing.',
    'initial': 'Check which opposite reflections are visible near the predicted axis.',
    'approach': 'Move closer to the predicted zone without a large jump.',
    'probe': 'Measure how opposite reflections respond to a small tilt.',
    'bracket': 'Locate the two intensity maxima on opposite sides of Bragg excitation.',
    'verify': 'Check the refined orientation against a new exposure.',
    'verify_residual': 'Retain the next small correction only if the intensity balance improves.',
    'bragg': 'Sample a predicted Bragg maximum to constrain a weak reflection.',
    'fill': 'Fill a missing view because the sparse fit was inconclusive.',
    'reference_check': 'Check whether a previously strong orientation still diffracts.',
    'recovery_verify': 'Compare reflection positions with the original particle at the same tilt.',
}

def vec(values, digits=2):
    return '('+', '.join(f'{float(v):+.{digits}f}' for v in values)+')'

def angles(ab):
    a,b=np.degrees(ab)
    return f'alpha {a:+.3f} deg, beta {b:+.3f} deg'

def norm(x):
    return float(np.linalg.norm(x))

class Monitor:
    """Forward the original SDK operations, including their return values."""
    groups={'service','autoscript','server','configuration','vacuum','column_valves','optics',
            'deflectors','magnification','focusing','tem','camera_length','stigmators','blanker',
            'aperture_mechanisms','beam_stopper','detectors','screen','specimen','stage','acquisition'}
    methods={'insert','retract','get_value','open','blank','unblank','absolute_move',
             'get_mechanism','acquire_camera_image','acquire_camera_image_advanced','measure_current'}
    def __init__(self, target, guide, path=''):
        self.__dict__.update(obj=target,g=guide,path=path)
    def __getattr__(self, key):
        obj=getattr(self.obj,key)
        path=(self.path+'.'+key).lstrip('.')
        if key in self.groups:
            return Monitor(obj,self.g,path)
        if key not in self.methods or not callable(obj):
            return obj
        def execute(*args,**kwargs):
            if key in ('acquire_camera_image','acquire_camera_image_advanced'):
                self.g.finish_tilt()
                if self.g.step==8 and key.endswith('advanced'):
                    self.g.busy('Acquiring the BM-Ceta HRTEM image. The Twin is computing the high-resolution frame.')
            value=obj(*args,**kwargs)
            if key=='get_mechanism':
                return Monitor(value,self.g,'C2')
            self.g.called(path,args,value,self.obj)
            return value
        return execute
    def __setattr__(self, key, value):
        setattr(self.obj,key,value)
        self.g.setting(self.path+'.'+key,value)

class Narration:
    def init_trace(self):
        self.step=0
        self.last={}
        self.screen=None
        self.blank=False
        self.diff=False
        self.mag=0
        self.cl=0
        self.moves=[]
        self.shot=None
        self.shot_count=0
        self.pair_name='coarse'
        self.aligned=False
        self.checks=0
        self.relock_n=0
        self.checking_illumination=False
        self.c2_hole=None
        self.current=None
        self.indexed=False
        self.target_selected=False
    def phase(self,n):
        if n!=self.step:
            self.finish_tilt()
            self.step=n
            self.log(f'\n  =====  {n}/9   {STAGES[n-1].upper()}  =====')
    def finish_tilt(self):
        if not self.moves: return
        stage=self.moves[-1]
        p=stage.position
        count=len(self.moves)
        self.moves=[]
        why=('Put the estimated zone axis on the optical axis.' if self.indexed else
             'Test the proposed orientation with a new diffraction view.' if self.step==6 else
             'Bring a new set of lattice planes into diffraction.')
        self.say(f'Tilt to {angles((p.a,p.b))}.',why,
                 extra=f'{count} stage command'+('s' if count!=1 else '')+' | final readback')
    def called(self,path,args,value,owner):
        say=self.say
        if path.endswith('configuration.get_value'):
            key=args[0]
            if key=='twin.holdertype=DoubleTilt':
                say('Select the double-tilt holder.','Use both alpha and beta to reach the crystal orientation.')
            elif key=='twin.holder=in':
                say('Insert the holder.','Seat the specimen in the simulated microscope column.')
            elif key.startswith('twin.msample='):
                say(f'Load {self.label}.','Find one isolated crystal for the alignment demo.')
            elif key.startswith('twin.state=') and 'betaZ_um' in key:
                import json
                offset=float(json.loads(key.split('=',1)[1])['betaZ_um'])
                say(f'Set the simulated beta height offset to {offset:+g} um.',
                    'Test whether tracking can follow the particle without knowing this offset.'
                    if offset else 'Use the shared eucentric height for the standard challenge.')
            elif key.startswith('twin.randomize='):
                say(f"Apply the challenge start conditions (seed {key.split('=')[1]}).",
                    'Test recovery from unknown height and optical offsets.')
        elif path=='vacuum.column_valves.open':
            say('Open the column valves after vacuum is ready.','Allow electrons to reach the specimen.')
        elif path=='optics.beam_stopper.retract':
            say('Retract the beam stop.','Keep the central beam visible for calibration.')
        elif path in ('optics.blank','optics.unblank','optics.blanker.blank','optics.blanker.unblank'):
            self.blank=path.endswith('.blank')
            if self.blank:
                if self.step==3:self.phase(4)
                say('Blank the beam.','Protect the camera and specimen while changing the optical settings.')
            else:
                say('Unblank the beam.', 'Illuminate the screen for beam alignment.' if self.step==4 else
                    'Illuminate the specimen for imaging.')
        elif path in ('detectors.screen.insert','detectors.screen.retract'):
            down=path.endswith('.insert')
            if down==self.screen:
                if self.blank and not down:
                    say('Confirm the screen is raised.','Start the screen cycle with the beam blanked.')
                return
            self.screen=down
            if self.step==8 and down:self.checking_illumination=True
            if down:
                why=('Use Flucam to measure the illumination.' if self.c2_hole or self.step in (1,4,5,6) else
                     'Check the illumination before exposing BM-Ceta.')
                say('Lower the fluorescent screen.',why)
            else:
                why=('Cycle the screen with the beam blanked.' if self.blank else
                     'Start with a clear imaging path.' if self.step==1 else
                     'Read the tilt pair on BM-Ceta. The screen is no longer needed.' if self.step==2 else
                     'Clear the path to BM-Ceta for the approved exposure.')
                say('Raise the fluorescent screen.',why)
        elif path=='detectors.screen.measure_current':
            self.current=value*1e12
            if self.step==8 and self.checking_illumination:
                say(f'Measure {self.current:.2f} pA on the screen.',
                    'Confirm enough illumination for a high-resolution exposure.')
                self.checking_illumination=False
        elif path=='specimen.stage.absolute_move':
            cmd=args[0]
            if self.step==1 and cmd.z is None:
                p=owner.position
                say('Move to the initial field and tilt the stage.','Start from the randomized specimen position.',
                    extra=angles((p.a,p.b)))
            elif cmd.z is not None:
                if self.step==1:
                    say('Set stage Z to 0 um.','Establish a reference before measuring height.')
                # The controller reports each remaining Z correction with its readback.
            elif cmd.a is not None or cmd.b is not None:
                if self.step in (5,6):
                    self.moves.append(owner)
                else:
                    p=owner.position
                    say('Tilt to '+angles((p.a,p.b))+'.',
                        'Measure image motion across a known change in tilt.' if self.step==2 else
                        'Return alpha to zero while holding beta fixed.')
        elif path.startswith('acquisition.acquire_camera_image'):
            self.shot_count+=1
            advanced=path.endswith('advanced')
            self.shot=value.data
            if self.step==7 and advanced:
                self.relock_n+=1
                say('Acquire a BM-Ceta image at the final tilt.' if self.relock_n==1 else
                    'Repeat the BM-Ceta exposure at fixed tilt.',
                    'Match the original survey field after tilting.' if self.relock_n==1 else
                    'Measure drift between two exposures at the same scale.',
                    self.shot,'BM-Ceta | held tilt' if self.relock_n==1 else 'BM-Ceta | drift check')
                self.shot=None
            elif self.step==9:
                say('Acquire a fresh BM-Ceta verification image.',
                    'Let the evaluator check the final field independently.',
                    self.shot,'BM-Ceta | evaluator check')
                self.shot=None
            elif advanced and self.step==8:
                say('Record the high-resolution BM-Ceta image.',
                    'Resolve lattice contrast at the selected orientation.', self.shot,
                    f'BM-Ceta | {self.mag/1000:g} kx | HRTEM')
                self.shot=None
    def setting(self,path,v):
        # Repeated assignments to an unchanged setpoint are not extra display steps.
        say=self.say
        if path=='optics.projector_mode':
            from nanobeam import DIFF
            self.diff=v==DIFF
            val=self.diff
            message=('Switch to diffraction mode.','Measure scattering angles on the fluorescent screen.') if self.diff else (
                'Switch to imaging mode.', 'Observe real-space beam position.' if self.step==4 else 'Locate the specimen in real space.')
        elif path=='optics.magnification.value':
            self.mag=val=int(v.nominal)
            why={2:'Resolve the same specimen texture before and after tilt.',
                 3:'Locate isolated particles.' if val<=94000 else 'Measure the particle centre more precisely.',
                 4:'Keep the probe in view while correcting its position.',
                 7:'Match the original survey scale for registration.',
                 8:'Sample the crystal lattice while keeping the target in view.'}
            message=(f'Set magnification to {val/1000:g} kx.',
                     'Keep the entire beam disc visible during C2 alignment.' if self.c2_hole else
                     why.get(self.step,'Set the image field of view.'))
        elif path=='optics.camera_length.value':
            self.cl=val=round(v.nominal*1000,3)
            message=(f'Set camera length to {val:g} mm.','Separate beam tilt from projector offset across camera lengths.')
        elif path=='optics.focusing.tem.defocus':
            val=round(v*1e9,3)
            why=('Approach Scherzer focus from the same side as the focus measurement.'
                 if self.step==7 and getattr(self,'focus_ready',False) and abs(val)<2000 else
                 'Target the calibrated Scherzer setting for phase contrast.' if self.step==8 else
                 'Reset focus before changing imaging conditions.' if abs(val)<.01 else
                 'Enhance specimen texture for tilt registration.' if self.step==2 else
                 'Match the focus of the reference image.' if self.step==7 else
                 'Increase edge contrast to locate the particle.')
            message=(f'Set defocus to {val:+.1f} nm.',why)
        elif path=='optics.intensity':
            val=round(v,7)
            message=(f'Set condenser intensity to {v:.4f}.',
                     'Measure beam motion as the illumination changes.' if self.c2_hole else
                     'Narrow the illuminated area around the particle.' if self.step in (4,5,6) and v<.56 else
                     'Set the beam width for a uniform imaging field.')
        elif path=='optics.spot_size_index':
            val=v
            message=(f'Select spot size {v}.','Set the illumination current for '+('nano-beam diffraction.' if v==5 else 'imaging.'))
        elif path=='C2.aperture':
            val=v.name
            self.last.pop('C2.position',None)
            message=(f'Select the {val} um C2 aperture.',
                     'Limit the illumination cone for diffraction.' if val=='50' else 'Establish the imaging illumination.')
        elif path=='C2.position':
            val=tuple(round(q*1e6,4) for q in (v.x,v.y))
            message=(f'Move the C2 aperture to {vec(val,2)} um.',
                     'Test or correct the aperture position with beam shift held fixed.' if self.c2_hole else
                     'Restore the measured position for this aperture.')
        elif path.startswith('optics.deflectors.') or path=='optics.stigmators.condenser_stigmator':
            k=path.split('.')[-1]
            unit=1000 if k=='beam_tilt' else 1 if k=='condenser_stigmator' else 1e9
            val=tuple(round(q*unit,6) for q in (v.x,v.y))
            label={'beam_shift':'beam shift','image_shift':'image shift','beam_tilt':'beam tilt',
                   'condenser_stigmator':'condenser stigmation'}[k]
            target=vec(val,3 if unit!=1e9 else 1)+{1:'',1000:' mrad',1e9:' nm'}[unit]
            if norm(val)<1e-6:
                message=(f'Reset {label}.','Clear the previous setting before the next measurement.')
            else:
                why={'beam_tilt':'Cancel the measured illumination tilt.',
                     'image_shift':'Centre the direct spot on the screen.' if self.diff else
                     'Keep the target centred without another mechanical move.',
                     'beam_shift':'Keep illumination on the target after projector correction.' if self.diff else
                     'Place the probe on the registered target.' if getattr(self,'checking_target',False) else
                     'Bring the beam footprint back to the screen centre.',
                     'condenser_stigmator':'Make the illumination footprint more circular.'}[k]
                message=(f'Set {label} to {target}.',why)
        else:return
        if self.last.get(path)==val:return
        self.last[path]=val
        say(*message)

    def __call__(self,event,**d):
        say=self.say
        phase=self.phase
        if event=='prealign':
            say('Start broad-beam alignment.','Correct the beam tilt before measuring height or selecting a particle.')
        elif event=='c2_start':
            self.c2_hole=d['hole']
            say(f"Centre the {self.c2_hole} um C2 aperture on Flucam.",
                'Minimise beam motion between two condenser intensities.')
        elif event=='c2_disc':
            why={'prepare':'Place the full disc within the field before measuring beam walk.',
                 'baseline':'Measure the initial displacement at fixed beam shift.',
                 'probe0':'Measure how the disc responds to aperture motion in X.',
                 'probe1':'Measure how the disc responds to aperture motion in Y.',
                 'verify':'Measure the residual displacement after moving the aperture.'}
            say(f"Measure the disc centre at intensity {d['level']:.4f}.",why[d['label']],
                d['image'],f"Flucam | C2 {d['hole']} um",'Centre '+vec(d['pos'])+' nm')
            self.shot=None
        elif event=='c2_aligned':
            say(f"Verify the {d['hole']} um C2 aperture.",
                'Save this aperture position for the rest of the run.',
                extra=f"Beam walk {d['before']:.2f} to {d['after']:.2f} nm")
        elif event=='c2_end':
            self.c2_hole=None
        elif event=='height':
            phase(2)
        elif event=='pair':
            self.pair_name={'coarse':'coarse','fine':'fine','check':'repeat','verify':'verification'}[d['label']]
            say('Select the '+self.pair_name+' tilt pair.',
                'Reverse alpha to verify height at fixed beta.' if d['label']=='verify' else
                'Increase sensitivity with a wider alpha range.' if d['label']=='fine' else
                'Estimate height from a small alpha tilt with beta fixed.')
        elif event=='preflight':
            self.checks+=1
            info=d['info']
            say(f"Check {self.checks}: measure {info['current_A']*1e12:.2f} pA and inspect the Flucam image.",
                'Check beam coverage and peak dose before BM-Ceta exposure.',self.shot,
                'Flucam | exposure check',f"Limit estimate {info['upper_rate']:.1f} e/px/s | exposure {info['exposure_s']:.3f} s")
            self.shot=None
        elif event=='height_frame':
            tag='before' if d['label'].endswith('before') else 'after'
            p=d['position']
            info=d.get('camera',{})
            say(f"Capture the {self.pair_name} image {tag} tilt on {d['detector']}.",
                'Save a reference for displacement measurement.' if tag=='before' else
                'Measure how far the same features moved.',
                d['image'],d['detector']+' | '+tag+' tilt',angles((p.a,p.b))+self.reuse(info))
            self.shot=None
        elif event=='estimate':
            v=d['pair']
            say(f"Register the tilt pair. Height error {v['height_nm']:+.2f} nm.",
                'Convert lateral movement into a signed Z correction.',
                extra=f"Shift {vec(v['shift_px'])} px | correlation {v['correlation']:.3f}")
        elif event=='height_move':
            say(f"Adjust stage Z by {-d['correction']:+.2f} nm.",
                'Reduce lateral motion when tilting the sample.',
                extra=f"Z readback {d['value']*1e6:+.4f} um"+(' | joint fit' if d.get('joint') else ''))
        elif event=='search':
            self.target_selected=False
            phase(3)
        elif event=='survey':
            say(f"Set a {d['limit']:g} nm centring threshold at {d['mag']/1000:g} kx.",
                'Choose when to stop mechanical XY corrections.')
        elif event=='particle':
            p=d['target']
            self.target_selected=p is not None
            extra=f"{d['count']} candidate"+('' if d['count']==1 else 's')+f" | {d['usable']} usable"+self.reuse(d.get('camera',{}))
            if p is not None:
                extra+=f" | offset {norm(p.xy-d['mid'])*d['pixels']:.1f} nm"
                target='ZnO needle' if self.material=='ZnO' else f'{p.diameter_nm:.1f} nm Au particle'
                say(f"Acquire a BM-Ceta survey and select a {target}.",
                    'Use the orange outline to measure the offset from the cyan cross.',
                    Path(d['path']),f'BM-Ceta | {self.material} selection',extra)
            else:
                say('Acquire a BM-Ceta survey. No suitable particle found.',
                    'Find a needle with both tips visible.' if self.material=='ZnO' else
                    'Check a different field for a better isolated target.',Path(d['path']),'BM-Ceta | survey',extra)
            self.shot=None
        elif event=='move':
            self.finish_tilt()
            reason=('Repeat the height measurement on different support texture.' if self.step==2 else
                    'Search a new patch of support.' if self.step==3 and not self.target_selected else
                    'Move the target closer to the field centre.')
            say(f"Move the stage by X {d['dx']:+.1f} nm, Y {d['dy']:+.1f} nm.",
                reason)
        elif event=='tracked_field':
            say('Acquire another BM-Ceta image after the XY move.',
                'Locate both needle tips again and measure their midpoint.' if d['verified_ends'] else
                'Match the target patch and check how much offset remains.',
                d['image'],'BM-Ceta | centring check',
                f"Offset {d['distance_nm']:.1f} nm | correlation {d['score']:.3f}")
            self.shot=None
        elif event=='centered':
            say(f'Store the selected {self.material} target as the reference.',
                'Recognize the same target after tilting.',extra='Offset before image shift '+vec(d['offset'])+' nm')
        elif event=='condense':
            phase(4)
            say(f"Choose a {d['radius']} nm illumination radius.",
                'Concentrate diffraction on the selected particle.')
        elif event=='beam':
            say(f"Image the probe on Flucam. Radius {d['radius']:.1f} nm.",
                'Measure centring error and ellipticity before adjusting the condenser.',d['image'],
                'Flucam | illumination',f"Offset {d['distance']:.2f} nm | half axis difference {d['astig']:.2f} nm")
            self.shot=None
        elif event=='length':
            say(f"Locate the direct spot at {d['cl']*1000:.0f} mm camera length.",
                'Track its position as camera length changes.',d['image'],'Flucam | diffraction (log)',
                'Position '+vec(d['center'],3)+' mrad',diff=True)
            self.shot=None
        elif event=='calibrated':
            say(f"Fit the residual beam tilt {vec(d['tau'],3)} mrad.",
                'Distinguish angular error from a fixed projector shift.')
        elif event=='align_diffraction':
            say(f"Measure {norm(d['center']):.1f} px of direct-spot offset at 295 mm.",
                'Plan separate corrections for beam tilt and pattern position.')
        elif event=='optics_checked':
            v=d['record']
            self.aligned=v['accepted']
            if self.aligned:
                say('Verify the corrected direct spot at three camera lengths.',
                    'Confirm the diffraction origin before indexing.',
                    extra=f"Residual tilt {norm(v['measured_tilt_mrad']):.4f} mrad | offset {norm(v['measured_center_px']):.3f} px")
            else:
                say('Restore the earlier optical settings.',
                    'Use measured offsets because the correction failed verification.',extra=v.get('reason',''))
        elif event=='target_check':
            self.checking_target=True
            say('Reopen the original survey field at fixed tilt.',
                {'before_survey':'Check the same particle after probe setup.',
                 'alpha_interval':'Measure drift during the alpha sweep.',
                 'alpha_recovery':'Confirm the original particle at the intermediate tilt.',
                 'beta_arrival':'Verify the original particle after the beta move.',
                 'weak_arrival':'Check the target before repeating a weak pattern.',
                 'final_identity':'Confirm the particle before high-resolution imaging.'}.get(
                     d['reason'],'Locate the original particle after losing diffraction signal.'))
        elif event=='target_found':
            say('Register the latest beta tracking image against the original survey.' if d.get('tracking_image') else
                'Register a fresh BM-Ceta image against the survey.',
                'Measure the displacement of the original particle.',d['image'],'BM-Ceta | target check',
                'Motion '+vec(d['drift'])+' nm | '+d['method'])
            self.shot=None
        elif event=='footprint':
            say('Measure the probe footprint on Flucam.',
                'Check the beam position against the registered target.',d['image'],'Flucam | probe',
                f"Radius {d['radius']:.2f} nm | position error {d['error']:.2f} nm")
            self.shot=None
        elif event=='direct_weak':
            say('Inspect the direct beam at the current camera length.',
                'Check a weak central peak before accepting the diffraction origin.',d['image'],'Flucam | check',diff=True)
            self.shot=None
        elif event=='target_verified':
            self.checking_target=False
            say('Verify probe position and diffraction origin.',
                'Confirm the optical settings before collecting diffraction.',
                extra=f"Probe error {d['error']:.2f} nm | origin change {d['change']:.3f} px")
        elif event=='signal_loss':
            say(f"Pause the scan after {d['empty']} empty patterns.",
                'Revisit a previously strong angle to distinguish a weak view from target loss.'
                if d['has_anchor'] else 'Check the original target before collecting more views.')
        elif event=='signal_verified':
            say(f"Match {d['matches']} original reflections at the reference tilt.",
                'Confirm recovery of the same diffraction pattern.' if d['recovered'] else
                'The target still diffracts. Continue through the weak angular range.')
        elif event=='survey_restart':
            say('Restart the orientation fit with fresh images.',
                'Exclude measurements made while the beam was missing the target.')
        elif event=='zones_start':
            phase(5)
            say(f"Start with {d.get('views',9)} alpha views at fixed beta.",
                'Test the orientation fit before requesting more views.')
        elif event=='tracking':
            r=d['record']
            if r['event']=='image':
                say('Acquire a wide-field BM-Ceta image.',
                    'Measure particle motion against the original field for this beta sweep.',
                    self.shot,'BM-Ceta | beta tracking',extra=angles(np.deg2rad(r['ab_deg'])))
                self.shot=None
            elif r['event']=='xy':
                say('Read back the XY move of '+vec(r['readback_nm'])+' nm.',
                    'Compensate the measured displacement, then check the field again.')
            elif r['event']=='registered':
                say('Register the wide field against the reference.',
                    'Measure the remaining motion before the next stage correction.',
                    extra='Displacement '+vec(r['residual_nm'])+f" nm | correlation {r['score']:.3f}")
            elif r['event']=='predict_xy':
                say(f"Confirm the predictive X move of {r['readback_nm']:+.1f} nm.",
                    'Use the previous beta steps to predict the walk, then verify it in the wide field.')
            elif r['event']=='alpha_retreat':
                say(f"Return partway to the last confirmed alpha angle ({r['target_deg']:+.2f} deg).",
                    'Recover contrast at an intermediate tilt before continuing.')
            elif r['event']=='fine_retreat':
                say('Restore the last verified stage angles.',
                    'Recheck the particle after a fine beta correction obscured it.')
            elif r['event']=='fine_beta':
                say(f"Check a fine beta step of {r['step_deg']:+.4f} deg.",
                    'Compare the measured particle position with the estimated walk.',
                    extra='Predicted '+vec(r['predicted_nm'])+' nm | Measured '+vec(r['observed_nm'])+' nm')
            elif r['event']=='centred':
                say(f"Verify centring after a {r['step_deg']:+.3f} deg beta step.",
                    'Choose the next step from the measured motion.',
                    extra=f"Estimated beta height {r['beta_height_nm']/1000:+.2f} um | residual "+
                          vec(r['residual_nm'])+' nm')
            elif r['event']=='rollback':
                say('Return to the previous beta angle.',
                    'Recheck the original field before trying a smaller step.',extra=r['reason'])
        elif event=='zones_frame':
            self.finish_tilt()
            k=d['kind']
            say(f"Record diffraction frame {d['number']} on Flucam. Detect {d['spots']} spots.",
                PROBES.get(k,'Constrain the orientation using another measured angle.'),d['image'],
                'Flucam | nano-beam (log)',angles(d['ab'])+' | '+k.replace('_',' '),scan=True,diff=True)
            self.shot=None
        elif event=='sparse_fit':
            phase(6)
            say(f"Fit a candidate {self.material} orientation from {d['count']} views.",
                'Predict a zone axis for independent verification.',extra=angles(d['pole']))
        elif event=='zones_fallback':
            say('Extend the tilt survey.','Check an ambiguous sparse solution against more reflections.')
        elif event=='indexed':
            phase(6)
            self.indexed=True
            hkl='['+' '.join(str(int(i)) for i in d['uvw'])+']' if d.get('uvw') is not None else 'a common zone'
            method={'projection':'multi-view geometry','pairs':'opposite reflections',
                    'directional':'directional intensity changes','weak_pairs':'weak reflections',
                    'bragg':'Bragg-peak sampling','rocking':'full tilt survey'}.get(d.get('method'),'diffraction geometry')
            say('Select '+hkl+' from '+method+'.','Align the crystal with the optical axis.',
                extra='Stage target | '+angles(d['goal']))
        elif event=='tilted':
            self.finish_tilt()
            say('Confirm the final stage readback.',
                'Check both axes for backlash before switching to imaging.',extra=angles(d['actual']))
        elif event=='focus_bias':
            phase(7)
            say(f"Set a temporary focus offset of {d['nm']:+.1f} nm.",
                'Bring the predicted defocus inside the calibrated range.')
        elif event=='focus_restore':
            say(f"Restore the focus offset to {d['nm']:+.1f} nm.",
                'Return to the reference setting before target registration.')
        elif event=='focus_disc':
            phase(7)
            side='above' if d['sign']>0 else 'below'
            say(f'Image the illumination disc {side} crossover on Flucam.',
                'Compare the two disc radii to measure signed defocus.',d['image'],'Flucam | focus')
            self.shot=None
        elif event=='focus_fit':
            r=d['record']
            self.focus_ready=r['accepted']
            if self.focus_ready:
                say(f"Measure {r['measured_nm']:+.2f} nm of defocus at the final tilt.",
                    'Include the residual stage height and beta-induced defocus in one correction.')
            else:
                say('Retain the geometric focus estimate.',r['reason'])
        elif event=='relock':
            phase(7)
            say('Hold the final tilt and restore survey imaging.',
                'Check displacement without a return trip to zero tilt.')
        elif event=='registered':
            r=d['outcome']
            msg='Use the measured displacement to correct the final framing.' if r['accepted'] else 'Keep the previous estimate because registration was uncertain.'
            say('Register the tilted field against the original survey.',msg,d['image'],
                'BM-Ceta | held tilt',f"Correlation {r['score']:.3f} | measured offset {vec(r['measured_nm']) if r.get('measured_nm') is not None else 'unavailable'} nm")
            self.shot=None
            if r.get('motion'):
                say('Estimate drift from the registered frames.','Predict particle motion during the final exposure.',
                    extra='Drift '+vec(r['motion']['velocity_nm_s'],3)+' nm/s')
        elif event=='hrtem':
            phase(8)
            say(f"Choose {d['mag']/1000:g} kx for the {d['size']} x {d['size']} image.",
                'Balance lattice sampling against the field needed to retain the particle.',
                extra='Lens shift compensation '+vec(d['lens'])+' nm' if d.get('lens') is not None else '')
        elif event=='screen_drift':
            say(f"Correct for {d['seconds']:.1f} s of screen readout.",
                'Keep the particle centred and check the dose again after the shift.',
                extra='Image correction '+vec(d['shift'])+' nm')
        elif event=='saved':
            say('Save the unmodified detector array as hrtem.npy.',
                'Preserve the high-resolution data for inspection.',d['image'],'BM-Ceta | final HRTEM',
                f"Sampling {d['px']:.5f} nm/px | field {d['px']*len(d['image']):.2f} nm")
        elif event in ('height_fallback','retry','expand','empty_field'):
            action={'height_fallback':'Repeat both images on BM-Ceta.','retry':'Reject this measurement.',
                    'expand':'Broaden the illumination.','empty_field':'Move to the next survey field.'}[event]
            say(action,{'height_fallback':'Obtain better texture for height estimation.',
                'retry':'Avoid applying an unreliable correction.','expand':'Keep the illumination edge out of the registration.',
                'empty_field':'Find a target with measurable diffraction.'}[event],extra=d.get('reason',''))
    def reuse(self,info):
        return f" | check {self.checks} reused at {info['current_A']*1e12:.2f} pA" if info.get('preflight_reused') else ''
