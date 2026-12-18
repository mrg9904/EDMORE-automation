"""Image-closed stage motion for a double-tilt holder with unknown beta height."""
import json
import time
import cv2
import numpy as np

from illumination import survey
from microscope import acquire, HeightSeries, SearchSeries, move_nm, observe
from probe_lock import TargetLost, WeakField, ArrivalFrame, stage_readback, remember_xy
from rocking import tilt
from targets import held_position, matrix


class FineStepReverted(TargetLost):
    """The last confirmed pose was restored and measured after a weak trial."""


def projection(ab):
    a,b = ab
    return np.array([[np.cos(b), np.sin(a)*np.sin(b)], [0., np.cos(a)]])


def tracking_field(reference, distance):
    """Choose one fixed survey scale for the complete beta leg."""
    mag,angle=reference[3:5]
    if mag<46000:
        return mag,angle
    if abs(distance)>=np.deg2rad(5.):
        # Keep the same pixel-based displacement limit on a wider field.
        # The eventual probe check still uses the original particle scale.
        return 28500,83.7769
    return 46000,83.74


def confirm_fine_motion(lock,previous,position,observed):
    """Cross-check unexpectedly large drift directly between two probe images."""
    anchors=getattr(lock,'anchors',())
    if len(anchors)<2 or len(lock.history)<2:
        return None
    # Only individual, directly registered exposures can establish this
    # baseline. An indirect match is never added to the template bank.
    for check in lock.history[-2:]:
        if (not check.get('accepted') or check.get('reason')!='beta_arrival'
                or check.get('method')!='local+field' or not (check.get('score') or 0.)>=.7):
            return None
    (first,p,a),(last,q,b)=anchors[-2:]
    if (first.shape!=last.shape or not np.array_equal(p,position) or
            not np.array_equal(q,observed) or not np.linalg.norm(a-previous)<1.e-6 or
            not np.linalg.norm(b-lock.angle())<1.e-6 or not np.linalg.norm(b-a)<.003
            or not np.linalg.norm(observed-position)<=12.):
        return None
    image,scale,_,_,rotation=lock.reference
    # Both anchors are already back-projected to zero tilt. Use the true
    # sampling of this pair, which may be binned relative to the survey.
    actual_px=len(image)*scale/len(first)
    check=held_position(first,last,actual_px,rotation,[0.,0.],position)
    if (check is None or not check['coherence']>=.85 or not check['score']>=.65 or
            not np.linalg.norm(observed-check['centre_nm'])<=1.5):
        return None
    return check


def corner_check(ref,view,shift,radius=16):
    """Confirm the phase shift at a distinct two-dimensional feature."""
    # A large patch of a straight edge can slide along that edge. Use only
    # corners with a strong reciprocal match separated from the next peak.
    def match(a,b,xy,expected):
        x,y=xy
        u,v=np.rint(xy+expected).astype(int)
        r=radius
        h=r+15
        if min(x,y,len(a)-x,len(a)-y)<r or min(u,v,len(b)-u,len(b)-v)<h:
            return None
        corr=cv2.matchTemplate(b[v-h:v+h,u-h:u+h],a[y-r:y+r,x-r:x+r],
                               cv2.TM_CCOEFF_NORMED)
        _,score,_,(i,j)=cv2.minMaxLoc(corr)
        cv2.circle(corr,(i,j),4,0.,-1)
        if score<.7 or score-corr.max()<.1:
            return None
        return np.array([u-x+i-15,v-y+j-15]),score
    points=cv2.goodFeaturesToTrack(ref,32,.05,16,blockSize=9)
    if points is None:
        return None
    results=[]
    for xy in points[:,0,:].astype(int):
        forward=match(ref,view,xy,shift)
        if forward is None:
            continue
        delta,score=forward
        back=match(view,ref,xy+delta,-delta)
        if back is None or np.linalg.norm(delta+back[0])>1.:
            continue
        if np.linalg.norm(delta-shift)>1.5:
            return None
        results.append(min(score,back[1]))
    return min(results) if results else None


def phase_check(ref,view,convert,prediction):
    """Disambiguate a long edge using phase, spatial and stage measurements."""
    if prediction is None:
        return None
    n=len(ref)
    window=cv2.createHanningWindow((n,n),cv2.CV_32F)
    # Windowing can change the arrays in place. Retain the unmodified data
    # for the reciprocal spatial test.
    full,q=cv2.phaseCorrelate(ref,view)
    central,qc=cv2.phaseCorrelate(ref.copy(),view.copy(),window)
    if (not q>=.15 or not qc>=.10 or not np.linalg.norm(np.subtract(full,central))<=.9):
        return None
    delta=convert@full
    difference=np.linalg.norm(delta-prediction)
    if not difference<=max(20.,.016*n*np.linalg.norm(convert[:,0])):
        return None
    if q<.30 or qc<.17:
        # Low contrast in the centre can leave a single recognisable tip.
        # Require unique reciprocal matches at two scales and close
        # agreement with the independently measured stage model.
        if difference>16.:
            return None
        confidence=min(corner_check(ref,view,np.asarray(full),r) or 0. for r in (11,16))
        return (delta,float(confidence)) if confidence>=.8 else None
    for fraction in (.42,.35,.28):
        lo=n//2-int(n*fraction)
        if max(abs(np.asarray(full)))>lo-3:
            continue
        scores=[]
        margins=[]
        for a,b,sign in ((ref,view,1.),(view,ref,-1.)):
            corr=cv2.matchTemplate(b,a[lo:-lo,lo:-lo],cv2.TM_CCOEFF_NORMED)
            _,peak,_,(x,y)=cv2.minMaxLoc(corr)
            if not peak>=.5 or np.linalg.norm(np.array([x,y])-lo-sign*np.asarray(full))>1.5:
                break
            cv2.circle(corr,(x,y),max(6,n//45),0.,-1)
            margins.append(peak-corr.max())
            scores.append(peak)
        if len(scores)==2 and min(margins)>.001 and max(margins)>.013:
            return delta,float(min(scores))
    quality=corner_check(ref,view,np.asarray(full))
    if quality is not None:
        return delta,float(quality)
    return None


def resolve_wide_conflict(ref,view,convert,prediction,estimates):
    """Resolve one discrepant crop only with spatial and phase agreement."""
    if prediction is None or len(estimates)<3:
        return None
    checked=phase_check(ref,view,convert,prediction)
    if checked is None:
        return None
    delta,quality=checked
    if not quality>=.65 or not np.linalg.norm(delta-prediction)<=8.:
        return None
    residual=np.array([np.linalg.norm(row[0]-delta) for row in estimates])
    strong=np.array([row[1]>=.65 for row in estimates])
    agree=(residual<=2.)&strong
    # Include the first central patch and at least two other crop sizes.
    # A large discrepancy could be an independently moving particle.
    if not agree[0] or np.count_nonzero(agree)<3 or not residual.max()<=8.:
        return None
    return delta,min(quality,min(r[1] for r,ok in zip(estimates,agree) if ok))


def register_wide(first, current, px, rotation, initial, actual, prediction=None):
    """Displacement in specimen nm relative to one immutable wide-field anchor."""
    n = len(first)
    if first.shape != current.shape or first.shape != (n,n) or not np.isfinite(current).all():
        raise TargetLost('Invalid tracking image')
    axes = matrix(rotation) @ np.diag([1.,-1.])
    P = projection(initial)
    warp = axes.T @ P @ np.linalg.inv(projection(actual)) @ axes
    c = np.full(2,(n-1)/2)
    aligned = cv2.warpAffine(current.astype('float32'),np.c_[warp,c-warp@c],(n,n),
                             flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    def texture(image):
        a = np.asarray(image,np.float32)
        return cv2.GaussianBlur(a,(0,0),.7)-cv2.GaussianBlur(a,(0,0),6.)
    ref,view = texture(first),texture(aligned)
    estimates = []
    tolerance=max(5.,2.*px)
    # On a long edge only the larger templates may contain an endpoint.
    # Keep the same peak separation and displacement gates at every scale.
    for fraction in (.28,.185,.35,.42):
        if len(estimates)==2 and np.linalg.norm(estimates[0][0]-estimates[1][0])<=tolerance:
            break
        if prediction is not None and np.linalg.norm(prediction)>(.5-fraction)*n*px:
            continue
        r = int(n*fraction)
        lo,hi = n//2-r,n//2+r
        patch = ref[lo:hi,lo:hi]
        if patch.std() < 1.e-5:
            continue
        q = cv2.matchTemplate(view,patch,cv2.TM_CCOEFF_NORMED)
        _,peak,_,(x,y) = cv2.minMaxLoc(q)
        if peak < .24 or min(x,y,q.shape[1]-1-x,q.shape[0]-1-y) < 2:
            continue
        def sub(a,b,c):
            d = float(a+c-2*b)
            return .5*(a-c)/d if d < -1.e-8 else 0.
        shift = np.array([x+sub(*q[y,x-1:x+2]),y+sub(*q[y-1:y+2,x])])-lo
        cv2.circle(q,(x,y),max(6,n//45),0.,-1)
        if peak < 1.12*q.max():
            continue
        delta = np.linalg.solve(P,axes @ (shift*px))
        estimates.append((delta,peak,lo,hi,shift))
    if not estimates:
        checked=phase_check(ref,view,np.linalg.solve(P,axes)*px,prediction)
        if checked is None:
            raise TargetLost('No unique match in the original wide field')
        delta,score=checked
    else:
        delta,score,lo,hi,shift = estimates[0]
    if len(estimates)==1 and score < .48:
        # At a long edge a single large patch can identify the ends. Check
        # the reverse map and the predicted stage motion independently.
        if prediction is None or score<.30 or np.linalg.norm(delta-prediction)>max(18.,4*px):
            raise TargetLost('Weak single-scale field match')
        q = cv2.matchTemplate(ref,view[lo:hi,lo:hi],cv2.TM_CCOEFF_NORMED)
        _,peak,_,(x,y) = cv2.minMaxLoc(q)
        cv2.circle(q,(x,y),max(6,n//45),0.,-1)
        if (peak<max(.30,1.12*q.max()) or min(x,y,q.shape[1]-1-x,q.shape[0]-1-y)<2
                or np.linalg.norm(shift+np.array([x,y])-lo)>1.5):
            # A long shaft may slide in one crop. Recheck with the complete
            # image, the tapered field and an independent spatial feature.
            checked=phase_check(ref,view,np.linalg.solve(P,axes)*px,prediction)
            if checked is None or not np.linalg.norm(checked[0]-delta)<=max(3.,1.5*px):
                raise TargetLost('Wide-field reverse check failed')
            delta,score=checked
    if len(estimates)>1 and np.linalg.norm(delta-estimates[1][0])>tolerance:
        result=resolve_wide_conflict(ref,view,np.linalg.solve(P,axes)*px,prediction,estimates)
        if result is None:
            raise TargetLost('Local and wide fields disagree')
        delta,score=result
    expected_y = 0. if prediction is None else prediction[1]
    if abs(delta[1]-expected_y)>max(18.,5*px) or np.linalg.norm(delta)>.20*n*px:
        raise TargetLost('Shift outside tracked beta corridor')
    if prediction is not None and np.linalg.norm(delta-prediction)>max(25.,.055*n*px):
        raise TargetLost('Field moved outside prediction')
    return delta,float(score)


def verify_translation(anchor,previous,frame,px,rotation,origin,actual,prediction):
    """Recheck an ambiguous image after an XY correction at constant tilt."""
    from lens_drift import held_motion
    before,pose,offset,quality=previous
    if (prediction is None or not quality>=.7 or not np.linalg.norm(actual-pose)<1.e-6
            or not np.linalg.norm(prediction-offset)<=35.):
        return None
    measured=held_motion(before,frame)
    if measured is None or not measured[1]>=.85:
        return None
    step=np.linalg.solve(projection(actual),matrix(rotation)@(measured[0]*px*[1.,-1.]))
    if not np.linalg.norm(offset+step-prediction)<=6.:
        return None
    # Check against the immutable beta-leg anchor in reverse. The last
    # direct frame independently constrains this particular XY movement.
    try:
        reverse,r=register_wide(frame,anchor,px,rotation,actual,origin,-prediction)
        relative,s=register_wide(before,frame,px,rotation,actual,actual,prediction-offset)
    except TargetLost:
        return None
    if (not min(r,s)>=.65 or not np.linalg.norm(relative-step)<=2.
            or not np.linalg.norm(offset+step+reverse)<=3.
            or not np.linalg.norm(reverse+prediction)<=6.):
        return None
    return -reverse,min(r,s)


class TiltTracker:
    def __init__(self, lock):
        self.lock = lock
        lock.follow = True
        self.m = lock.m
        self.folder = lock.out/'tracking'
        self.folder.mkdir()
        self.history = []
        self.beta_fit = []
        self.last_checked = lock.angle()
        self.alpha_path = 0.
        self.gain = .85
        self.index = 0
        self.last_wide = None
        self.log('start')

    def log(self,event,**fields):
        entry = dict(event=event, ab_deg=np.degrees(self.lock.angle()).tolist(),**fields)
        self.history.append(entry)
        (self.folder/'travel.json').write_text(json.dumps(self.history,indent=1,default=float))
        observe('tracking',record=entry)

    @property
    def beta_nm(self):
        if not self.beta_fit:
            return 0.
        lever,dx = np.array(self.beta_fit).T
        return float(lever@dx/(lever@lever))

    def focus_nm(self,beta):
        return self.beta_nm*(1-np.cos(beta))

    def check(self, reason, **observations):
        self.lock.verify(reason, **observations)
        self.last_checked = self.lock.angle()
        self.log('probe',reason=reason,position_nm=self.lock.history[-1]['position_nm'],
                 alpha_path_deg=np.degrees(self.alpha_path))
        self.alpha_path = 0.

    def move(self, target):
        actual = tilt(self.m,target,True)
        if not np.isfinite(actual).all() or np.linalg.norm(actual-target)>1e-6:
            raise TargetLost('Stage readback did not converge')
        return actual

    def alpha_interval(self):
        """Use change since the last lock, independent of a fixed centring bias."""
        h = self.lock.history
        long_field = self.lock.reference[3] < 46000
        if len(h)<2 or h[-1]['reason']!='alpha_interval':
            return 8. if long_field else 11.
        current,previous = h[-1],h[-2]
        movement = np.linalg.norm(np.subtract(
            current.get('before_xy_nm',current['position_nm']),previous['position_nm']))
        baseline = abs(current['tilt_deg'][0]-previous['tilt_deg'][0])
        # Keep the expected walk below half a probe radius until the next
        # check. Long edges and fields near the search boundary need more.
        limit = 11. if long_field else 15.
        if np.linalg.norm(current['displacement_nm'])>24.:
            limit = 7.
        return np.clip(.48*self.lock.radius*baseline/max(movement,1.),5.,limit)

    def alpha_steps(self,target):
        here = self.lock.angle()
        steps = int(np.ceil(abs(target-here[0])/np.deg2rad(1.)-1.e-7))
        for a in np.linspace(here[0],target,steps+1)[1:]:
            previous=here[0]
            here=self.move([a,here[1]])
            self.alpha_path+=abs(here[0]-previous)
            yield here

    def alpha(self, target):
        here = self.lock.angle()
        if abs(target-here[0])<1.e-9:
            return here
        interval = np.deg2rad(self.alpha_interval())
        for here in self.alpha_steps(target):
            # Count travel in both directions. Reversing around the starting
            # pose must not postpone verification indefinitely.
            if (abs(here[0]-self.last_checked[0])>=interval-1.e-9
                    or self.alpha_path>=np.deg2rad(15.)-1.e-9):
                try:
                    self.check('alpha_interval')
                except WeakField:
                    # Only a weak field before any XY move permits a retreat.
                    # A contradictory match or a failed safety gate is terminal.
                    if ('xy_readback_nm' in self.lock.history[-1]
                            or abs(here[1]-self.last_checked[1])>1.e-6):
                        raise
                    middle=.5*(self.last_checked[0]+here[0])
                    self.log('alpha_retreat',target_deg=np.degrees(middle))
                    for _ in self.alpha_steps(middle):
                        pass
                    self.check('alpha_recovery')
                    for _ in self.alpha_steps(here[0]):
                        pass
                interval = np.deg2rad(self.alpha_interval())
        return here

    def _wide(self):
        image,px,info = acquire(self.m,self.n,series=self.camera)
        self.index+=1
        name = f'wide-{self.index:03d}.npy'
        if (isinstance(self.camera,SearchSeries) and self.camera.key
                and self.camera.key[0]==self.lock.reference[3]):
            self.arrival=ArrivalFrame(image,px,info,name,time.monotonic(),
                                      stage_readback(self.m),self.camera.key)
        np.save(self.folder/name,image)
        self.log('image',file=name,px_nm=px,camera=info)
        return image,px

    def _measure(self,prediction):
        previous=self.last_wide if self.history[-1]['event']=='xy' else None
        self.last_wide=None
        frame,px = self._wide()
        if not np.isclose(px,self.px):
            raise TargetLost('Changed tracking scale')
        pose=self.lock.angle()
        evidence={}
        try:
            delta,score=register_wide(self.anchor,frame,px,self.rotation,self.origin,
                                      pose,prediction)
        except TargetLost:
            if previous is None:
                raise
            result=verify_translation(self.anchor,previous,frame,px,self.rotation,self.origin,
                                       pose,prediction)
            if result is None:
                raise
            delta,score=result
            evidence['reverse_xy']=True
        else:
            # Never chain a recovery into later steps.
            self.last_wide=(frame,pose.copy(),delta.copy(),score)
        self.log('registered',residual_nm=delta.tolist(),score=score,**evidence)
        return delta

    def centring_limit(self,transit):
        # No diffraction is taken in transit. Carry a small, *measured*
        # residual into the next wide image instead of reversing the stage
        # to chase a few nm of backlash. Tighten again before every probe.
        if transit:
            return min(.01*self.n*self.px,.6*self.lock.radius)
        return max(5.,min(7.,1.6*self.px))

    def _centre(self,delta,*,transit=False):
        stage = self.m.specimen.stage
        limit = self.centring_limit(transit)
        for _ in range(4):
            error = delta+self.offset
            if np.linalg.norm(error) <= limit:
                return delta
            step = np.where(abs(error)>3.,error/self.gain,0.)
            before = stage.position
            move_nm(self.m,*step)
            after = stage.position
            readback = 1.e9*np.array([after.x-before.x,after.y-before.y])
            remember_xy(self.lock,readback)
            self.log('xy',request_nm=step.tolist(),readback_nm=readback.tolist())
            # A small reversal can be completely swallowed by backlash.
            if np.linalg.norm(readback)<.1:
                continue
            new = self._measure(delta-self.gain*readback)
            if abs(readback[0])>40:
                gain = (delta[0]-new[0])/readback[0]
                if .5<gain<1.15:
                    self.gain = .65*self.gain+.35*gain
            delta = new
        if np.linalg.norm(delta+self.offset)>9.:
            raise TargetLost('Cannot re-centre original field')
        return delta

    def predictable(self,ds):
        # Use only steps observed before any XY move. Their slope must
        # agree, and their direction must match the next requested step.
        if len(self.beta_fit)<2:
            return False
        lever,dx = np.array(self.beta_fit[-2:]).T
        if np.any(lever*ds<=0) or np.min(abs(dx))<15.:
            return False
        return bool(np.max(abs(dx/lever-self.beta_nm))<.08*abs(self.beta_nm))

    def advance_x(self,nm):
        stage = self.m.specimen.stage
        before = stage.position.x
        move_nm(self.m,nm,0.)
        delta=(stage.position.x-before)*1.e9
        remember_xy(self.lock,[delta,0.])
        return delta

    def fine_prediction(self,origin,target):
        """Allow a direct particle check for a small, measured residual step."""
        last=self.lock.history[-1]
        recent=getattr(self.lock,'recovered',None)
        # At 0.4 nm/s an old observation can exhaust the 8 nm motion
        # budget before the next image. Allow time for a new exposure.
        if recent is not None and not 0.<=time.monotonic()-recent[0]<=16.:
            return None
        if ('wide_position_nm' in last and 'position_nm' in last and
                not np.linalg.norm(np.subtract(last['position_nm'],last['wide_position_nm']))<=6.):
            return None
        if (len(self.beta_fit)<2 or last.get('reason')!='beta_arrival'
                or not last.get('accepted') or not (last.get('score') or 0.)>=.4
                or last.get('method') not in ('tips','local','field','local+field')
                or np.linalg.norm(origin-self.last_checked)>.002
                or abs(target-origin[1])>.0012):
            return None
        lever,dx=np.array(self.beta_fit).T
        # A very short lever does not establish the height. Confirm the
        # model on several independent image displacements before using it.
        if (not np.isfinite([lever,dx]).all() or np.count_nonzero(abs(lever)>.002)<2
                or np.max(abs(dx-self.beta_nm*lever))>5.):
            return None
        shift=self.beta_nm*(np.sin(target)-np.sin(origin[1]))
        expected=np.array(last['position_nm'])+[shift,0.]
        if (not np.isfinite(expected).all() or abs(shift)>min(5.,.3*self.lock.radius)
                or np.linalg.norm(expected)>14.
                or np.linalg.norm(expected-self.lock.reference[2])>30.):
            return None
        return expected

    def beta(self,target):
        """Confirm every beta increment by imaging before advancing."""
        self.origin = self.lock.angle()
        if abs(target-self.origin[1])<1.e-7:
            return self.origin
        expected=self.fine_prediction(self.origin,target)
        if expected is not None:
            previous=self.last_checked.copy()
            position=np.array(self.lock.history[-1]['position_nm'])
            self.move([self.origin[0],target])
            # At this scale the particle image is more precise than the
            # wide field. Never pass a prediction as a measured position.
            try:
                self.check('beta_arrival')
            except WeakField as exc:
                # A fine trial never commands XY. Return to the last pose
                # with direct evidence of the particle, then check it again.
                self.log('fine_retreat',target_deg=np.degrees(previous).tolist())
                self.move(previous)
                self.check('beta_arrival')
                restored=np.asarray(self.lock.history[-1]['position_nm'])
                if not np.linalg.norm(restored-position)<=8.:
                    raise TargetLost('Position after fine-step rollback changed') from exc
                raise FineStepReverted('Weak image after a fine beta correction') from exc
            observed=np.asarray(self.lock.history[-1]['position_nm'])
            motion={}
            if not np.linalg.norm(observed-expected)<=8.:
                if not np.linalg.norm(observed-expected)<=12.:
                    raise TargetLost('Unexpected particle motion on fine beta step')
                corroborated=confirm_fine_motion(self.lock,previous,position,observed)
                if corroborated is None:
                    raise TargetLost('Unexpected particle motion on fine beta step')
                motion['image_motion']=corroborated
            self.log('fine_beta',step_deg=np.degrees(target-self.origin[1]),
                     predicted_nm=expected.tolist(),observed_nm=observed.tolist(),**motion)
            return self.lock.angle()
        mag,self.rotation = tracking_field(self.lock.reference,target-self.origin[1])
        # Use the full camera width. Subpixel registration keeps the spatial
        # gates in nm even on the most strongly binned wide-field view.
        self.n = 512
        self.camera = HeightSeries() if mag==46000 else SearchSeries()
        self.arrival = None
        # The probe may have followed the target off centre during alpha.
        # Move that target to the axis, without reselecting a new particle.
        self.offset = np.array(self.lock.history[-1]['position_nm'])
        self.offset *= min(1.,28./max(.001,np.linalg.norm(self.offset)))
        focus=-15.e-6 if self.lock.reference[3]>=46000 else self.lock.df*1.e-9
        survey(self.m,self.lock.optics['profiles'][150],intensity=.62 if mag==46000 else .65,
               focus=focus,mag=mag)
        self.anchor,self.px = self._wide()
        self.last_wide=None
        previous = self.origin
        residual = np.zeros(2)
        limit = np.deg2rad(1.25)
        for _ in range(100):
            remaining = target-previous[1]
            if abs(remaining)<1.e-6:
                break
            # Start at a small probe angle. Estimate displacement from images,
            # never from the configured holder offset.
            fraction = .14 if self.predictable(remaining) else .115
            safe = fraction*self.n*self.px/max(1000.,abs(self.beta_nm))
            if not self.beta_fit:
                safe = np.deg2rad(.18)
            increment = np.clip(remaining,-min(limit,safe),min(limit,safe))
            actual = self.move([previous[0],previous[1]+increment])
            ds = np.sin(actual[1])-np.sin(previous[1])
            prediction = residual+np.array([self.beta_nm*ds,0.]) if self.beta_fit else None
            advance = 0.
            if self.predictable(ds) and abs(self.beta_nm*ds)>30.:
                # Feed forward only along X. Neither this step nor the
                # residual after its XY move is a beta-height observation.
                wanted = prediction[0]+self.offset[0]
                shift = np.clip(wanted,-.14*self.n*self.px,.14*self.n*self.px)
                advance = self.advance_x(shift/self.gain)
                prediction[0] -= self.gain*advance
                self.log('predict_xy',request_nm=float(shift/self.gain),readback_nm=advance)
            try:
                delta = self._measure(prediction)
            except TargetLost as exc:
                if advance:
                    self.advance_x(-advance)
                self.move(previous)
                self.log('rollback',reason=str(exc))
                residual = self._centre(self._measure(residual))
                limit = abs(increment)*.5
                if limit<np.deg2rad(.015):
                    raise TargetLost('Cannot recover a verifiable beta step') from exc
                continue
            if not advance and abs(ds)>1.e-5:
                self.beta_fit.append((ds,delta[0]-residual[0]))
            transit = abs(target-actual[1])>=1.e-6
            residual = self._centre(delta,transit=transit)
            self.log('centred',transit=bool(transit),beta_height_nm=self.beta_nm,
                     residual_nm=(residual+self.offset).tolist(),
                     step_deg=np.degrees(increment),gain=self.gain)
            previous = actual
        else:
            raise TargetLost('Beta tracking step limit')
        wide_position = residual+self.offset if self.history[-1]['event']=='centred' else None
        self.check('beta_arrival',wide_position=wide_position,arrival=self.arrival)
        self.arrival = None
        return self.lock.angle()

    def travel(self,goal):
        if not np.isfinite(goal).all() or np.any(abs(np.asarray(goal))>np.deg2rad([69,29])):
            raise TargetLost('Requested tilt out of range')
        self.alpha(goal[0])
        return self.beta(goal[1])
