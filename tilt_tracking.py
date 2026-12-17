"""Image-closed stage motion for a double-tilt holder with unknown beta height."""
import json
import cv2
import numpy as np

from illumination import survey
from microscope import acquire, HeightSeries, SearchSeries, move_nm, observe, set_mag
from probe_lock import TargetLost
from rocking import tilt
from targets import matrix


def projection(ab):
    a,b = ab
    return np.array([[np.cos(b), np.sin(a)*np.sin(b)], [0., np.cos(a)]])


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
    # On a long edge only the larger templates may contain an endpoint.
    # Keep the same peak separation and displacement gates at every scale.
    for fraction in (.28,.185,.35,.42):
        if len(estimates)==2:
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
        raise TargetLost('No unique match in the original wide field')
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
            raise TargetLost('Wide-field reverse check failed')
    if len(estimates)>1 and np.linalg.norm(delta-estimates[1][0])>max(5.,2.*px):
        raise TargetLost('Local and wide fields disagree')
    expected_y = 0. if prediction is None else prediction[1]
    if abs(delta[1]-expected_y)>max(18.,5*px) or np.linalg.norm(delta)>.20*n*px:
        raise TargetLost('Shift outside tracked beta corridor')
    if prediction is not None and np.linalg.norm(delta-prediction)>max(25.,.055*n*px):
        raise TargetLost('Field moved outside prediction')
    return delta,float(score)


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
        self.gain = .85
        self.index = 0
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
        self.log('probe',reason=reason,position_nm=self.lock.history[-1]['position_nm'])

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

    def alpha(self, target):
        here = self.lock.angle()
        steps = int(np.ceil(abs(target-here[0])/np.deg2rad(1.)-1.e-7))
        if steps<=0:
            return here
        interval = np.deg2rad(self.alpha_interval())
        for a in np.linspace(here[0],target,steps+1)[1:]:
            here = self.move([a,here[1]])
            if abs(here[0]-self.last_checked[0])>=interval-1.e-9:
                self.check('alpha_interval')
                interval = np.deg2rad(self.alpha_interval())
        return here

    def _wide(self):
        image,px,info = acquire(self.m,self.n,series=self.camera)
        self.index+=1
        name = f'wide-{self.index:03d}.npy'
        np.save(self.folder/name,image)
        self.log('image',file=name,px_nm=px,camera=info)
        return image,px

    def _measure(self,prediction):
        frame,px = self._wide()
        if not np.isclose(px,self.px):
            raise TargetLost('Changed tracking scale')
        delta,score = register_wide(self.anchor,frame,px,self.rotation,self.origin,
                                    self.lock.angle(),prediction)
        self.log('registered',residual_nm=delta.tolist(),score=score)
        return delta

    def _centre(self,delta):
        stage = self.m.specimen.stage
        for _ in range(4):
            error = delta+self.offset
            if np.linalg.norm(error) <= max(5.,1.6*self.px):
                return delta
            step = np.where(abs(error)>3.,error/self.gain,0.)
            before = stage.position
            move_nm(self.m,*step)
            after = stage.position
            readback = 1.e9*np.array([after.x-before.x,after.y-before.y])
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
        if np.linalg.norm(delta+self.offset)>max(9.,2*self.px):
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
        return (stage.position.x-before)*1.e9

    def beta(self,target):
        """Confirm every beta increment in the wide field before advancing."""
        self.origin = self.lock.angle()
        if abs(target-self.origin[1])<1.e-7:
            return self.origin
        mag = min(46000,self.lock.reference[3])
        self.n = 1024 if mag==17500 else 512
        self.rotation = 83.74 if mag==46000 else self.lock.reference[4]
        self.camera = HeightSeries() if mag==46000 else SearchSeries()
        # The probe may have followed the target off centre during alpha.
        # Move that target to the axis, without reselecting a new particle.
        self.offset = np.array(self.lock.history[-1]['position_nm'])
        self.offset *= min(1.,28./max(.001,np.linalg.norm(self.offset)))
        survey(self.m,self.lock.optics['profiles'][150],intensity=.62 if mag==46000 else .65,
               focus=-15.e-6)
        set_mag(self.m,mag)
        self.anchor,self.px = self._wide()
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
            residual = self._centre(delta)
            self.log('centred',beta_height_nm=self.beta_nm,residual_nm=(residual+self.offset).tolist(),
                     step_deg=np.degrees(increment),gain=self.gain)
            previous = actual
        else:
            raise TargetLost('Beta tracking step limit')
        wide_position = residual+self.offset if self.history[-1]['event']=='centred' else None
        self.check('beta_arrival',wide_position=wide_position)
        return self.lock.angle()

    def travel(self,goal):
        if not np.isfinite(goal).all() or np.any(abs(np.asarray(goal))>np.deg2rad([69,29])):
            raise TargetLost('Requested tilt out of range')
        self.alpha(goal[0])
        return self.beta(goal[1])
