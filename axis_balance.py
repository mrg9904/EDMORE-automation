"""Refine the poorly constrained rotation of an alpha sweep at fixed beta."""
from dataclasses import dataclass
from itertools import permutations
import numpy as np
from scipy.spatial.transform import Rotation

from orientation import rot, follow_beam, angles


@dataclass
class Reflection:
    g: np.ndarray
    crossing: float
    lever: float
    sensitivity: np.ndarray
    strength: float


def nearest_crossing(g,beta,centre,*,height=0.):
    """Solve (Ry(beta) Rx(alpha) g).z = height for the closest alpha."""
    x,y,z=g
    radius=np.hypot(y,z)
    shifted=(height+x*np.sin(beta))/np.cos(beta)
    if radius<1.e-6 or not abs(shifted)<radius:
        return None
    root=np.arcsin(shifted/radius)
    phase=np.arctan2(z,y)
    return min((v-phase+k*2*np.pi for v in (root,np.pi-root) for k in (-1,0,1)),
               key=lambda x:abs(x-centre))


def reflections_at_beta(pole,lattice,chosen,beta,centre=0.):
    """Keep indexed vectors with observed maxima and appreciable alpha response."""
    basis=rot(*pole)
    available=[]
    for item in sorted(chosen,key=lambda x:-x[3]):
        if item[3]<2000:
            continue
        distance=np.linalg.norm(lattice-item[:3],axis=1)
        i=distance.argmin()
        g=lattice[i]
        length=np.linalg.norm(g)
        if distance[i]>.12 or not 4.3<length<19.5:
            continue
        a=nearest_crossing(g,beta,centre)
        if a is None or abs(a-centre)>np.deg2rad(14.) or abs(a)>np.deg2rad(68.):
            continue
        stage=rot(a,beta)
        lever=abs((stage@g)[1]*np.cos(beta))/length
        if lever<.24:
            continue
        # Small pole error (dx,dy) corresponds to rotation (-dy,dx,0)
        # in the reference frame at the proposed pole.
        derivative=basis@np.cross(g,stage[2])/length
        row=derivative[[1,0]]*[1.,-1.]
        if np.linalg.norm(row)>.90:
            available.append(Reflection(g,a,lever,row,float(item[3])))
    return available


def choose_reflection(reflections,current,goal):
    """Prefer a reflection sensitive to alpha with a short extra travel distance."""
    def cost(r):
        extra=abs(r.crossing-current)+abs(goal-r.crossing)-abs(goal-current)
        return (1.8*(1.-abs(r.sensitivity[1]))+.018*np.degrees(extra)
                +.23*np.log1p(35000./r.strength)+.02*abs(np.linalg.norm(r.g)-11.))
    return min((r for r in reflections if abs(r.sensitivity[1])>=.72 and r.lever>=.6),
               key=cost,default=None)


def observe_pair(vector,angle,spots):
    """Return normalised excitation, pair imbalance and weaker spot intensity."""
    q=rot(*angle)@vector
    if len(spots)<2:
        return None
    distance=np.linalg.norm(spots[None,:,:2]-np.array([q[:2],-q[:2]])[:,None,:],axis=2)
    i,j=distance.argmin(1)
    if max(distance[0,i],distance[1,j])>.12:
        return None
    first,second=spots[[i,j],2]
    if (min(first,second)<700 or np.linalg.norm(spots[i,:2]+spots[j,:2])>.12
            or not np.isfinite([first,second]).all()):
        return None
    return np.array([1000*q[2]/np.linalg.norm(q),(first-second)/(first+second),min(first,second)])


def infer(points):
    """Estimate the zero of half the log intensity ratio of a Friedel pair."""
    if len(points)!=2 or any(p is None for p in points):
        return None
    x,y,flux=np.stack(points).T
    if (not np.isfinite([x,y,flux]).all() or min(x)>=-.5 or max(x)<=.5
            or min(flux)<700. or abs(y).max()>.94 or np.ptp(y)<.012):
        return None
    signal=np.arctanh(y)
    slope=(signal[1]-signal[0])/(x[1]-x[0])
    if abs(slope)<.005:
        return None
    zero=float(np.mean(x-signal/slope))
    error=max(.001,6./min(flux))/abs(slope)
    if error>.17 or not np.isfinite(zero) or abs(zero)>5.:
        return None
    return zero,slope,error


def survey_pairs(lattice,poses,patterns,beta):
    """Recover Friedel pairs visible in multiple independent survey frames."""
    # Merging rocking maxima during indexing deliberately drops some pairs.
    # Bring them back only as candidates for a new, measured alpha crossing.
    g=lattice[lattice[:,0]>=0]
    length=np.linalg.norm(g,axis=1)
    g=g[(length>4.3)&(length<19.5)]
    support=[[] for _ in g]
    for angle,spots in zip(poses,patterns):
        if abs(angle[1]-beta)>1.e-5 or len(spots)<2:
            continue
        q=g@rot(*angle).T
        ids=np.flatnonzero(abs(q[:,2])<1.25)
        if not len(ids):
            continue
        distance=np.linalg.norm(q[ids,None,:2]-spots[None,:,:2],axis=2)
        opposite=np.linalg.norm(q[ids,None,:2]+spots[None,:,:2],axis=2)
        for k in np.flatnonzero((distance.min(1)<.04)&(opposite.min(1)<.04)):
            strength=min(spots[distance[k].argmin(),2],spots[opposite[k].argmin(),2])
            if np.isfinite(strength) and strength>1200:
                support[ids[k]].append((angle[0],strength))
    rows=[]
    for v,hits in zip(g,support):
        if len(hits)<2:
            continue
        angles,flux=np.asarray(hits).T
        if np.ptp(angles)>=np.deg2rad(.85) and flux.max()>=4000.:
            rows.append([*v,flux.max()])
    return rows


def survey_alternative(pole,g,chosen,current,reflection,survey):
    """Fall back to a well resolved pair if the indexed peaks offer little leverage."""
    if len(chosen)>6 or survey is None:
        return reflection
    beta=current[1]
    recovered=survey_pairs(g,*survey,beta)
    if not recovered:
        return reflection
    options=reflections_at_beta(pole,g,recovered,beta)
    if reflection is not None:
        if any(np.linalg.norm(r.g-reflection.g)<.05 or np.linalg.norm(r.g+reflection.g)<.05
               for r in options):
            return reflection
    backup=choose_reflection(options,current[0],pole[0])
    if backup is not None and (reflection is None or backup.strength>3*reflection.strength):
        return backup
    return reflection


@dataclass
class Crossing:
    reflection: Reflection
    estimate: float
    uncertainty: float
    slope: float
    scatter: float
    views: int


def fit_crossing(reflection,poses,patterns,beta):
    """Fit a broad, signed rocking curve using both sides of its zero."""
    points=[]
    for ab,spots in zip(poses,patterns):
        if abs(ab[1]-beta)>1.e-5:
            continue
        value=observe_pair(reflection.g,ab,spots)
        if value is not None:
            x,y,flux=value
            if abs(x)<40. and abs(y)<.8 and flux>1500.:
                points.append((x,np.arctanh(y),flux))
    if len(points)<3:
        return None
    x,y,flux=np.array(points).T
    distinct=len(np.unique(x.round(2)))
    if (x.min()>-2. or x.max()<2. or np.ptp(x)<12. or y.min()*y.max()>0.
            or distinct<3):
        return None
    weight=np.sqrt(np.clip(flux/15000.,.10,1.))
    design=np.column_stack([x,np.ones(len(x))])*weight[:,None]
    slope,intercept=np.linalg.lstsq(design,y*weight,rcond=None)[0]
    if not -.10<slope<-.0035:
        return None
    scatter=np.linalg.norm(weight*(y-slope*x-intercept))/np.sqrt(len(x)-2)
    estimate=intercept/slope
    error=max(scatter,.002)*np.sqrt(np.linalg.inv(design.T@design)[1,1])/abs(slope)
    if not (abs(estimate)<=2.5 and error<=.42 and scatter<=.018):
        return None
    return Crossing(reflection,float(estimate),float(error),float(slope),float(scatter),distinct)


def joint_estimate(rows):
    """Infer a 2-D angular correction from nonparallel signed zero crossings."""
    if len(rows)<2:
        return None
    design=np.stack([c.reflection.sensitivity for c in rows])
    weight=1./np.maximum([c.uncertainty for c in rows],.06)
    model=design*weight[:,None]
    rhs=np.array([c.estimate for c in rows])*weight
    # Unequal intensity slopes can make the weighted system look nearly
    # singular even for orthogonal directions. Keep the weights in the
    # fit and in the uncertainty. Require more data on both directions
    # before using the less precise one to propose two new measurements.
    uneven=np.linalg.cond(model)>3.
    if uneven and (np.linalg.cond(design)>2. or
                   any(c.views<4 or c.scatter>.006 for c in rows)):
        return None
    change=np.linalg.lstsq(model,rhs,rcond=None)[0]
    error=float(np.sqrt(np.trace(np.linalg.inv(model.T@model))))
    if uneven and (error>.32 or np.linalg.norm(change)<1.75*error):
        return None
    if (not max(.2,1.25*error)<np.linalg.norm(change)<=2.6 or error>.42
            or np.max(abs(model@change-rhs))>2.5):
        return None
    return change,error


def check_crossings(pole,g,current,acquire,log,survey):
    """Test two predicted zeros at survey beta before committing to a new pole."""
    if survey is None:
        return None
    beta=current[1]
    found=survey_pairs(g,*survey,beta)
    candidates=reflections_at_beta(pole,g,found,beta)
    rows=[fit for r in candidates if (fit:=fit_crossing(r,*survey,beta)) is not None]
    solution=joint_estimate(rows)
    if solution is None:
        return None
    delta,error=solution
    # The two coordinates describe a small rotation in the indexed pole frame.
    basis=rot(*pole)
    local=Rotation.from_rotvec(np.array([-delta[1],delta[0],0.])*.001).as_matrix()
    update=basis.T@local@basis
    target=angles(update@basis[2])
    if not np.isfinite(target).all() or np.any(abs(target)>np.deg2rad([69.,29.])):
        return None
    def route(pair):
        a,b=[v.reflection.crossing for v in pair]
        travel=abs(current[0]-a)+abs(a-b)+abs(b-target[0])
        return travel+.25*sum(v.uncertainty for v in pair)
    pair=min((p for p in permutations(rows,2)
              if np.linalg.cond([c.reflection.sensitivity for c in p])<=3.
              and abs(p[0].reflection.crossing-p[1].reflection.crossing)>.002),
             key=route,default=None)
    if pair is None:
        return None
    record=dict(accepted=False,delta_mrad=delta.tolist(),uncertainty=error,
                method='survey_crossings',g=pair[0].reflection.g.tolist(),observations=[])
    log['survey_crossings']=record
    for row in pair:
        ref=row.reflection
        v=update@ref.g
        alpha=nearest_crossing(v,beta,ref.crossing)
        if alpha is None or abs(alpha-ref.crossing)>.012:
            return None
        actual,spots=acquire(np.array([alpha,beta]),'balance')
        point=observe_pair(v,actual,spots)
        if not np.linalg.norm(actual-[alpha,beta])<=1.e-5 or point is None:
            return None
        _,ratio,flux=point
        record['observations'].append(dict(g=ref.g.tolist(),alpha_deg=float(np.degrees(alpha)),
                views=row.views,imbalance=float(ratio),strength=float(flux),slope=row.slope))
        # An actual near-zero measurement is required for each direction.
        limit=min(.025,max(.005,.23*abs(row.slope),2.5*row.scatter))
        if flux<1500. or abs(ratio)>limit:
            return None
    record['accepted']=True
    log['balance']=record
    return target,g@update.T


def balance(pole,g,chosen,current,acquire,log,*,survey=None):
    """Locate and independently check a rocking zero without changing beta."""
    revised=check_crossings(pole,g,current,acquire,log,survey)
    if revised is not None:
        return revised
    beta=current[1]
    indexed=choose_reflection(reflections_at_beta(pole,g,chosen,beta),current[0],pole[0])
    reflection=survey_alternative(pole,g,chosen,current,indexed,survey)
    if reflection is None:
        return pole,g
    return rocking_zero(pole,g,current,reflection,acquire,log,reflection is not indexed)


def inner_bracket(points,check):
    """Propose a smaller secant bracket on a bright, monotone rocking curve."""
    x,y,flux=np.array(sorted([*points,check],key=lambda p:p[0])).T
    if (x[1]!=check[0] or min(flux)<10000. or max(abs(y))>=.86 or
            min(abs(y[[0,2]]))<.09 or abs(y[1])<.02 or y[0]*y[2]>=0.
            or np.diff(y).prod()<=0. or min(np.diff(x))<.04):
        return None
    # The hold-out frame cut the interval. Discard the endpoint with
    # its sign and use only the two observations on either side of zero.
    i=0 if y[1]*y[0]<0. else 1
    z=np.arctanh(y)
    slope=(z[i+1]-z[i])/(x[i+1]-x[i])
    broad=(z[2]-z[0])/(x[2]-x[0])
    if not .55<=slope/broad<=2.8 or abs(slope)<.075:
        return None
    zero=x[1]-z[1]/slope
    if not .07<abs(zero)<.85 or abs(zero-x[1])>.52:
        return None
    return float(zero),float(slope)


def rocking_zero(pole,g,current,reflection,acquire,log,recovered=False):
    """Measure the zero of a single reflection and check it independently."""
    beta=current[1]
    centre=reflection.crossing
    sensitivity=reflection.sensitivity[1]
    record=dict(accepted=False,observations=[],g=reflection.g.tolist(),recovered=recovered,
                crossing_deg=float(np.degrees(centre)),sensitivity=reflection.sensitivity.tolist())
    log['balance']=record
    def measure(alpha):
        target=np.array([alpha,beta])
        actual,spots=acquire(target,'balance')
        if not np.linalg.norm(actual-target)<=1.e-5:
            return None
        point=observe_pair(reflection.g,actual,spots)
        record['observations'].append(None if point is None else point.tolist())
        return point
    step=np.copysign(.00090/reflection.lever,current[0]-centre)
    first=measure(centre+step)
    if first is None:
        return pole,g
    points=[first,measure(centre-step)]
    result=infer(points)
    if result is None:
        return pole,g
    zero,slope,error=result
    derivative=(rot(centre,beta)@reflection.g)[1]*np.cos(beta)/np.linalg.norm(reflection.g)
    if abs(zero/sensitivity)>2.8:
        # Never commit a large extrapolation. Extend only the alpha probe
        # and require a sign change, consistent slopes and a measured root.
        if abs(sensitivity)<.8 or error>.08:
            return pole,g
        extension=np.copysign(abs(zero)+.65,zero)
        extra=measure(centre+.001*extension/derivative)
        if extra is None or abs(extra[1])>.9:
            return pole,g
        near=min(points,key=lambda p:abs(p[0]-zero))
        if near[1]*extra[1]>0.:
            return pole,g
        response=np.arctanh([near[1],extra[1]])
        gradient=(response[1]-response[0])/(extra[0]-near[0])
        if not .55<gradient/slope<1.8:
            return pole,g
        root=extra[0]-response[1]/gradient
        if abs(root-zero)>.55 or abs(root/sensitivity)>5.:
            return pole,g
        zero,slope=root,gradient
        record['extended']=True
    change=np.array([0.,-zero/sensitivity])
    record.update(delta_mrad=change.tolist(),uncertainty=error)
    if abs(zero)<max(.07,1.5*error):
        # A well resolved bracket can already be centred. Distinguish
        # this from an unusable fit without claiming a corrective move.
        if (abs(zero)<.07 and error<.06 and points[0][1]*points[1][1]<0.
                and min(p[2] for p in points)>5000.):
            record['centred']=True
        return pole,g
    # Probe the proposed zero. Oscillatory or saturated curves can look
    # linear at two positions and still predict a false crossing.
    check=measure(centre+.001*zero/derivative)
    if check is None:
        return pole,g
    residual=float(check[1]/slope)
    record['residual_mrad']=residual
    if abs(residual)>min(.35*abs(zero),max(.12,.16*abs(zero))) or abs(check[1])>.18:
        narrower=inner_bracket(points,check) if not record.get('extended') else None
        if narrower is None:
            return pole,g
        zero,slope=narrower
        revised=-zero/sensitivity
        if abs(revised)>.90:
            return pole,g
        confirm=measure(centre+.001*zero/derivative)
        if confirm is None or confirm[2]<10000.:
            return pole,g
        remaining=float(confirm[1]/slope)
        record['inner_residual_mrad']=remaining
        if (abs(remaining)>min(.10,.3*abs(zero))
                or abs(confirm[1])>min(.10,.45*abs(check[1]))):
            return pole,g
        change=np.array([0.,revised])
        record.update(inner_bracket=True,initial_delta_mrad=record['delta_mrad'],
                      delta_mrad=change.tolist(),residual_mrad=remaining,
                      initial_residual_mrad=residual)
    target=follow_beam(pole,-change)
    target[1]=pole[1]
    if not np.isfinite(target).all() or np.any(abs(target)>np.deg2rad([69.,29.])):
        return pole,g
    record['accepted']=True
    return target,g@rot(*pole).T@rot(*target)


def harmonic_balance(pole,g,initial,acquire,log):
    """After independent indexing, use collinear orders to refine alpha only."""
    at_pole=g@rot(*pole).T
    candidates=[]
    for i in np.flatnonzero((abs(at_pole[:,2])<.035)&(at_pole[:,1]>0)):
        y=at_pole[i]
        length=np.linalg.norm(y)
        if not 4.3<length<11.8 or y[1]/length<.78:
            continue
        r=reflections_at_beta(pole,g,[[*g[i],5000.]],pole[1],pole[0])
        if not r or abs(r[0].crossing-pole[0])>.0001:
            continue
        double=np.linalg.norm(g-2*g[i],axis=1).argmin()
        if np.linalg.norm(g[double]-2*g[i])>.035:
            continue
        first=observe_pair(g[i],pole,initial)
        second=observe_pair(g[double],pole,initial)
        if (first is None or second is None or min(first[2],second[2])<4000.
                or not .10<abs(first[1])<.88 or abs(first[1]-second[1])>.08):
            continue
        candidates.append((r[0],first))
    if not candidates:
        return pole
    reflection,base=max(candidates,key=lambda item:item[1][2])
    detail={}
    target,_=rocking_zero(pole,g,pole,reflection,acquire,detail)
    record=detail['balance']
    log['harmonic_balance']=record
    if not record['accepted']:
        return pole
    check=record['observations'][-1]
    if abs(check[1])>.35*abs(base[1]) or abs(target[0]-pole[0])>.0015:
        record['accepted']=False
        return pole
    return target
