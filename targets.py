"""Find suitable isolated crystal candidates using bright-field survey frames."""
import json
import time
import numpy as np
import cv2
from microscope import (set_mag, move_nm, acquire, observe, SearchSeries,
                        InsufficientField, leave_dark_field)
from particle_search import Particle, detect, annotate, surrounding_contrast, radial_support, single_targets
from shapes import (prisms, prism_centre, needle_segments, survey_needles, follow_ends,
                    square_outline, shaft_location, short_rod, expanded_square)
from filaments import filaments

NEEDLE_MAG = 28500
RELOCK_LIMIT_NM = 45.

def matrix(deg):
    t=np.deg2rad(deg)
    return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])

def optical_centre(m, displacement):
    # Image shift vs stage from the Titan profile, specimen coordinates in nm.
    from nanobeam import xy, point
    d=m.optics.deflectors
    step=-matrix(120.3-84.21)@displacement/.209
    d.image_shift=point(xy(d.image_shift)+step*1e-9)

def candidates(a,px,sample):
    ps=detect(a,px)
    if sample.startswith(('MgO','FeOx')):
        # Also accept strongly outlined cubes missed when a thin boundary
        # touches a dark carbon contour.
        smooth=cv2.GaussianBlur(a.astype('float32'),(0,0),.8)
        med=np.median(smooth)
        for f in (.56,.7,.8):
            mask=np.uint8(smooth<f*med)
            contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                (x,y),(w,h),_=cv2.minAreaRect(c)
                width=(np.sqrt(w*h)+1)*px
                if not (8<width<45 and min(w,h)>0.68*max(w,h) and cv2.contourArea(c)>.65*w*h): continue
                if min(x,y,len(a)-x,len(a)-y)<max(w,h):continue
                if all(np.hypot(x-p.x,y-p.y)*px>.5*width for p in ps):
                    ps.append(Particle(x,y,width,16.))
        if sample=='MgO_cubes_on_lacey':
            field=cv2.GaussianBlur(a.astype('float32'),(0,0),1.25)
            if np.median(field)>0:
                ps=whole_cubes(field/np.median(field),px,ps)
    return ps


def whole_cubes(s,px,particles):
    """Suppress false small targets inside a cube straddling a carbon strand."""
    shapes=[]
    radius=max(2,int(round(3.5/px)))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
    for level in (.84,.89,.93):
        mask=cv2.morphologyEx(np.uint8(s<level),cv2.MORPH_OPEN,kernel)
        for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            rect=cv2.minAreaRect(c)
            (x,y),(w,h),_=rect
            size=np.sqrt(w*h)*px
            if not (14<size<80 and min(w,h)>.84*max(w,h)
                    and cv2.contourArea(c)>.75*w*h and c.min()>3 and c.max()<len(s)-4):
                continue
            shapes.append((level,rect,size))
    result=list(particles)
    for level,rect,size in shapes:
        xy=np.array(rect[0])
        if not any(l!=level and np.linalg.norm(xy-r[0])*px<.09*size and abs(d-size)<.1*size
                   for l,r,d in shapes):
            continue
        box=cv2.boxPoints(rect)
        result=[p for p in result if p.diameter_nm>.66*size or
                cv2.pointPolygonTest(box,(float(p.x),float(p.y)),True)<-1.5/px]
        if all(np.linalg.norm(p.xy-xy)*px>.4*size for p in result):
            result.append(Particle(*rect[0],float(size),18.))
    return result

def recover_cube(a,px):
    """Recover a centred MgO cube when a thin support joins its outline at 190k."""
    smooth=cv2.GaussianBlur(a.astype('float32'),(0,0),1.25)
    mask=np.uint8(smooth<.8*np.median(smooth))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    centre=(len(a)-1)/2
    ps=[]
    for contour in contours:
        (x,y),(w,h),_=cv2.minAreaRect(contour)
        width=np.sqrt(w*h)*px
        if (8<width<46 and min(w,h)>.75*max(w,h) and
                cv2.contourArea(contour)>.76*w*h and
                np.hypot(x-centre,y-centre)<.32*len(a)):
            ps.append(Particle(x,y,width,16.))
    return ps

def centre(m,sample,out):
    series = SearchSeries()
    try:
        if sample.startswith(('nanotubes','needles','Ag')):
            return large_field(m, sample, out, series)
        return _centre_particle(m, sample, out, series)
    finally:
        log = dict(preflights=series.checks, ceta_images=series.images, frames=series.frames)
        (out/'search_camera.json').write_text(json.dumps(log, indent=2), encoding='utf-8')


def compact_match(before, after, old_px, px, target):
    """Carry a compact target across an XY move or a change of image scale."""
    c=(len(before)-1)*.5
    x,y=np.rint(target.xy).astype(int)
    r=min(int(np.clip(1.65*target.diameter_nm+9.,32.,60.)/old_px),
          x,y,len(before)-x-1,len(before)-y-1)
    k=old_px/px
    u=int(round(r*k))
    if r<10 or 2*u+3>=len(after) or after.shape!=before.shape:
        return None
    def features(a):
        med=float(np.median(a))
        if med<=0:
            return np.zeros_like(a,dtype='float32')
        s=np.clip(a.astype('float32')/med,.45,1.55)
        return cv2.GaussianBlur(s,(0,0),1.1)-cv2.GaussianBlur(s,(0,0),7.)
    tpl=cv2.resize(before[y-r:y+r+1,x-r:x+r+1].astype('float32'),(2*u+1,)*2)
    tpl=features(tpl)
    if tpl.std()<1.e-4:
        return None
    match=cv2.matchTemplate(features(after),tpl,cv2.TM_CCOEFF_NORMED)
    # A change of magnification also changes defocus and allows image
    # walk. In the same step we just commanded a move to the centre.
    zoom=k>1.15
    origin=c+(target.xy-c)*k if zoom else np.full(2,c)
    radius=38. if zoom else .60*np.linalg.norm(target.xy-c)*px+35.
    j,i=np.ogrid[:match.shape[0],:match.shape[1]]
    mask=np.uint8((i+u-origin[0])**2+(j+u-origin[1])**2<(radius/px)**2)
    _,peak,_,loc=cv2.minMaxLoc(match,mask=mask)
    centre=np.array(loc)+u+k*(target.xy-[x,y])
    cv2.circle(mask,loc,max(2,int(5./px)),0,-1)
    other=cv2.minMaxLoc(match,mask=mask)[1]
    if not np.isfinite(peak) or peak<.4 or peak<1.12*other:
        return None
    return Particle(*centre,target.diameter_nm,30.*peak),dict(
        centre_px=centre.tolist(),peak=peak,alternative=other,zoom=bool(zoom))


def enclosing_candidate(image,px,feature,particles):
    """Require the independently detected centre and four measured sides."""
    if not 0.<px<=1. or feature.diameter_nm>=20.:
        return None
    possible=[p for p in particles if max(24.,1.65*feature.diameter_nm)<p.diameter_nm<53.
              and 14.<np.linalg.norm(p.xy-feature.xy)*px<.54*p.diameter_nm]
    if len(possible)!=1:
        return None
    hint=possible[0]
    # Do not just expand the search radius until a large neighbour fits.
    # Require a bound on the independent centre, size and containment.
    square=square_outline(image,px,feature.xy,radius_nm=.54*hint.diameter_nm)
    if (square is None or np.linalg.norm(square.xy-hint.xy)*px>3.
            or abs(square.diameter_nm-hint.diameter_nm)>.12*hint.diameter_nm):
        return None
    return square


def _centre_particle(m, sample, out, series):
    n=0
    previous=None
    last=None
    for mag,df,limit in [(94000,-8500,65),(190000,-3500,17)]:
        set_mag(m,mag)
        m.optics.focusing.tem.defocus=df*1e-9
        observe("survey", mag=mag, df=df, limit=limit)
        for attempt in range(6):
            try:
                a,px,info=acquire(m,series=series)
            except InsufficientField as exc:
                if previous is not None or attempt>=2:
                    raise
                observe("retry",reason=str(exc))
                leave_dark_field(m)
                continue
            ps=candidates(a,px,sample)
            if (not ps and previous is not None and mag==190000 and
                    sample in ('MgO_cubes_on_lacey','MgO_small_cubes')):
                ps=recover_cube(a,px)
            c=(len(a)-1)/2
            def rank(p):
                d=np.linalg.norm(p.xy-c)*px
                size=p.diameter_nm
                if previous is not None:
                    return -d-2*abs(size-previous)
                goal=9 if sample.startswith('Au') else 25 if sample.startswith(('MgO_cubes','MgO_Au')) else 16
                return -d/200-1.4*abs(np.log(size/goal))+min(p.strength,40)/32
            usable=[p for p in ps if np.linalg.norm(p.xy-c)<.44*len(a) and
                    (previous is not None or p.strength>=11)]
            if previous is None and usable:
                evidence=radial_support(a,px,usable)
                series.frames[-1]['edge_coverage']=evidence
                usable=[q for q,r in zip(usable,evidence) if r>=.60]
                selected=single_targets(a,px,usable,ps)
                if selected!=usable:
                    series.frames[-1]['isolation']=dict(
                        candidates=len(usable),isolated=len(selected),
                        expanded=all(np.linalg.norm(p.xy-c)>=.44*len(a) for p in selected))
                usable=selected
            if previous is None and len(usable)>1:
                penalties=surrounding_contrast(a,px,usable)
                base=np.array([rank(t) for t in usable])
                index=int(np.argmax(base-penalties))
                p=usable[index]
                series.frames[-1]['selection']=dict(
                    xy_px=p.xy.tolist(),penalty=penalties[index],
                    first_choice_changed=bool(index!=np.argmax(base)),
                    original_penalty=penalties[int(np.argmax(base))])
            else:
                p=max(usable,key=rank,default=None)
            if last is not None:
                before,old_px,old=last
                match=compact_match(before,a,old_px,px,old)
                if match is not None:
                    tracked,log=match
                    change=p is None or np.linalg.norm(p.xy-tracked.xy)*px>max(7.,previous*.40)
                    if change:
                        log['edge_coverage']=radial_support(a,px,[tracked])[0]
                        change=log['edge_coverage']>=.60
                    log['used']=bool(change)
                    series.frames[-1]['match']=log
                    if change:
                        p=tracked
                        ps.append(p)
                # A support can bisect a particle into two apparently small
                # regions. Only expand when all four sides agree locally.
                if mag==190000 and p is not None and p.diameter_nm<20 and np.median(a)>0:
                    field=a.astype('float32')/float(np.median(a))
                    q=square_outline(field,px,p.xy)
                    if q is None:
                        q=enclosing_candidate(field,px,p,ps)
                        if q is not None:
                            series.frames[-1]['enclosing_detection_nm']=((q.xy-p.xy)*px).tolist()
                    if q is None and match is not None and log['zoom'] and np.linalg.norm(
                            tracked.xy-p.xy)*px<4.:
                        q=expanded_square(before,old_px,old,a,px,tracked)
                        if q is not None:
                            series.frames[-1]['enclosing_square_nm']=((q.xy-tracked.xy)*px).tolist()
                    if q is not None and q.diameter_nm>1.65*p.diameter_nm:
                        series.frames[-1]['outline_nm']=q.diameter_nm
                        p=q
                        ps.append(q)
                if mag==190000 and p is not None:
                    rod=short_rod(a,px,p)
                    if rod is not None:
                        series.frames[-1]['rod_midpoint_nm']=((rod.xy-p.xy)*px).tolist()
                        p=rod
                        ps.append(p)
            base=out/f'search{n}'
            annotate(a,ps,p,px,base.with_suffix('.png'))
            observe("particle", path=base.with_suffix('.png'), count=len(ps),
                    usable=len(usable), target=p, pixels=px, mid=c, limit=limit, camera=info)
            np.save(base,a)
            n+=1
            if p is None:
                if previous is not None: raise ValueError('Lost particle')
                move_nm(m,560,0)
                continue
            previous=p.diameter_nm
            last=a,px,p
            offset=matrix(84.21)@((p.xy-c)*px*[1,-1])
            print(mag,'size',round(previous,1),'offset',offset)
            if np.linalg.norm(offset)<=limit:
                break
            move_nm(m,*(offset/.88))
        else:raise ValueError('No centred crystal')
    optical_centre(m,offset)
    observe("centered", offset=offset)
    return df,previous,(a,px,offset,mag,84.2129)



def track_patch(before, after, xy, px, target):
    """Match a moving target inside the plausible residual of an XY move."""
    n=len(before)
    c=(n-1)/2
    x,y=np.rint(xy).astype(int)
    # A local patch keeps a stationary illumination rim away from a
    # small particle. For long objects keep the broader surroundings.
    extended=hasattr(target,'ends')
    width=185 if extended else int(np.clip(1.3*target.diameter_nm/px,18,50))
    r=min(width,x,y,n-x-1,n-y-1)
    if r<12:
        raise ValueError('Registration patch is clipped')
    if not extended:
        # Limit the influence of a more strongly diffracting support
        # beside the target. Register the same local edges at each step.
        before=np.clip(before,.60,1.40)
        after=np.clip(after,.60,1.40)
    elif min(np.mean(before>.4),np.mean(after>.4))<.999:
        before,after=survey_texture(before),survey_texture(after)
    template=before[y-r:y+r+1,x-r:x+r+1]
    if template.std()<=1e-6:
        raise ValueError('No particle texture for registration')
    corr=cv2.matchTemplate(after,template,cv2.TM_CCOEFF_NORMED)
    # The observed stage scale is 0.84 +/- 0.12. Allow large departures
    # from the commanded displacement plus backlash in both axes.
    radius=.60*np.linalg.norm(xy-c)+40./px
    j,i=np.ogrid[:corr.shape[0],:corr.shape[1]]
    mask=np.uint8((i+r-c)**2+(j+r-c)**2<radius**2)
    _,score,_,loc=cv2.minMaxLoc(corr,mask=mask)
    if not np.isfinite(score) or score<.17:
        raise ValueError('Weak particle registration')
    return xy-[x,y]+np.array(loc)+r,score


def large_field(m,sample,out,series):
    detector={'nanotubes':filaments,'needles':survey_needles,'Ag':prisms}[sample.split('_')[0]]
    mag,n,angle=(NEEDLE_MAG,512,83.7769) if detector==survey_needles else (17500,1024,83.62678)
    df=-15000
    set_mag(m,mag)
    m.optics.focusing.tem.defocus=df*1e-9
    m.optics.intensity=.65
    observe('survey',mag=mag,df=df,limit=32)
    c=(n-1)/2
    blocked=0
    for i in range(16):
        try:
            a,px,info=acquire(m,n,series=series)
        except InsufficientField as exc:
            if blocked>=2:
                raise
            blocked+=1
            observe("retry",reason=str(exc))
            leave_dark_field(m)
            continue
        med=float(np.median(a))
        if not np.isfinite(med) or med<0:
            raise ValueError('Invalid survey brightness')
        # A partially obscured frame can have a safe current but a zero
        # median. Leave it out of the search without dividing by zero.
        s=a.astype('float32')/med if med>0 else None
        ps=list(detector(s,px)) if s is not None else []
        ps=[p for p in ps if np.max(abs(p.xy-c))<c-38]
        target=max(ps,key=lambda p:p.strength-13*np.linalg.norm(p.xy-c)/n,default=None)
        annotate(a,ps,target,px,out/f'wide{i}.png')
        observe('particle',path=out/f'wide{i}.png',count=len(ps),usable=len(ps),
                target=target,pixels=px,mid=c,limit=32,camera=info,wide=True)
        if target is not None:break
        # Cover neighbouring fields in a square spiral. Avoid repeatedly
        # following the same empty strip along a support grid.
        direction=int(np.floor(np.sqrt(4*i+1)))-1
        move_nm(m,*(n*px*.94*np.array([(0,1),(1,0),(0,-1),(-1,0)])[direction%4]))
    else:
        raise ValueError('No complete particle in survey')
    xy=target.xy
    np.save(out/'wide.npy',a)
    for i in range(7):
        if detector==prisms and np.linalg.norm(xy-c)*px<32:
            refined=prism_centre(s,px,xy,target.diameter_nm)
            if refined is not None:
                series.frames[-1]['contour_correction_px']=(refined-xy).tolist()
                xy=refined
        offset=matrix(angle)@((xy-c)*px*[1,-1])
        print('wide',xy,'offset',offset,flush=True)
        if np.linalg.norm(offset)<32:break
        old=s.astype('float32')
        move_nm(m,*(offset/.86))
        a,px,_=acquire(m,n,series=series)
        med=float(np.median(a))
        if med<=0 or not np.isfinite(med):
            raise ValueError('Lost target illumination during translation')
        s=a.astype('float32')/med
        xy,score=track_patch(old,s,xy,px,target)
        measured=None
        if hasattr(target,'ends'):
            measured=follow_ends(s,px,target,xy,thin=detector==filaments)
            if measured is not None:
                xy=measured
        observe('tracked_field',image=a,verified_ends=measured is not None,
                distance_nm=np.linalg.norm(xy-c)*px,score=score)
        np.save(out/f'track{i}.npy',a)
    else:
        raise ValueError('Unstable particle registration')
    # The deflector increment is calibrated for the upcoming 190 kx
    # diffraction view. No exposure is made at an intermediate step.
    optical_centre(m,offset)
    observe('centered',offset=offset)
    return df,target.diameter_nm,(a,px,offset,mag,angle)


def register_final(before, after, px, angle, offset):
    """Re-identify the survey patch with the illumination centered on the optic axis."""
    n=len(before)
    r=int(.32*n)
    start=n//2-r
    end=n//2+r
    # A large patch retains endpoints or support features for long particles.
    def filtered(a):
        a=a.astype('float32')
        median=np.median(a)
        if median>0 and a.min()>=0 and np.mean(a>.4*median)<.98:
            return survey_texture(a/median)
        return a-cv2.GaussianBlur(a,(0,0),6)
    q=cv2.matchTemplate(filtered(after),filtered(before)[start:end,start:end],
                        cv2.TM_CCOEFF_NORMED)
    _,score,_,(x,y)=cv2.minMaxLoc(q)
    if score<.13 or min(x,y,q.shape[1]-x-1,q.shape[0]-y-1)<2:
        return None,score
    def sub(l,c,r):
        d=float(l+r-2*c)
        return .5*float(l-r)/d if d < -1e-8 else 0.
    delta=np.array([x+sub(*q[y,x-1:x+2]),y+sub(*q[y-1:y+2,x])])-start
    return offset+matrix(angle)@(delta*px*[1,-1]),score


def contrast_envelope(before,after,px,angle,offset):
    """Register the spatial extent of contrast when fine details fade at a tilt.

    Use absolute local contrast, with the slow background removed a second
    time. Require a distinct peak in both directions and agreement with the
    signed image, which has different sensitivity to diffraction contrast.
    """
    n=len(before)
    if (before.shape!=after.shape or before.shape!=(n,n) or n<256 or
            not 0.<px<=1. or not np.isfinite(after).all()):
        return None
    def feature(image):
        image=image.astype('float32')
        high=abs(image-cv2.GaussianBlur(image,(0,0),4.))
        return cv2.GaussianBlur(high,(0,0),4.)-cv2.GaussianBlur(high,(0,0),16.)
    a,b=feature(before),feature(after)
    scores=[]
    points=[]
    lo=int(.19*n)
    def sub(l,c,r):
        den=float(l)+float(r)-2*float(c)
        return .5*float(l-r)/den if den < -1.e-8 else 0.
    for sign,first,second in ((1,a,b),(-1,b,a)):
        patch=first[lo:-lo,lo:-lo]
        if patch.std()<1.e-5:
            return None
        q=cv2.matchTemplate(second,patch,cv2.TM_CCOEFF_NORMED)
        _,peak,_,(x,y)=cv2.minMaxLoc(q)
        if not peak>=.48 or min(x,y,q.shape[0]-1-x,q.shape[0]-1-y)<2:
            return None
        delta=np.array([x+sub(*q[y,x-1:x+2]),y+sub(*q[y-1:y+2,x])])-lo
        cv2.circle(q,(x,y),14,0.,-1)
        if peak<1.25*q.max():
            return None
        points.append(offset+sign*matrix(angle)@(delta*px*[1,-1]))
        scores.append(peak)
    if np.linalg.norm(points[0]-points[1])>1.2:
        return None
    pos=np.mean(points,axis=0)
    patch,score=register_final(before,after,px,angle,offset)
    if (patch is None or score<.15 or np.linalg.norm(pos-patch)>2.5
            or np.linalg.norm(pos-offset)>RELOCK_LIMIT_NM):
        return None
    return dict(centre_nm=pos.tolist(),score=float(min(scores)),patch_score=float(score))


def field_registration(before, after, px, angle, offset, expected):
    """Recover a weak central patch using the wider fixed-tilt overlap.

    A parallel edge can leave the displacement along its length entirely
    unconstrained. Include nearby texture and both endpoints when present.
    Verify a unique peak twice, swapping template and image.
    """
    n=len(before)
    if before.shape!=after.shape or before.shape!=(n,n):
        return None
    axes=matrix(angle)@np.diag([px,-px])
    delta=np.rint(np.linalg.solve(axes,np.subtract(expected,offset))).astype(int)
    k=max(6,int(np.ceil(RELOCK_LIMIT_NM/px)))
    def features(image):
        med=float(np.median(image))
        if med<=0 or not np.isfinite(med):
            return None
        x=image.astype('float32')/med
        if np.mean(x<.4)>.015:
            return survey_texture(x)
        x=np.clip(x,.5,1.45)
        return x-cv2.GaussianBlur(x,(0,0),5.)
    a,b=features(before),features(after)
    if a is None or b is None:
        return None
    def sub(l,c,r):
        d=float(l)+float(r)-2.*float(c)
        return .5*float(l-r)/d if d < -1.e-8 else 0.
    points=[]
    peaks=[]
    others=[]
    for sign,first,second in ((1,a,b),(-1,b,a)):
        start=np.maximum(2,2+k-sign*delta)
        end=np.minimum(n-2,n-2-k-sign*delta)
        if np.min(end-start)<n//2:
            return None
        x,y=start
        u,v=end
        dx,dy=sign*delta
        template=first[y:v,x:u]
        search=second[y+dy-k:v+dy+k,x+dx-k:u+dx+k]
        if template.std()<1.e-5:
            return None
        corr=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
        _,peak,_,(i,j)=cv2.minMaxLoc(corr)
        if not np.isfinite(peak) or peak<.24 or min(i,j,2*k-i,2*k-j)<1:
            return None
        shift=np.array([i-k+sub(*corr[j,i-1:i+2]),j-k+sub(*corr[j-1:j+2,i])])
        cv2.circle(corr,(i,j),3,0.,-1)
        other=float(corr.max())
        if peak<1.4*other:
            return None
        points.append(offset+axes@(delta+sign*shift))
        peaks.append(peak)
        others.append(other)
    centre=np.mean(points,axis=0)
    error=float(np.linalg.norm(points[0]-points[1]))
    if error>max(.75,.55*px) or np.linalg.norm(centre-expected)>RELOCK_LIMIT_NM:
        return None
    return dict(centre_nm=centre.tolist(),score=min(peaks),alternate_scores=others,
                reciprocal_error_nm=error)


def local_registration(before, after, px, angle, offset, expected, *, radius_nm=None):
    """Verify a weak match at two or more spatial scales around the target."""
    n=len(before)
    axes=matrix(angle)@np.diag([px,-px])
    x,y=np.rint((n-1)/2+np.linalg.solve(axes,offset)).astype(int)
    r=min(int(.24*n),x,y,n-x,n-y)
    if r<n//8:
        return None
    if radius_nm is not None:
        r=min(r,int(radius_nm/px))
        if r<12:
            return None
    def features(a,scale):
        a=a.astype('float32')
        return (cv2.GaussianBlur(a,(0,0),scale)-
                cv2.GaussianBlur(a,(0,0),max(6.,scale*6)))
    def sub(a,b,c):
        denom=float(a+c-2*b)
        return .5*float(a-c)/denom if denom < -1.e-8 else 0.
    estimates=[]
    for scale in (.75,1.5,3.):
        template=features(before,scale)[y-r:y+r,x-r:x+r]
        if template.std()<1.e-5:
            continue
        q=cv2.matchTemplate(features(after,scale),template,cv2.TM_CCOEFF_NORMED)
        _,peak,_,(u,v)=cv2.minMaxLoc(q)
        if (not np.isfinite(peak) or peak<.09 or
                min(u,v,q.shape[1]-u-1,q.shape[0]-v-1)<2):
            continue
        d=np.array([u-x+r+sub(*q[v,u-1:u+2]),v-y+r+sub(*q[v-1:v+2,u])])
        centre=offset+axes@d
        if np.linalg.norm(centre-expected)>RELOCK_LIMIT_NM:
            continue
        q[max(0,v-10):v+11,max(0,u-10):u+11]=0.
        if peak<1.12*q.max():
            continue
        estimates.append((centre,peak,scale))
    if len(estimates)<2:
        return None
    points=np.array([a[0] for a in estimates])
    inliers=np.linalg.norm(points-np.median(points,axis=0),axis=1)<=max(2.,3*px)
    if inliers.sum()<2:
        return None
    return dict(centre_nm=np.median(points[inliers],axis=0).tolist(),
                score=float(np.median([q[1] for q,k in zip(estimates,inliers) if k])),
                scales_px=[q[2] for q,k in zip(estimates,inliers) if k])


def compact_registration(before,after,px,angle,offset,patch):
    """Exclude a nearby support edge with a reciprocal 50 nm particle crop."""
    if not 0.<px<=1.:
        return None
    match=local_registration(before,after,px,angle,offset,patch,radius_nm=25.)
    if match is None or not match['score']>=.55:
        return None
    pos=np.asarray(match['centre_nm'])
    if not np.linalg.norm(pos-patch)<=1.5:
        return None
    back=local_registration(after,before,px,angle,pos,offset,radius_nm=25.)
    if (back is None or not back['score']>=.55
            or not np.linalg.norm(back['centre_nm']-offset)<=1.):
        return None
    return dict(centre_nm=pos,score=min(match['score'],back['score']))


def outline_registration(before,after,px,angle,offset,expected):
    """Cross-check weakly correlated views using closed, matching outlines."""
    if before.shape!=after.shape:
        return None
    axes=matrix(angle)@np.diag([px,-px])
    c=(len(before)-1)/2
    def find(a,pos,radius):
        med=float(np.median(a))
        if med<=0:
            return None
        xy=c+np.linalg.solve(axes,pos)
        return square_outline(a.astype('float32')/med,px,xy,radius,contains=False)
    ref=find(before,offset,4.)
    if ref is None:
        return None
    new=find(after,expected,30.)
    if new is None or abs(np.log(ref.diameter_nm/new.diameter_nm))>.19:
        return None
    # An apparent quarter turn describes the same set of four edges.
    twist=abs(np.angle(np.exp(4j*(ref.edge_angle-new.edge_angle)))/4.)
    if twist>np.deg2rad(5):
        return None
    return dict(centre_nm=(axes@(new.xy-c)).tolist(),reference_nm=(axes@(ref.xy-c)).tolist(),
                widths_nm=[ref.diameter_nm,new.diameter_nm],edge_rotation_deg=float(np.degrees(twist)))


def untilt_field(image, ab, angle, *, shear=False):
    """Map the held-angle view to the reference plane about the image centre."""
    if not np.any(ab):
        return image
    h,w=image.shape
    c=np.array([(w-1)/2,(h-1)/2])
    # Detector y points down. The projected specimen X and Y scales are
    # respectively cos(beta) and cos(alpha) in the Titan Twin.
    axes=matrix(angle)@np.diag([1.,-1.])
    projection=np.diag(np.cos(ab[::-1]))
    if shear:
        projection[0,1]=np.sin(ab[0])*np.sin(ab[1])
    expand=axes.T@np.linalg.inv(projection)@axes
    return cv2.warpAffine(image.astype(np.float32),np.column_stack([expand,c-expand@c]),(w,h),
                          flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)


def drift_lead(measured,expected,score,elapsed,*,horizon_s=25.):
    """Bound extrapolation during the local Twin's slow atomic image calculation."""
    drift=np.subtract(measured,expected)
    distance=np.linalg.norm(drift)
    # Very small displacements may be registration noise or defocus error.
    if (not np.isfinite([distance,score,elapsed]).all() or score<.25 or
            elapsed<10 or distance<3 or distance/elapsed>.6):
        return np.zeros(2)
    # Aim partway through acquisition. Limit the extra shift to 8 nm,
    # and to less than the displacement already measured.
    return drift*min(.8,horizon_s/elapsed,8/distance)


def needle_relock(before, after, px, angle, ab, offset, expected, *, profile_view=None):
    """Match both ends of the original needle in the held-tilt image."""
    axes = matrix(angle) @ np.diag([1., -1.])
    centre = (len(before)-1)/2
    alpha, beta = ab
    # In-plane part of Ry(beta) Rx(alpha), including the shear term.
    projection = np.array([[np.cos(beta), np.sin(alpha)*np.sin(beta)],
                           [0., np.cos(alpha)]])
    inverse = np.linalg.inv(projection)
    z_shift = np.array([np.sin(beta)*np.cos(alpha), -np.sin(alpha)])

    def consensus(image, predicted, reference=None, *, refine=False):
        matches = []
        for level, tips, width in needle_segments(image, px, refine=refine):
            ends = ((tips-centre)*px) @ axes.T
            if reference is not None:
                ref, diameter = reference
                # The needle rests above the support. Estimate the height
                # of its centre from its apparent diameter in the survey.
                ends = (ends + .5*diameter*z_shift) @ inverse.T
                if (ends[1]-ends[0]) @ (ref[1]-ref[0]) < 0:
                    ends = ends[::-1]
                # A partial contour, another orientation or a different
                # length produces incompatible displacements at the tips.
                mismatch = np.linalg.norm((ends[1]-ends[0]) - (ref[1]-ref[0]))
                if not .55 < width/diameter < 1.85 or mismatch > max(4*px, .05*np.linalg.norm(ref[1]-ref[0])):
                    continue
            elif matches:
                # Match endpoint order even when contours straddle a diagonal.
                first = matches[0][1]
                if (ends[1]-ends[0]) @ (first[1]-first[0]) < 0:
                    ends = ends[::-1]
            limit = RELOCK_LIMIT_NM if reference is not None else 20.
            if np.linalg.norm(ends.mean(axis=0)-predicted) < limit:
                matches.append((level, ends, width))
        # Weak contrast in either view can leave only two valid levels. Check
        # the intervening thresholds on this same image before giving up.
        if not refine and len(matches) == 2 and matches[0][0] != matches[1][0]:
            return consensus(image, predicted, reference, refine=True)
        if len(matches) < 3:
            return None
        # Require agreement at distinct thresholds, with no competing
        # needle near the predicted centre.
        if len({v[0] for v in matches}) != len(matches):
            return None
        tips = np.array([v[1] for v in matches])
        residual = np.linalg.norm(tips-np.median(tips, axis=0), axis=2)
        keep = residual.max(axis=1) <= 3*px
        if keep.sum() < 3 or keep.sum()*2 <= len(tips):
            return None
        return (np.median(tips[keep], axis=0),
                float(np.median(np.array([v[2] for v in matches])[keep])), int(keep.sum()))

    ref = consensus(before, offset)
    if ref is None:
        return None
    found = consensus(after, expected, ref[:2])
    if found is None and profile_view is not None:
        # Near a zone the interior can lose almost all its dark contrast.
        # Verify a new profile at both ends in the common untilted plane.
        tips,diameter,levels=ref
        pixels=centre+tips@axes/px
        advance=expected-offset-.5*diameter*(inverse@z_shift)
        delta=axes.T@advance/px
        first=shaft_location(before,pixels,diameter/px,RELOCK_LIMIT_NM/px)
        last=shaft_location(profile_view,pixels+delta,diameter/px,RELOCK_LIMIT_NM/px)
        if first is None or last is None:
            return None
        drift=px*(axes@(last.pop('xy')-first.pop('xy')-delta))
        baseline=tips.mean(axis=0)
        measured=baseline+expected-offset+drift
        if np.linalg.norm(measured-expected)>=RELOCK_LIMIT_NM:
            return None
        return dict(centre_nm=measured.tolist(),reference_nm=baseline.tolist(),
                    profile=[first,last],levels=[levels,0],
                    length_nm=float(np.linalg.norm(tips[1]-tips[0])))
    if found is None:
        return None
    return dict(centre_nm=found[0].mean(axis=0).tolist(),
                reference_nm=ref[0].mean(axis=0).tolist(),
                tip_displacements_nm=(found[0]-ref[0]).tolist(),
                length_nm=float(np.linalg.norm(ref[0][1]-ref[0][0])),
                levels=[ref[2], found[2]])


def held_position(last,after,px,rotation,ab,pos):
    """Check the last registered position at fixed tilt against a fresh image."""
    from lens_drift import held_motion
    motion=held_motion(last,after)
    if motion is None:
        return None
    shift,coherence=motion
    a,b=ab
    projected=matrix(rotation)@(shift*px*[1.,-1.])
    delta=np.linalg.solve([[np.cos(b),np.sin(a)*np.sin(b)],[0.,np.cos(a)]],projected)
    if not np.linalg.norm(delta)<=12.:
        return None
    # The phase estimate covers the full field. Check the local support in
    # both directions so a substrate edge alone cannot place the particle.
    anchor=untilt_field(last,ab,rotation,shear=True)
    view=untilt_field(after,ab,rotation,shear=True)
    patch,score=register_final(anchor,view,px,rotation,pos)
    if patch is None or not score>=.18 or not np.linalg.norm(patch-pos-delta)<=3.:
        return None
    back,reverse=register_final(view,anchor,px,rotation,patch)
    if back is None or not reverse>=.18 or not np.linalg.norm(back-pos)<=2.:
        return None
    if min(score,reverse)<.45:
        # When contrast fades on zone, a reciprocal but weak patch needs
        # an independently measured, matching boundary in both images.
        if px>1. or coherence<.84:
            return None
        shape=outline_registration(anchor,view,px,rotation,pos,pos+delta)
        if (shape is None or not np.linalg.norm(shape['reference_nm']-pos)<=2.
                or not np.linalg.norm(shape['centre_nm']-pos-delta)<=2.
                or not np.linalg.norm(shape['centre_nm']-patch)<=2.):
            return None
    return dict(centre_nm=(pos+delta).tolist(),drift_nm=delta.tolist(),
                coherence=float(coherence),score=float(min(score,reverse)))


def relock(m,reference,df,result,out,*,hold_tilt=False,reference_time=None,predict=False,
           shared_optics=False):
    from nanobeam import point
    from rocking import tilt
    before,px,offset,mag,angle=reference
    goal=np.array(result['alpha_beta_rad'])
    def travel(a,b):
        for v in np.linspace(a,b,int(np.linalg.norm(b-a)/.035)+2)[1:-1]:
            tilt(m,v)
        tilt(m,b,True)
    if not hold_tilt:
        travel(goal,np.zeros(2))
    def read_stage():
        pos=m.specimen.stage.position
        return np.array([pos.a,pos.b])
    start=read_stage()
    if hold_tilt and np.linalg.norm(start-goal)>.0002:
        raise ValueError('Unexpected tilt before in-place registration')
    try:
        set_mag(m,mag)
        # The shared path is already at the tilt used for the survey reference.
        if not shared_optics:
            m.optics.deflectors.beam_tilt=point(-np.array(result['tilt_mrad']),1e-3)
        m.optics.focusing.tem.defocus=df*1e-9
        level=.65 if mag<46000 else .62
        if not shared_optics or m.optics.intensity!=level:
            m.optics.intensity=level
        timed = predict and hold_tilt
        overview=None
        expected=offset+np.array(result.get('survey_tilt_mrad',result['tilt_mrad']))*df*.001
        # The jump that caused loss has already been measured. Do not
        # extrapolate it as ongoing drift while the HRTEM frame is computed.
        expected=expected+np.asarray(result.get('recovered_offset_nm',[0.,0.]))
        if timed:
            sequence=SearchSeries()
            timing={}
            # Detect small particles at full survey sampling. After the
            # tilt, the task is to track the texture of the entire field.
            size=512 if len(before)==1024 and mag==17500 else len(before)
            after,px_new,_=acquire(m,size,series=sequence,timing=timing)
            acquired=time.monotonic()-timing['ceta_s']
            if size!=len(before):
                if not np.isclose(px_new*size,px*len(before)):
                    raise ValueError('Changed survey field')
                half=cv2.resize(before.astype(np.float32),(size,size),interpolation=cv2.INTER_AREA)
                view=untilt_field(after,start,angle,shear=True)
                test,confidence=register_final(half,view,px_new,angle,offset)
                usable=(test is not None and confidence>=.45 and
                        np.linalg.norm(test-expected)<.85*RELOCK_LIMIT_NM)
                overview=dict(size=size,confidence=confidence,used=bool(usable))
                if usable:
                    before,px=half,px_new
                else:
                    # A new size must pass its own screen preflight.
                    np.save(out/'relock_preview.npy',after)
                    after,px_new,_=acquire(m,len(before),series=sequence,timing=timing)
                    acquired=time.monotonic()-timing['ceta_s']
        else:
            after,px_new,_=acquire(m,len(before))
        if not np.isclose(px_new,px):raise ValueError('Changed survey scale')
        np.save(out/'relock.npy',after)
        end=read_stage()
        if hold_tilt and np.linalg.norm(end-start)>1e-6:
            raise ValueError('Stage moved during in-place registration')
        view=untilt_field(after,end,angle,shear=predict) if hold_tilt else after
        new,score=register_final(before,view,px,angle,offset)
        local=None
        outline=None
        if timed and mag>=94000 and (new is None or score<.24 or
                                      np.linalg.norm(new-expected)>RELOCK_LIMIT_NM):
            local=local_registration(before,view,px,angle,offset,expected)
            if local is not None:
                local['raw_score']=score
                new=np.array(local['centre_nm'])
                score=local['score']
            else:
                outline=outline_registration(before,view,px,angle,offset,expected)
                if outline is not None:
                    new=np.array(outline['centre_nm'])
        # The 28.5 kx survey is used only for long ZnO needles. A template
        # dominated by parallel edges can slide along the shaft.
        tips = None
        patch = new
        if hold_tilt and mag == NEEDLE_MAG:
            # A strong patch can still slide along a long shaft. If its
            # outline fades, always try both endpoint profiles at held tilt.
            tips = needle_relock(before, after, px, angle, end, offset, expected,
                                 profile_view=view if timed else None)
            if tips is not None:
                new = np.array(tips['centre_nm'])
        field=None
        if (timed and tips is None and outline is None and local is None and
                (new is None or score<.25 or np.linalg.norm(new-expected)>RELOCK_LIMIT_NM)):
            alt=field_registration(before,view,px,angle,offset,expected)
            if alt is not None and (new is None or alt['score']>=1.25*score):
                field=dict(alt,raw_score=score)
                new=np.array(field['centre_nm'])
                score=field['score']
        # A large tilt can change the initial template's contrast. The
        # immediately preceding probe check at the same pose is a second
        # reference. Require agreement of the patch and reciprocal field.
        arrival=None
        same_pose=(result.get('arrival_tilt_rad') is not None
                   and np.linalg.norm(np.subtract(result['arrival_tilt_rad'],end))<1.e-5)
        if timed and same_pose and result.get('arrival_check'):
            index=result['arrival_check']
            folder=out/'probe'
            frame=folder/f'field-{index}.npy'
            last=np.load(frame)
            pos=offset+np.asarray(result['recovered_offset_nm'])
            held=held_position(last,after,px,angle,end,pos)
            if held is not None:
                centre=np.asarray(held['centre_nm'])
                # The shaft of a long particle can match far from its tips.
                # Prefer the held-tilt measurement over an inconsistent patch.
                replace=new is None or np.linalg.norm(new-centre)>8.
                if replace and (tips is not None or outline is not None):
                    raise ValueError('Particle outline and held field disagree')
                if replace:
                    new,score=centre,held['score']
                arrival=dict(check=index,held=held,replaced=bool(replace))
            if new is None and last.shape==view.shape:
                anchor=untilt_field(last,start,angle,shear=True)
                alt=field_registration(anchor,view,px,angle,pos,pos)
                patch,conf=register_final(anchor,view,px,angle,pos)
                if (alt and alt['score']>=.25 and patch is not None and conf>=.25
                        and np.linalg.norm(patch-alt['centre_nm'])<=max(2.,2*px)
                        and np.linalg.norm(patch-pos)<12.):
                    new=patch
                    score=min(conf,alt['score'])
                    arrival=dict(check=index,field=alt,patch_score=conf)
        valid=new is not None and np.linalg.norm(new-expected)<RELOCK_LIMIT_NM
        elapsed=time.monotonic()-reference_time if reference_time is not None else 0.
        lead=np.zeros(2)
        if hold_tilt and valid:
            if tips is None:
                lead=drift_lead(new,expected,score,elapsed)
            else:
                # Compare like with like. The search patch can be several nm
                # off the tip midpoint before any drift has occurred.
                baseline = np.array(tips['reference_nm']) + (expected-offset)
                tips['drift_nm'] = (new-baseline).tolist()
                # Two independent tip fits support a longer forecast during
                # atomic imaging. Retain the 8 nm and 80% displacement caps.
                lead=drift_lead(new,baseline,score,elapsed,horizon_s=50.)
        result['relock']=dict(score=score,accepted=bool(valid),expected_nm=expected.tolist(),
                              hold_tilt=hold_tilt,stage_deg=np.degrees([start,end]).tolist(),
                              elapsed_s=elapsed,lead_nm=lead.tolist(),
                              measured_nm=new.tolist() if new is not None else None)
        if hold_tilt and mag == NEEDLE_MAG:
            result['relock'].update(needle=tips, patch_nm=None if patch is None else patch.tolist())
        if local is not None:
            result['relock']['local_fit']=local
        if field is not None:
            result['relock']['field_fit']=field
        if arrival is not None:
            result['relock']['arrival_fit']=arrival
        if outline is not None:
            result['relock']['outline']=outline
        if overview is not None:
            result['relock']['overview']=overview
        if timed and valid:
            from lens_drift import velocity, drift_position, short_motion, setup_delay, drift_components
            timing2={}
            again,scale,_=acquire(m,len(before),series=sequence,timing=timing2)
            interval=time.monotonic()-timing2['ceta_s']-acquired
            if not np.isclose(scale,px) or np.linalg.norm(read_stage()-end)>1.e-6:
                raise ValueError('Drift measurement changed scale or stage')
            np.save(out/'drift.npy',again)
            observed=short_motion(after,again)
            recent=None
            if observed is not None:
                projected=matrix(angle)@(observed[0]*px*[1,-1])
                a,b=end
                recent=np.linalg.solve([[np.cos(b),np.sin(a)*np.sin(b)],
                                        [0.,np.cos(a)]],projected)
            drift=new-expected if tips is None else np.array(tips['drift_nm'])
            if outline is not None:
                drift+=offset-np.asarray(outline['reference_nm'])
            if arrival is not None and 'held' in arrival:
                drift=np.asarray(arrival['held']['drift_nm'])
            speed,weight=velocity(drift,elapsed,score,recent,interval)
            components=drift_components(drift,elapsed,recent,interval,result.get('last_xy'))
            age=time.monotonic()-acquired
            # Predict the position at the start of the high-resolution
            # exposure. Keep all settings constant during its preflight.
            delay=setup_delay(timing.get('preflight_s'),interval)
            lead=drift_position(speed,age+delay,limit=14.)
            result['relock'].update(lead_nm=lead.tolist(),
                motion=dict(interval_s=interval, baseline_nm=drift.tolist(),
                            recent_nm=recent.tolist() if recent is not None else None,
                            velocity_nm_s=speed.tolist(),age_s=age,setup_estimate_s=delay,
                            components=components,
                            exposure_lead_nm=lead.tolist(),
                            weight=weight,coherence=observed[1] if observed is not None else None,
                            checks=sequence.checks,frames=sequence.frames))
        observe("registered", image=after, outcome=result['relock'])
        print('relock',result['relock'],flush=True)
        if hold_tilt and not valid:
            return expected
        return new+lead if valid else None
    finally:
        if not shared_optics:
            m.optics.deflectors.beam_tilt=point([0,0])
        # Approach the measured setpoint from survey underfocus, exactly
        # like the zero setting used for the Flucam pair. Avoid a reversal.
        if result.get('screen_focus',{}).get('accepted'):
            target=result['focus_setpoint_nm']
            if df>=target:
                m.optics.focusing.tem.defocus=(target-200.)*1e-9
            m.optics.focusing.tem.defocus=target*1e-9
        else:
            m.optics.focusing.tem.defocus=0.
        if not hold_tilt:
            travel(np.zeros(2),goal)


def survey_texture(s):
    """Mask a stationary illumination rim before matching moving particles."""
    s=np.asarray(s,dtype='float32')
    field=cv2.GaussianBlur(s,(0,0),8.)
    illuminated=cv2.erode(np.uint8(field>.89),np.ones((15,15),'uint8'))
    high=s-cv2.GaussianBlur(s,(0,0),3.)
    return high*illuminated

