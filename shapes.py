"""Survey long or faceted particles at a field large enough to see both ends."""
from functools import lru_cache
import numpy as np
import cv2
from particle_search import Particle
from filaments import filaments as tubes


def short_rod(image, px, target):
    """Replace a compact detection on a rod cap with its verified midpoint."""
    med=float(np.median(image))
    if not np.isfinite(med) or med<=0. or not 0.<px<=1.:
        return None
    s=cv2.GaussianBlur(image.astype('float32')/med,(0,0),1.1)
    kernel=np.ones((3,3),'uint8')
    # A cap can look like a sphere to the band-pass detector. Require a
    # closed elongated contour containing that cap at multiple thresholds.
    observations=[]
    for level in (.70,.80,.86,.91,.94):
        mask=cv2.morphologyEx(np.uint8(s<level),cv2.MORPH_CLOSE,kernel)
        for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            if c.min()<7 or c.max()>=len(s)-7:
                continue
            centre,dims,theta=cv2.minAreaRect(c)
            w,h=sorted(dims)
            if not (4.<w*px<32. and 25.<h*px<150. and 3.*w<h<8.*w
                    and cv2.contourArea(c)>.7*w*h
                    and .35*w*px<target.diameter_nm<2.5*w*px
                    and cv2.pointPolygonTest(c,tuple(target.xy),True)>=-1.):
                continue
            phi=np.deg2rad(theta+(90 if dims[1]>dims[0] else 0))
            axis=np.array([np.cos(phi),np.sin(phi)])
            tips=np.array(centre)+np.outer([-.5,.5],axis)*h
            observations.append((level,tips,w))
    if len(observations)<3 or len({v[0] for v in observations})!=len(observations):
        return None
    ends=np.array([v[1] for v in observations])
    vec=ends[:,1]-ends[:,0]
    reverse=vec@vec[0]<0
    ends[reverse]=ends[reverse,::-1]
    tips=np.median(ends,axis=0)
    width=float(np.median([v[2] for v in observations]))
    stable=np.linalg.norm(ends-tips,axis=2).max(axis=1)<=max(2.,.18*width)
    if stable.sum()<max(3,len(ends)-1) or not clear_ends(s,tips,width):
        return None
    length=np.linalg.norm(tips[1]-tips[0])
    return Particle(*tips.mean(axis=0),float(np.sqrt(width*length)*px),target.strength)


def needles(s,px):
    mask=cv2.morphologyEx(np.uint8(s<.91),cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        (x,y),dims,_=cv2.minAreaRect(c)
        w,h=sorted(dims)
        if not (10<w*px<50 and 300<h*px<1800 and h>12*w and cv2.contourArea(c)>.54*w*h):
            continue
        if np.min(c)<10 or np.max(c)>len(s)-10:continue
        yield Particle(x,y,(w+1)*px,30.)


def needle_segments(image, px, *, refine=False):
    """Full needle endpoints in detector pixels at several contrast levels."""
    median = np.median(image)
    if not np.isfinite(median) or median <= 0:
        return
    s = cv2.GaussianBlur(image.astype(np.float32)/float(median), (0, 0), .85)
    kernel = np.ones((3, 3), np.uint8)
    # The low-magnification contrast of ZnO changes on reaching a zone.
    levels = (.90, .92, .94, .95, .96, .97, .98)
    if refine:
        midpoints = [(a+b)/2 for a, b in zip(levels, levels[1:])]
        levels = sorted([*levels, *midpoints])
    for level in levels:
        mask = cv2.morphologyEx(np.uint8(s < level), cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if c.min() < 8 or c.max() >= len(s)-8:
                continue
            centre, dims, theta = cv2.minAreaRect(c)
            width, length = sorted(dims)
            if not (8 < (width+1)*px < 65 and 270 < length*px < 1900
                    and length > 9*width and cv2.contourArea(c) > .45*width*length):
                continue
            phi = np.deg2rad(theta + (90 if dims[1] > dims[0] else 0))
            along = np.array([np.cos(phi), np.sin(phi)])
            tips = np.array(centre) + np.array([[-.5], [.5]]) * length * along
            yield level, tips, (width+1)*px


def clear_ends(s, tips, width_px):
    """Look beyond both apparent ends for a weaker continuation."""
    axis=tips[1]-tips[0]
    axis=axis/np.linalg.norm(axis)
    across=np.array([-axis[1],axis[0]])
    # A bright intersection can split a single shaft into two contours
    # at every threshold. Follow the centre strip past that intersection.
    distance=np.arange(4,max(15,int(4*width_px)+1))
    offsets=np.linspace(-.2,.2,5)*width_px
    window=max(6,int(round(width_px)))
    for tip,sign in zip(tips,(-1,1)):
        ray=tip+np.outer(sign*distance,axis)
        coords=ray[:,None,:]+np.outer(offsets,across)[None,:,:]
        strip=cv2.remap(s,coords[:,:,0].astype('float32'),coords[:,:,1].astype('float32'),
                        cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=1.)
        dark=strip.mean(axis=1)<.965
        if np.convolve(dark,np.ones(window),'valid').max()>=.8*window:
            return False
    return True


def survey_needles(s, px):
    """Reject apparent centres on a cropped or partially visible needle."""
    candidates = list(needles(s, px))
    if not candidates:
        return
    segments = list(needle_segments(s, px))
    for particle in candidates:
        # A dark piece may end well inside the frame even though the
        # fainter continuation reaches the edge. Confirm both tips before
        # moving the stage and losing the original field of view.
        matches = [(level, tips) for level, tips, width in segments
                   if np.linalg.norm(tips.mean(axis=0)-particle.xy)*px < 20
                   and .55 < width/particle.diameter_nm < 1.85]
        if len(matches) < 3 or len({level for level, _ in matches}) != len(matches):
            continue
        ends = np.array([tips for _, tips in matches])
        directions = ends[:, 1] - ends[:, 0]
        flip = directions @ directions[0] < 0
        ends[flip] = ends[flip, ::-1]
        residual = np.linalg.norm(ends - np.median(ends, axis=0), axis=2)
        if (residual.max(axis=1) <= 3).sum() > max(2, len(ends)//2):
            particle.ends = np.median(ends,axis=0)
            if not clear_ends(s,particle.ends,particle.diameter_nm/px):
                continue
            particle.x,particle.y = particle.ends.mean(axis=0)
            yield particle


def follow_ends(s, px, target, estimate, *, thin):
    """Recover the same full-length object even if a short patch slid along it."""
    ref = np.asarray(target.ends)
    axis = ref[1]-ref[0]
    length = np.linalg.norm(axis)
    # Require similar length AND orientation. Do not alter the target
    # identity just because another object is nearer the frame centre.
    radius = max(48., .40*length*px)
    tolerance = max(6*px,.05*length*px)
    def locate(segments):
        matches=[]
        for level,ends in segments:
            vec=ends[1]-ends[0]
            if vec@axis<0:
                vec=-vec
                ends=ends[::-1]
            if (np.linalg.norm(vec-axis)*px<tolerance and
                    np.linalg.norm(ends.mean(0)-estimate)*px<radius):
                matches.append((level,ends))
        if not matches or len({v[0] for v in matches})!=len(matches):
            return None
        if thin:
            return matches[0][1].mean(0)
        pts=np.array([v[1] for v in matches])
        keep=np.linalg.norm(pts-np.median(pts,axis=0),axis=2).max(1)<3.
        if keep.sum()>=3 and keep.sum()*2>len(pts):
            return np.median(pts[keep],axis=0).mean(0)
        return None
    if thin:
        from filaments import filaments
        return locate((0,q.ends) for q in filaments(s,px))
    for refine in (False, True):
        hit=locate((level,ends) for level,ends,_ in needle_segments(s,px,refine=refine))
        if hit is not None:
            return hit
    return None


def shaft_location(image, ends, width, limit):
    """Find a long straight object by its transverse profile and both ends.

    Coordinates and lengths are in pixels in the (untilted) survey plane.
    Bright Fresnel fringes can persist when the dark interior disappears.
    Learn a new cross section from the shaft in this frame, then ask where
    that profile disappears along each ray. Reject cropped or ambiguous fits.
    """
    if image.ndim!=2 or image.shape[0]!=image.shape[1] or width<=0 or limit<=0:
        return None
    axis=ends[1]-ends[0]
    length=np.linalg.norm(axis)
    if not np.isfinite(length) or length<max(6*width,5*limit,30.):
        return None
    axis=axis/length
    normal=axis[::-1]*[1,-1]
    pad=int(np.ceil(limit+max(8,width)))
    across=np.arange(-pad,pad+1)
    # Include background past both ends. Interpolate the last sample at
    # exactly the same distance from the second end as from the first.
    steps=int(round(length))
    along=np.arange(-pad,steps+pad+1)*(length/steps)
    grid=ends[0]+np.outer(along,axis)[:,None,:]+np.outer(across,normal)[None,:,:]
    if grid.min()<1 or grid.max()>=len(image)-2:
        return None
    z=cv2.remap(image.astype('float32'),grid.astype('float32'),None,cv2.INTER_LINEAR)
    med=float(np.median(z))
    if med<=0 or not np.isfinite(z).all():
        return None
    z=z/med-1.
    z-=np.median(z,axis=1,keepdims=True)
    # Use disjoint pieces of the shaft to verify its transverse position.
    half1=z[(along>length*.2)&(along<length*.48)]
    half2=z[(along>length*.52)&(along<length*.8)]
    left,right=(np.median(section,axis=0) for section in (half1,half2))
    denom=np.linalg.norm(left)*np.linalg.norm(right)
    if denom<1.e-6 or left@right<.85*denom:
        return None
    mean=(left+right)*.5
    snr=np.linalg.norm(mean)/max(np.median(abs(z))*1.48,1.e-5)
    if snr<5.:
        return None
    def centre(p):
        weights=np.maximum(np.abs(p)-.08*np.max(abs(p)),0.)
        return (weights@across)/weights.sum()
    dx=centre(mean)
    if abs(dx)>limit or abs(centre(left)-centre(right))>1.25:
        return None
    active=abs(across-dx)<width*.8+2
    if np.linalg.norm(mean[~active])>.22*np.linalg.norm(mean):
        return None
    p=mean*active
    response=np.clip(z@p/(p@p),-.25,1.25)
    # Fit the boundary between the outside (zero) and inside (one)
    # independently at each end. Require both halves to support it.
    changes=[]
    for half in (response,response[::-1]):
        a=half[:2*pad+1]
        edge=int(np.argmax(np.cumsum(.5-a)))
        if not 5<=edge<len(a)-6:
            return None
        if np.mean(abs(a[:edge-1]))>.24 or np.mean(abs(a[edge+2:]-1.))>.4:
            return None
        changes.append(float((edge+.5-pad)*length/steps))
    if abs(sum(changes))>3.:
        return None
    dy=(changes[0]-changes[1])*.5
    if np.hypot(dy,dx)>limit:
        return None
    return dict(xy=ends.mean(0)+dx*normal+dy*axis, snr=float(snr),
                tip_shift_px=changes, transverse_px=float(dx))


def square_outline(s, px, xy, radius_nm=17., *, contains=True, large=False):
    """Recover a square cut by a support from two pairs of opposing edges."""
    x,y=np.rint(xy).astype(int)
    radius=int((radius_nm+40.)/px)
    x0,y0=max(0,x-radius),max(0,y-radius)
    roi=s[y0:y+radius,x0:x+radius]
    if min(roi.shape)<20:
        return None
    a=np.clip((roi-.55)*310,0,255).astype('uint8')
    lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(a)[0]
    if lines is None:
        return None
    lines=lines.reshape(-1,2,2)+np.array([x0,y0])
    delta=lines[:,1]-lines[:,0]
    length=np.linalg.norm(delta,axis=1)
    short,long=(11.,86.) if large else (6.,60.)
    lower,upper=(41.,81.) if large else (10.,50.)
    keep=(length*px>short)&(length*px<long)
    if not 4<=keep.sum()<=80:
        return None
    directions=delta[keep]/length[keep,None]
    mid=lines[keep].mean(axis=1)
    length=length[keep]
    pairs=[]
    # Each opposing pair estimates one component of the centre. The
    # individual lines can be shorter than an edge when they cross carbon.
    for i,j in zip(*np.where(np.triu(abs(directions@directions.T)>.995,k=1))):
        a,b=directions[[i,j]]
        v=a+np.sign(a@b)*b
        v/=np.linalg.norm(v)
        u=v[::-1]*[1,-1]
        span=abs((mid[i]-mid[j])@u)
        if not lower<span*px<upper or abs((mid[i]-mid[j])@v)>span*.65:
            continue
        if min(length[i],length[j])<.27*span or max(length[i],length[j])>span*1.22:
            continue
        pairs.append((u,(mid[i]+mid[j])@u/2,span,[i,j]))
    results=[]
    for i,(u,cu,w,ix) in enumerate(pairs):
        for v,cv,h,iy in pairs[:i]:
            if abs(u@v)>.085 or abs(np.log(w/h))>.16:
                continue
            centre=np.linalg.solve([u,v],[cu,cv])
            if large and contains:
                # A small detection at a support crossing can fall almost
                # at a corner. Test containment along both measured normals.
                if abs((centre-xy)@u)>.53*w or abs((centre-xy)@v)>.53*h:
                    continue
            reach=min(radius_nm,(.74 if large else .53)*min(w,h)*px) if contains else radius_nm
            if np.linalg.norm(centre-xy)*px>reach:
                continue
            def margin(q,ii,r):
                return (abs((mid[ii]-centre)@q)+length[ii]/2).max()/r
            if margin(v,ix,h)>.66 or margin(u,iy,w)>.66:
                continue
            support=length[ix+iy].sum()/(2*(w+h))
            if support>=.56:
                results.append((centre,(w+h)*px/2,support,float(np.arctan2(u[1],u[0]))))
    if not results:
        return None
    ref,size,best,angle=max(results,key=lambda r:r[2])
    plausible=[r for r in results if r[2]>.9*best]
    if large and len(plausible)<2:
        return None
    if any(np.linalg.norm(p-ref)*px>(10. if large else 4.) for p,_,_,_ in plausible):
        return None
    centre=np.median([p for p,_,_,_ in plausible],axis=0)
    particle=Particle(*centre,float(size),float(best*30))
    particle.edge_angle=angle
    return particle


def expanded_square(before,old_px,old,after,px,point):
    """Confirm an enclosing square in two images at different scales."""
    if (min(px,old_px)<=0. or old_px<1.5*px or
            max(old.diameter_nm,point.diameter_nm)>=20.):
        return None
    positions=[]
    for image,scale,p in ((after,px,point),(before,old_px,old)):
        median=float(np.median(image))
        if not np.isfinite(median) or median<=0.:
            return None
        full=square_outline(image.astype('float32')/median,scale,p.xy,55.,large=True)
        if full is None:
            return None
        positions.append((full,(full.xy-p.xy)*scale))
    (new,delta),(prior,shift)=positions
    # The same image rotation is used at both search magnifications.
    # The two centre displacements are measured relative to the matched
    # feature, cancelling lens walk and translation between exposures.
    size=min(new.diameter_nm,prior.diameter_nm)
    if (abs(new.diameter_nm-prior.diameter_nm)>.15*size
            or abs(np.sin(2*(new.edge_angle-prior.edge_angle)))>.16
            or np.linalg.norm(delta-shift)>.12*size):
        return None
    return new


@lru_cache(maxsize=1)
def templates():
    # Contrasting inner and outer fringes of an equilateral prism.
    y,x=np.mgrid[-19:20,-19:20]
    bank=[]
    for deg in range(0,120,5):
        t=np.radians(deg+np.arange(3)*120)
        coord=np.max(x[...,None]*np.cos(t)+y[...,None]*np.sin(t),axis=2)
        for radius in range(6,18):
            d=coord-radius/2
            template=np.exp(-((d-1.8)/1.1)**2)-np.exp(-(d/.92)**2)
            bank.append((template.astype('float32'),radius,deg))
    return bank

def edge_support(s, centre, radius, degrees):
    """Require a consistent dark-to-bright transition on all three sides."""
    phi=np.radians(degrees+np.arange(3)*120)
    normals=np.stack([np.cos(phi),np.sin(phi)],axis=1)
    along=np.column_stack([-normals[:,1],normals[:,0]])
    pts=centre+(.5*radius)*normals[:,None,:]+radius*np.linspace(-.68,.68,25)[None,:,None]*along[:,None,:]
    def sample(step):
        q=pts+step*normals[:,None,:]
        return cv2.remap(s,q[:,:,0].astype('float32'),q[:,:,1].astype('float32'),cv2.INTER_LINEAR)
    return float(np.min(np.percentile(sample(1.65)-sample(0),25,axis=1)))


def vertex_continuation(s, centre, radius, degrees):
    """Measure edges continuing past each vertex of a putative triangle.

    Three intersecting carbon strands mimic three bright prism sides but
    also have sharp, uninterrupted edges outside the three tips.
    """
    phi=np.radians(degrees+np.arange(3)*120)
    distance=radius+np.arange(4.,15.)
    rays=phi[:,None]+np.radians(np.linspace(-27.,27.,31))
    x=centre[0]-np.cos(rays)[:,:,None]*distance
    y=centre[1]-np.sin(rays)[:,:,None]*distance
    roi=cv2.remap(s,x.reshape(-1,len(distance)).astype('float32'),
                  y.reshape(-1,len(distance)).astype('float32'),cv2.INTER_LINEAR)
    spans=np.ptp(roi.reshape(3,-1,len(distance)),axis=1)
    return np.percentile(spans,35,axis=1)


def prism_centre(s,px,xy,width_nm):
    """Confirm a final survey centre from a closed, nearly equilateral outline."""
    # An edge of the support can win the correlation with one prism side.
    # Fit the whole contour to the same candidate at several thresholds.
    x,y=np.rint(xy).astype(int)
    r=35
    patch=s[y-r:y+r+1,x-r:x+r+1]
    if patch.shape!=(2*r+1,)*2 or not np.isfinite(patch).all():
        return None
    side=width_nm/px
    markers=[]
    for level in (.82,.85,.88,.91,.94):
        mask=cv2.morphologyEx(np.uint8(patch<level),cv2.MORPH_CLOSE,np.ones((2,2),np.uint8))
        choices=[]
        for c in cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            area=cv2.contourArea(c)
            if c.min()<=0 or c.max()>=2*r or area<.12*side*side:
                continue
            enclosed,t=cv2.minEnclosingTriangle(c)
            if t is None or area<.69*enclosed:
                continue
            ends=t.reshape(3,2)
            lengths=np.linalg.norm(ends-np.roll(ends,1,axis=0),axis=1)
            # The even-sized closing kernel shifts both pixel axes by one.
            estimate=ends.mean(0)-r-1+[x,y]
            if (not .70*side<lengths.mean()<1.30*side or np.ptp(lengths)>.25*lengths.mean()
                    or np.linalg.norm(estimate-xy)>.28*side):
                continue
            choices.append(estimate)
        if choices:
            if np.linalg.norm(np.ptp(choices,axis=0))>2.:
                return None
            markers.append(np.mean(choices,axis=0))
    if len(markers)<2:
        return None
    centre=np.median(markers,axis=0)
    if np.max(np.linalg.norm(markers-centre,axis=1))>1.5:
        return None
    return centre


def prisms(s,px):
    # Clip only for matching. The unmodified image tests each individual edge.
    im=np.clip(s,.4,1.6)
    m=cv2.cornerMinEigenVal(im,15,ksize=3)
    y,x=np.where((m==cv2.dilate(m,np.ones((13,13),'uint8')))&(m>.006))
    candidates=[]
    for k in np.argsort(-m[y,x])[:40]:
        a,b=x[k],y[k]
        if min(a,b,len(s)-a,len(s)-b)<32:continue
        roi=im[b-31:b+32,a-31:a+32]
        best=.32
        match=None
        for tpl,r,deg in templates():
            _,val,_,(u,v)=cv2.minMaxLoc(cv2.matchTemplate(roi,tpl,cv2.TM_CCOEFF_NORMED))
            if val>best:
                best=val
                match=(np.array([a+u-12,b+v-12]),r,deg)
        if match is None:continue
        xy,r,deg=match
        support=edge_support(s,xy,r,deg)
        if support<.065:continue
        outside=vertex_continuation(s,xy,r,deg)
        if outside.min()>.24:
            continue
        side=np.sqrt(3)*r*px
        confidence=100*best+40*min(support,.25)-3*float(np.median(outside))
        candidates.append(Particle(*xy,side,confidence))
    kept=[]
    for q in sorted(candidates,key=lambda p:-p.strength):
        if all(np.linalg.norm(q.xy-p.xy)>4 for p in kept):
            kept.append(q)
            yield q
