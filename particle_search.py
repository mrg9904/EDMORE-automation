"""Detect small MgO cubes in bright-field TEM, working in image (x, y) coordinates."""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw


@dataclass
class Particle:
    x: float
    y: float
    diameter_nm: float
    strength: float
    isolation_nm: float = 0.0

    @property
    def xy(self):
        return np.array([self.x, self.y])


def detect(image, px, *, edge_nm=1.5):
    """Bandpass in physical units, then reject elongated carbon edges."""
    a = image.astype(np.float32)
    blur = lambda sigma: cv2.GaussianBlur(a, (0, 0), sigma)
    dog = blur(10/px) - blur(max(0.75, edge_nm/px))
    med = np.median(dog)
    noise = max(float(1.4826 * np.median(np.abs(dog-med))), 1e-5)
    dog = (dog - med) / noise
    # Carbon fringes can also clear the noise floor. Try a stronger threshold
    # before falling back to the noise floor for weak or fragmented particles.
    particles = []
    for threshold in (max(4., float(dog.max())*0.30), 4.):
        for p in _regions(dog, px, threshold):
            if not any(np.linalg.norm(p.xy-q.xy)*px < 0.55*(p.diameter_nm+q.diameter_nm)
                       for q in particles):
                particles.append(p)
    for p in particles:
        p.isolation_nm = min((float(np.linalg.norm(p.xy-q.xy)*px)
                              for q in particles if p is not q), default=px*len(image))
    return particles


def _regions(dog, px, threshold):
    mask = (dog > threshold).astype(np.uint8)
    radius = int(1.8/px)
    if radius:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    particles = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(x,y) < 2 or x+w >= dog.shape[1]-1 or y+h >= dog.shape[0]-1:
            continue
        (cx,cy),(u,v),_ = cv2.minAreaRect(contour)
        if min(u,v) < 1 or max(u,v) > min(u,v)*2.3:
            continue
        fill = cv2.contourArea(contour) / (u*v)
        d = (math.sqrt(u*v)+1)*px
        strength = float(dog[y:y+h,x:x+w].max())
        if fill >= 0.45 and 5 <= d <= 32 and strength >= 7:
            particles.append(Particle(float(cx),float(cy),d,strength))
    return particles


def choose(particles, n, px, tracking=False):
    centre = (n-1)/2
    def rank(p):
        distance = np.linalg.norm(p.xy-centre)
        if tracking:
            return -distance
        return (min(p.strength,30)/30 + min(p.isolation_nm/70,1)
                - abs(p.diameter_nm-16)/20 - 2*distance/n)
    return max(particles, key=rank, default=None)


def radial_support(image, px, particles):
    """Fraction of rays with a local edge near the proposed compact object.

    A high template correlation can track carbon strands or a bright
    void between them. A compact object, dark or bright, should show
    some local change on most paths from its interior to the exterior.
    This test is never used on intentionally elongated targets.
    """
    if not particles:
        return []
    smooth=cv2.GaussianBlur(image.astype('float32'),(0,0),.8)
    med=float(np.median(smooth))
    if med<=0. or not np.isfinite(med):
        return [0.]*len(particles)
    noise=float(np.median(abs(smooth-med)))*1.4826
    threshold=max(.12*med,min(.25*med,5.*noise))
    phi=np.linspace(0.,2*np.pi,72,endpoint=False)
    directions=np.column_stack([np.cos(phi),np.sin(phi)])
    result=[]
    for p in particles:
        size=p.diameter_nm
        radii=np.arange(max(.15*size,1.),.82*size+2.5,.55*px)
        q=(p.xy+radii[:,None,None]/px*directions[None,:,:]).astype('float32')
        lines=cv2.remap(smooth,q[:,:,0],q[:,:,1],cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        result.append(float(np.mean(np.ptp(lines,axis=0)>threshold)))
    return result


def single_targets(image,px,central,particles):
    """Avoid a probe footprint that contains two independently resolved objects."""
    if not central:
        return central
    c=(len(image)-1)/2
    pool=[p for p in particles if p.strength>=11 and
          (c-np.max(abs(p.xy-c)))*px>max(14.,.7*p.diameter_nm+4.)]
    if len(pool)<2:
        return central
    points=np.array([p.xy for p in pool])
    sizes=np.array([p.diameter_nm for p in pool])
    distance=np.linalg.norm(points[:,None]-points[None,:],axis=2)*px
    # Two contours on one concentric core or one rim do not count twice.
    separate=distance>.45*(sizes[:,None]+sizes[None,:])
    def isolated(candidate):
        radius=17. if candidate.diameter_nm<20. else 23.
        inside=np.linalg.norm(points-candidate.xy,axis=1)*px<radius+.3*sizes
        return not separate[np.ix_(inside,inside)].any()
    primary=[p for p in central if isolated(p)]
    if primary:
        return primary
    # In a crowded central circle an isolated object near a corner can
    # still have enough surrounding pixels for the subsequent XY match.
    outer=[p for p in pool if np.linalg.norm(p.xy-c)>=.44*len(image) and isolated(p)]
    outside=[p for p,s in zip(outer,radial_support(image,px,outer)) if s>=.75]
    return outside or central


def surrounding_contrast(image, px, particles):
    """Penalty for other objects that can contribute to a local diffraction pattern.

    Sample the annulus outside each proposed compact object. Nearby support
    edges and unsegmented particles also count. An isolated object needs
    no correction, and a crowded field retains its available candidates.
    """
    smooth=cv2.GaussianBlur(image.astype('float32'),(0,0),.72)
    background=float(np.median(smooth))
    noise=float(np.median(abs(smooth-background)))*1.4826
    high=np.uint8(abs(smooth-background)>max(background*.12,5.*noise))
    kernel=np.ones((3,3),'uint8')
    high=cv2.dilate(cv2.morphologyEx(high,cv2.MORPH_CLOSE,kernel),kernel)
    phi=np.linspace(0,2*np.pi,90,endpoint=False)
    rays=np.column_stack([np.cos(phi),np.sin(phi)])
    penalties=[]
    for p in particles:
        start=max(.76*p.diameter_nm+4.,10.)
        radii=np.arange(start,start+25.,px)
        q=(p.xy+radii[:,None,None]/px*rays[None,:,:]).astype('float32')
        a=cv2.remap(high,q[:,:,0],q[:,:,1],cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,borderValue=1)
        near=a[:max(1,int(10/px))]
        angles=np.mean(a.max(axis=0))
        proximal=np.mean(near.max(axis=0))
        continuous=np.mean(a.mean(axis=0)>.5)
        penalties.append(min(2.8,float(4*angles+2*proximal+4*continuous)))
    return penalties


def annotate(image, particles, target, px, path):
    lo, hi = np.percentile(image,[0.15,99.85])
    grey = np.clip((image.astype(float)-lo)*255/max(hi-lo,1),0,255).astype(np.uint8)
    im = Image.fromarray(grey).convert("RGB")
    draw = ImageDraw.Draw(im)
    c = (len(image)-1)/2
    draw.line((c-6,c,c+6,c), fill="cyan")
    draw.line((c,c-6,c,c+6), fill="cyan")
    for p in sorted(particles, key=lambda p: p is target):
        r = p.diameter_nm/(2*px)+3
        color = "#ffc247" if p is target else "#54edaf"
        draw.ellipse((p.x-r,p.y-r,p.x+r,p.y+r),outline=color,width=2 if p is target else 1)
        draw.text((p.x+r,p.y-r),f"{p.diameter_nm:.0f}",fill=color,stroke_width=1,stroke_fill="black")
    im.save(path)
