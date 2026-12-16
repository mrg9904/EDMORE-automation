"""Measure diffraction peaks over a spatially varying radial background."""
from functools import lru_cache
import cv2
import numpy as np


@lru_cache(maxsize=8)
def polar_maps(n, cx, cy, scale):
    # Interpolate the radial profile with a quarter-pixel spacing. Use
    # constant angular sampling so one intense spot cannot set a ring's level.
    r = np.arange(0, min(n/2,26/scale)+1,.25,dtype=np.float32)[None,:]
    a = np.arange(384,dtype=np.float32)[:,None]*(2*np.pi/384)
    x = (cx+r*np.cos(a)).astype('float32')
    y = (cy+r*np.sin(a)).astype('float32')
    v,u = np.indices((n,n), dtype='float32')
    inv = (4*np.hypot(u-cx,v-cy)).astype('float32')
    return x,y,inv


def radial_subtract(a, origin, scale):
    x,y,inv=polar_maps(len(a),float(origin[0]),float(origin[1]),float(scale))
    values=cv2.remap(a,x,y,cv2.INTER_LINEAR)
    profile=np.median(values,axis=0,overwrite_input=True)
    background=cv2.remap(profile[None,:],inv,np.zeros_like(inv),cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    return a-background


def measure_spots(a,cl,proj,tau):
    a=np.asarray(a,np.float32)
    n=len(a)
    px=20/cl/n
    origin=np.asarray(proj/cl+tau)*[1,-1]/px+(n-1)/2
    # The diffuse scattering and the direct beam share the optical centre.
    b=radial_subtract(a, origin, px)
    sigma=.49/px
    smooth=cv2.GaussianBlur(b,(0,0),sigma)
    extent=int(np.ceil(.82/px))
    maximum=cv2.dilate(smooth,np.ones((2*extent+1,)*2,np.uint8))
    y,x=np.nonzero((smooth==maximum)&(smooth>4.))
    out=[]
    for u,v in zip(x,y):
        if (np.hypot(u-origin[0],v-origin[1])*px<3.75 or
                np.hypot(u-n/2,v-n/2)+1.6/px>n/2):
            continue
        tile=smooth[v-1:v+2,u-1:u+2].astype(float)
        peak=tile[1,1]
        gx,gy=(tile[1,2]-tile[1,0])/2,(tile[2,1]-tile[0,1])/2
        cross=(tile[0,2]+tile[2,0]-tile[0,0]-tile[2,2])/4
        h=np.array([[2*peak-tile[1,2]-tile[1,0],cross],
                    [cross,2*peak-tile[2,1]-tile[0,1]]])
        if np.linalg.det(h)<=0: continue
        d=np.linalg.solve(h,[gx,gy])
        if np.max(abs(d))>.85: continue
        q=(np.array([u,v])+d-origin+.5)*[1,-1]*px-tau
        if 4<np.linalg.norm(q)<24:
            flux=(peak+.5*(gx*d[0]+gy*d[1]))*4*np.pi*sigma**2
            out.append([*q,flux])
    return np.array(out).reshape(-1,3)

