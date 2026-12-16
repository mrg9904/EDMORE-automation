"""Detect both tips of sub-resolution, elongated crystallites in bright field."""
import cv2
import numpy as np

from particle_search import Particle


def _seeds(s):
    # Form a sparse set of dark pixels with nearby bright Fresnel fringes.
    # The stronger, asymmetric carbon edges do not make reliable seeds.
    k = np.ones((9, 9), 'uint8')
    valid = (cv2.erode(s,k)>.58) & (cv2.dilate(s,k)<1.32)
    mask = (s<.927) & valid & (cv2.dilate(s,np.ones((5,5),'uint8'))>1.055)
    mask &= cv2.blur(s,(7,7))>.954
    lines = cv2.HoughLinesP(mask.astype('uint8'), 1, np.pi/720, 17, minLineLength=32, maxLineGap=13)
    return mask, [] if lines is None else lines.reshape(-1,2,2)


def _fit_line(points, line):
    centre = line.mean(0)
    axis = np.diff(line, axis=0).ravel()
    axis = axis/np.linalg.norm(axis)
    # Reach beyond a crossing even if the seed was only a short segment.
    for width in (3., 1.8, 1.2, 1.):
        rel = points-centre
        t = rel@axis
        d = rel@np.array([-axis[1],axis[0]])
        sel = points[(abs(d)<width) & (abs(t)<420)]
        if len(sel)<26:
            return None
        centre = sel.mean(0)
        vec = np.linalg.eigh((sel-centre).T@(sel-centre))[1][:,-1]
        if abs(vec@axis)<.995:
            return None
        axis = vec
    return centre, axis


def _profile(a, centre, axis):
    t = np.arange(-430,431)
    perp = np.array([-axis[1],axis[0]])
    off = np.array([-5,-4,-3,-2.5,-2,-1.5,-1,-.5,0,.5,1,1.5,2,2.5,3,4,5])
    xy = centre+np.outer(t,axis)[:,None,:]+np.outer(off,perp)[None,:,:]
    v = cv2.remap(a,xy[:,:,0].astype('float32'),xy[:,:,1].astype('float32'),
                  cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=1.)
    left = np.mean(v[:,3:6],1)
    right = np.mean(v[:,11:14],1)
    response = np.minimum(left,right)-v[:,8]
    valid = (np.max(v,axis=1)<1.3) & (np.min(v,axis=1)>.6)
    return t,v,response,valid


def _tip(i, step, peak, good, valid, strip):
    # Fit the break in longitudinal contrast, then require visible background
    # beyond the break. A masked crossing is not evidence of a real endpoint.
    candidates = np.arange(i-11,i+12)
    offsets = step*np.arange(1,13)
    signal = peak*valid
    inner = signal[candidates[:,None]-offsets]
    outer = signal[candidates[:,None]+offsets]
    score = inner.mean(1)-outer.mean(1)
    j = candidates[np.argmax(score)]
    outside = j+step*np.arange(1,14)
    if (valid[outside].sum()<10 or np.mean(good[outside])>.22
            or score.max()<.045 or np.std(strip[outside[2:]])>.052):
        return None
    return j


def filaments(s, px):
    """Isolated thin lines with two visible ends, on the 17.5 kx survey."""
    mask, lines = _seeds(s)
    points = np.column_stack(np.where(mask))[:,::-1].astype(float)
    found = []
    for line in lines:
        fit = _fit_line(points,line)
        if fit is None:
            continue
        xy,axis = fit
        t,v,y,valid = _profile(s,xy,axis)
        strong = (y>.055) & valid
        count = np.convolve(strong,np.ones(17),'same')
        hit = np.where(count>=7)[0]
        if len(hit)<2:
            continue
        lo,hi = hit[0],hit[-1]
        if hi-lo<65 or hi-lo>660 or np.diff(hit).max()>105 or min(lo,len(t)-1-hi)<25:
            continue
        ends = xy+np.outer(t[[lo,hi]],axis)
        if ends.min()<18 or ends.max()>len(s)-19:
            continue
        mid = (t>=t[lo]) & (t<=t[hi])
        core = mid & valid
        if core.sum()<.52*mid.sum() or strong[core].mean()<.59 or np.median(y[core])<.075:
            continue
        avg = v[core].mean(0)
        left,right = avg[3:6].mean(),avg[11:14].mean()
        if min(left,right)<1.002 or abs(left-right)>.06:
            continue
        peak = np.clip(y,0,.24)
        strength = np.median(peak[core])
        good = valid & (peak>max(.035,.42*strength))
        tips = [_tip(i,step,peak,good,valid,v) for i,step in [(lo,-1),(hi,1)]]
        if None in tips:
            continue
        centre = xy+t[tips].mean()*axis
        if any(np.linalg.norm(centre-q.xy)<6 for q in found):
            continue
        middle = abs(t-t[tips].mean())<10
        quality = 100*strength+12*valid[mid].mean()+16*strong[core].mean()+14*valid[middle].mean()
        particle = Particle(*centre,px,quality)
        particle.ends = xy+np.outer(t[tips],axis)
        found.append(particle)
        yield particle

