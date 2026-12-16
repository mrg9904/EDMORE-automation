from pathlib import Path
import json,time
from nanobeam import flu, length, StagePosition
from microscope import observe
import numpy as np

class NoDiffraction(ValueError):
    """No measurable off-axis spots across a complete angular survey."""


def tilt(m, ab, exact=False):
    stage = m.specimen.stage
    for i in range(2 if exact else 1):
        stage.absolute_move(StagePosition(a=float(ab[0]), b=float(ab[1])))
        p = stage.position
        actual = np.array([p.a,p.b])
        if np.linalg.norm(actual-ab)<1e-6:
            break
    return actual

def centre(a, cl, *, near_axis=False):
    px=20/cl/len(a)
    v,u=np.indices(a.shape)
    if near_axis:
        # Only for the verification after the projector and beam have
        # already been centred. A diffracted spot can outshine the direct
        # beam. Do not allow that spot to redefine the optical origin.
        c=(len(a)-1)*.5
        radius2=((u-c)**2+(v-c)**2)*px**2
        roi=radius2<=1.4**2
        y,x=np.unravel_index(np.where(roi,a,-1.).argmax(),a.shape)
        local=float(a[y,x])
        background=float(np.median(a[(radius2>1.9**2)&(radius2<2.7**2)]))
        if (local<max(20.,.025*float(a.max())) or
                not np.isfinite(background) or local<4.*background):
            raise ValueError('No distinct transmitted beam near the optical axis')
    else:
        y,x=np.unravel_index(a.argmax(),a.shape)
    w=np.maximum(a.astype(float)-float(a[y,x])*.15,0)
    if near_axis:
        w[radius2>1.7**2]=0.
    else:
        w[(u-x)**2+(v-y)**2 > (1.7/px)**2]=0
    if w.sum()<10: raise ValueError('No direct beam')
    return (np.array([(w*u).sum(),(w*v).sum()])/w.sum()-(len(a)-1)/2)*[1,-1]*px


def beam_candidates(a,cl):
    """Find well-contained, high-contrast candidate discs on the screen."""
    import cv2
    a=np.asarray(a,dtype='float32')
    px=20/cl/len(a)
    mid=(len(a)-1)/2
    smooth=cv2.GaussianBlur(a,(0,0),max(1.,.22/px))
    r=max(2,int(.9/px))
    maxima=cv2.dilate(smooth,np.ones((2*r+1,2*r+1),'uint8'))
    y,x=np.where((smooth==maxima)&(smooth>max(12.,float(smooth.max())*.06)))
    found=[]
    for i in np.argsort(-smooth[y,x])[:14]:
        u,v=x[i],y[i]
        if (np.hypot(u-mid,v-mid)+1.25/px)>mid:
            continue
        side=int(np.ceil(1.7/px))
        x0,y0=max(0,u-side),max(0,v-side)
        box=a[y0:v+side+1,x0:u+side+1]
        yy,xx=np.indices(box.shape)
        yy,xx=yy+y0,xx+x0
        weight=np.maximum(box-.15*box.max(),0.)
        weight[(xx-u)**2+(yy-v)**2>(1.7/px)**2]=0.
        if weight.sum()<10:
            continue
        cx,cy=(weight*xx).sum()/weight.sum(),(weight*yy).sum()/weight.sum()
        q=np.array([cx-mid,mid-cy])*px
        if not any(np.linalg.norm(q-other)<1. for other,level in found):
            found.append((q,float(smooth[v,u]/smooth.max())))
    return found


def beam_consensus(lengths,images):
    """Reject a bright satellite by tracking beam motion over camera lengths.

    A transmitted ray follows q = projector / L + illumination tilt.
    Fit competing tracks to the original frames and require agreement at
    four or more lengths, including a clearly dominant intensity track.
    """
    xs=1./np.asarray(lengths)
    peaks=[beam_candidates(image,cl) for cl,image in zip(lengths,images)]
    tracks={}
    for i,j in zip(*np.triu_indices(len(xs),k=1)):
        if abs(xs[i]-xs[j])<.15:
            continue
        for a,_ in peaks[i]:
            for b,_ in peaks[j]:
                p=(a-b)/(xs[i]-xs[j])
                t=a-p*xs[i]
                if np.linalg.norm(p)>10. or np.linalg.norm(t)>8.:
                    continue
                chosen=[]
                for v,candidates in enumerate(peaks):
                    if not candidates:
                        continue
                    d=[np.linalg.norm(q-p*xs[v]-t) for q,_ in candidates]
                    if min(d)<.11:
                        chosen.append((v,int(np.argmin(d))))
                key=tuple(chosen)
                if len(chosen)<4 or key in tracks:
                    continue
                index=[v for v,k in chosen]
                q=np.array([peaks[v][k][0] for v,k in chosen])
                levels=np.array([peaks[v][k][1] for v,k in chosen])
                slope,intercept=np.polyfit(xs[index],q,1)
                err=np.linalg.norm(q-np.outer(xs[index],slope)-intercept,axis=1)
                if (max(err)>.055 or np.median(levels)<.30 or
                        np.linalg.norm(intercept)>8. or np.linalg.norm(slope)>10.):
                    continue
                tracks[key]=(float(levels.sum()),slope,intercept,
                             dict(views=index,centres_mrad=q.tolist(),relative_intensity=levels.tolist(),
                                  max_residual_mrad=float(max(err))))
    ranked=sorted(tracks.values(),key=lambda v:-v[0])
    if not ranked:
        raise ValueError('No consistent transmitted-beam track')
    power,p,t,record=ranked[0]
    if any(energy>.75*power and np.linalg.norm(alt-t)>.18 for energy,_,alt,_ in ranked[1:]):
        raise ValueError('Competing direct-beam tracks')
    return p,t,record


def calibrate(m, lengths=(.235,.59,.73,.38,.295), *, adaptive_log=None, near_axis=False):
    x,y=[],[]
    images=[]
    adaptive=adaptive_log is not None
    if adaptive:
        lengths=(.235,.59,.295,.73,.38)
    for k,cl in enumerate(lengths):
        v=length(m,cl)
        a,_=flu(m,.025,512)
        x.append(1/v)
        images.append(a)
        y.append(centre(a,v,near_axis=True) if near_axis else centre(a,v))
        observe("length", image=a, cl=v, center=y[-1])
        if adaptive and k==2:
            p,t=np.polyfit(x,y,1)
            err=np.linalg.norm(np.asarray(y)-np.outer(x,p)-t,axis=1)
            # Require a well contained spot and a tighter straight-line fit
            # than the full five-length calibration.
            margin=(10-np.linalg.norm(y,axis=1)/x)-1.7/np.asarray(x)
            adaptive_log.update(first_residual_mrad=float(err.max()),margin_mm=float(margin.min()))
            if (np.all(err<.025) and np.all(margin>.2) and len(set(x))==3 and
                    np.linalg.norm(t)<=8.):
                break
    proj,tau=np.polyfit(x,y,1)
    if adaptive:
        adaptive_log.update(lengths_m=(1/np.array(x)).tolist(),frames=len(x),
                            centres_mrad=np.asarray(y).tolist())
        if len(x)>3:
            length(m,.295)
    inconsistent=np.max(np.linalg.norm(np.asarray(y)-np.outer(x,proj)-tau,axis=1))>.18
    if not np.isfinite([proj,tau]).all() or inconsistent or (adaptive and np.linalg.norm(tau)>8.):
        if not adaptive or len(images)<5:
            raise ValueError('Inconsistent direct-beam calibration')
        proj,tau,adaptive_log['consensus']=beam_consensus(1./np.array(x),images)
    print('projector, tilt',proj,tau)
    return proj,tau

def series(m,out,ab,cl=.295,t=2):
    cl=length(m,cl)
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    data=[]
    for i,angles in enumerate(ab):
        actual=tilt(m,angles)
        a,_=flu(m,t,512)
        np.save(out/f'{i}.npy',a.astype('uint16'))
        data.append(actual.tolist())
        observe("pattern", image=a, step=i+1, total=len(ab), ab=actual)
    (out/'ab.json').write_text(json.dumps(data))
    return np.array(data)

