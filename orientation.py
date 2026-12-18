"""Geometric indexing of rocking diffraction series. Angles in radians, scattering in mrad."""
import math
import cv2
import numpy as np
from scipy.spatial import cKDTree

def rot(a,b):
    ca,sa,cb,sb=math.cos(a),math.sin(a),math.cos(b),math.sin(b)
    return np.array([[cb,sb*sa,sb*ca],[0.,ca,-sa],[-sb,cb*sa,cb*ca]])

def peaks(a,cl,proj,tau):
    a=np.asarray(a,np.float32)
    px=20/cl/len(a)
    direct=proj/cl+tau
    xy0=direct*[1,-1]/px+(len(a)-1)/2
    sigma=.27/px
    p=cv2.GaussianBlur(a,(0,0),sigma)
    bg=cv2.GaussianBlur(a,(0,0),sigma*3)
    h=p-.7*bg
    u=int(.65/px)
    y,x=np.nonzero((h==cv2.dilate(h,np.ones((2*u+1,2*u+1),np.uint8))) & (h>5) & (p>bg*1.2))
    r=int(1.18/px)
    out=[]
    for xx,yy in zip(x,y):
        if np.hypot(xx-xy0[0],yy-xy0[1])*px<3.6 or np.hypot(xx-len(a)/2,yy-len(a)/2)+r>len(a)/2: continue
        patch=a[yy-r:yy+r+1,xx-r:xx+r+1]
        w=np.maximum(patch.astype(float)-np.percentile(patch,20)-1.,0)
        y1,x1=np.indices(w.shape)-r
        w[x1*x1+y1*y1>r*r]=0
        if w.sum()<100: continue
        xy=np.array([xx+(w*x1).sum()/w.sum(),yy+(w*y1).sum()/w.sum()])
        g=(xy-xy0+.5)*[1,-1]*px-tau
        if np.linalg.norm(g)<24 and np.linalg.norm(g)>4:
            out.append([*g,w.sum()])
    return np.array(out).reshape(-1,3)

def project(peaks_ab,ab,tau):
    rows=[]
    for i,(spots,angle) in enumerate(zip(peaks_ab,ab)):
        if not len(spots):continue
        q=spots[:,:2]
        z=-.001*(q@tau+.5*(q*q).sum(1))
        g=np.column_stack([q,z])@rot(*angle)
        g[g[:,0]<0]*=-1
        rows.append(np.column_stack([g,spots[:,2],np.full(len(g),i),q]))
    return np.vstack(rows) if rows else np.empty((0,7))



def reflections(rows,*,recover_pairs=False):
    """Merge Friedel mates and fit the middle of each rocking curve."""
    if not len(rows): return np.empty((0,4))
    left=np.ones(len(rows),bool)
    vectors=[]
    for k in np.argsort(-rows[:,3]):
        if not left[k]: continue
        d=rows[:,:3]-rows[k,:3]
        near=(np.linalg.norm(d[:,:2],axis=1)<.14)&(np.abs(d[:,2])<.8)&left
        left[near]=False
        group=rows[near]
        keep=group[:,3]>.23*rows[k,3]
        if keep.sum()==1 and recover_pairs:
            # A well-resolved opposite sign in a different frame can be
            # much dimmer. Require agreement after lifting both measured
            # centroids onto the Ewald sphere in specimen coordinates.
            p=rows[k,5:7]
            q=group[:,5:7]
            opposite=q@p < -.985*np.linalg.norm(q,axis=1)*np.linalg.norm(p)
            distinct=group[:,4]!=rows[k,4]
            close=np.linalg.norm(group[:,:3]-rows[k,:3],axis=1)<.10
            keep |= opposite & distinct & close & (group[:,3]>max(4000.,.1*rows[k,3]))
        if keep.sum()<2:continue
        z=group[keep,2]
        w=group[keep,3]
        g=np.average(group[keep,:3],axis=0,weights=w)
        # Fit log intensity near the Bragg maximum (ignore side lobes).
        if len(w)>=4 and np.ptp(z)>.015:
            a,b,c=np.polyfit(z-g[2],np.log(w),2,w=np.sqrt(w))
            if a<0 and abs(b/(2*a))<.8*np.ptp(z):
                g[2]-=b/(2*a)
        vectors.append([*g,rows[k,3]])
    return np.array(vectors).reshape(-1,4)

def angles(axis):
    x,y,z=axis*np.sign(axis[2])
    return np.array([math.atan2(y,z),math.atan2(-x,math.hypot(y,z))])

def follow_beam(ab, beam_mrad):
    """Map the indexed pole onto measured illumination, using Ry(beta) Rx(alpha)."""
    x,y,z = rot(*ab)[2]
    beam = np.r_[np.asarray(beam_mrad)*.001, 1.]
    bx,by,bz = beam/np.linalg.norm(beam)
    h = math.hypot(y,z)
    alpha = math.atan2(y,z)-math.asin(by/h)
    beta = math.atan2(bx,bz)-math.atan2(x,math.sqrt(h*h-by*by))
    return np.array([alpha,beta])

def intersections(vectors,limit=.34):
    g=vectors[:,:3]
    g=g/np.linalg.norm(g,axis=1,keepdims=True)
    w=vectors[:,3]**.55
    best=None
    for i in range(len(g)):
        for j in range(i):
            n=np.cross(g[i],g[j])
            if abs(n[2])<.24: continue
            n/=np.linalg.norm(n)
            if np.linalg.norm(angles(n))>limit:continue
            good=np.abs(g@n)<.007
            _,_,vt=np.linalg.svd(g[good]*np.sqrt(w[good,None]),full_matrices=True)
            axis=vt[-1]
            ab=angles(axis)
            if np.linalg.norm(ab)>limit:continue
            agree=(np.abs(g@axis)<.007)
            strength=np.sqrt(np.linalg.det((g[agree,:2].T*w[agree])@g[agree,:2]))
            score=strength/(1+(np.linalg.norm(ab)/.18)**2)
            if best is None or score>best[0]:
                best=(score,ab,agree)
    if best is None: raise ValueError('Too few independent reflections')
    return best[1],vectors[best[2]]



# Direct cells (angstroms) from the supplied reference CIFs, and wavelength
# at 300 kV. Only crystal data, never simulated specimen instances.
CELLS = dict(Au=(4.0782,0), Ag=(4.0853,0), MgO=(4.2117,0),
             Fe2O3=(5.0356,13.7489), ZnO=(3.2498,5.2066),
             graphite=(2.464,6.711), hBN=(2.504,6.661))

def lattice(material):
    a,c=CELLS[material]
    A=np.eye(3)*a
    if c:
        A[1]=[-.5*a,np.sqrt(.75)*a,0]
        A[2,2]=c
    hkl=np.mgrid[-8:9,-8:9,-17:18].reshape(3,-1).T
    if not c:
        hkl=hkl[np.all(hkl%2==hkl[:,:1]%2,axis=1)]
    elif material=='Fe2O3':
        h,k,l=hkl.T
        hkl=hkl[(-h+k+l)%3==0]
    g=hkl@np.linalg.inv(A).T*19.6875437
    length=np.linalg.norm(g,axis=1)
    return A,g[(length>=4)&(length<23.65)]

def basis(a,b):
    e=a/np.linalg.norm(a,axis=-1,keepdims=True)
    f=np.cross(e,b)
    f=f/np.linalg.norm(f,axis=-1,keepdims=True)
    return np.stack([e,np.cross(f,e),f],-1)

def nearest(R,A,start):
    uvw=np.mgrid[-3:4,-3:4,-3:4].reshape(3,-1).T
    keep=np.gcd.reduce(abs(uvw),axis=1)==1
    if A[1,0]!=0:
        # Enforce the index bound under changes of hexagonal basis.
        keep &= abs(uvw[:,0]-uvw[:,1])<=3
    dirs=uvw[keep]@A@R.T
    dirs/=np.linalg.norm(dirs,axis=1)[:,None]
    dirs*=np.where(dirs[:,2:3]<0,-1,1)
    ab=np.column_stack([np.arctan2(dirs[:,1],dirs[:,2]),-np.arcsin(np.clip(dirs[:,0],-1,1))])
    # Unit-vector chord distance is monotone in the physical angle.
    # Euclidean differences of stage readbacks distort it at finite beta.
    distance=np.linalg.norm(dirs-rot(*start)[2],axis=1)
    distance[np.any(abs(ab)>np.deg2rad([69,29]),axis=1)]=np.inf
    j=distance.argmin()
    return ab[j],uvw[keep][j]

def index(vectors,material,start=(0,0)):
    """Match two reciprocal vectors, rank by consensus, refine a proper rotation."""
    A,G=lattice(material)
    tree=cKDTree(G)
    gl=np.linalg.norm(G,axis=1)
    v=vectors[:80]
    d=np.linalg.norm(v[:,:3],axis=1)
    cand=[G[np.abs(gl-x)<.035] for x in d]
    ids=[i for i,c in enumerate(cand) if len(c)][:12]
    fits=[]
    for n,i in enumerate(ids):
        for j in ids[:n]:
            p,q=v[i,:3],v[j,:3]
            cosine=p@q/(d[i]*d[j])
            if abs(cosine)>.96: continue
            g,h=cand[i],cand[j]
            u,t=np.where(abs(g@h.T-cosine*np.outer(np.linalg.norm(g,axis=1),np.linalg.norm(h,axis=1)))<.005*d[i]*d[j])
            if len(u):
                fits.extend(basis(p,q)@basis(g[u],h[t]).transpose(0,2,1))
    if not fits:raise ValueError('No indexable reflection pairs')
    w=(v[:,3]/v[0,3])**.35
    best=-1
    for batch in range(0,len(fits),500):
        mats=np.array(fits[batch:batch+500])
        err,_=tree.query(v[:,:3]@mats,distance_upper_bound=.10)
        scores=(1/(1+(err/.03)**2))@w
        k=np.argmax(scores)
        if scores[k]>best:
            best,R=scores[k],mats[k]
    for radius in [.09,.05,.035,.025]:
        err,ids=tree.query(v[:,:3]@R)
        mask=err<radius
        if mask.sum()<2: raise ValueError('Insufficient lattice consensus')
        u,_,vt=np.linalg.svd((v[mask,:3].T*w[mask])@G[ids[mask]])
        R=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    ab,uvw=nearest(R,A,start)
    return ab,v[mask],uvw,R


def index_mixture(vectors, materials=('MgO','Au','ZnO')):
    """Test each known powder phase and retain its independently indexed support."""
    candidates=[]
    for mat in materials:
        try:
            ab,chosen,uvw,R=index(vectors,mat)
        except ValueError:
            continue
        # Reward independent observations and their share of the total intensity.
        weight=float(np.sum(chosen[:,3]**.35))
        candidates.append((weight,mat,ab,chosen,uvw,R))
    if not candidates:
        raise ValueError('No powder lattice matches the diffraction vectors')
    return max(candidates,key=lambda k:k[0])[1:]

