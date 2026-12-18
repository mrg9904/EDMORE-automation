"""Build a self-contained, step-by-step review of a completed beta sweep."""
import argparse
import base64
import html
import json
from pathlib import Path

import cv2
import numpy as np


def target_fraction(position,pose,field):
    """Convert a measured centre to fractional image coordinates on Titan 3217."""
    # These are the calibrated tracking magnifications, independent of binning.
    views=[(1291.83,83.74),(2140.22,83.7769),(3409.3,83.62678)]
    rotation=next((angle for width,angle in views if np.isclose(width,field,rtol=.001)),None)
    if rotation is None or position is None:
        return None
    a,b=np.radians(pose)
    theta=np.radians(rotation)
    ct,st=np.cos(theta),np.sin(theta)
    P=np.array([[np.cos(b),np.sin(a)*np.sin(b)],[0.,np.cos(a)]])
    detector=np.array([[ct,st],[st,-ct]])@P@position
    fraction=.5+detector/field
    return fraction.tolist() if np.all((fraction>=0)&(fraction<=1)) else None


def steps(folder):
    log=json.loads((folder/'travel.json').read_text())
    previous=anchor=first=None
    advance=None
    poses={}
    prior=None
    moves=[]
    rollback=False
    for event in log:
        action=event['event']
        if action=='image':
            frame=event['file']
            poses[frame]=event['ab_deg']
            if previous is None:
                anchor=previous=frame
                prior=None
                rollback=False
                start=event['ab_deg'][1]
                field=event['px_nm']*len(np.load(folder/frame,mmap_mode='r',allow_pickle=False))
        elif action=='predict_xy':
            advance=event['readback_nm']
        elif action=='registered':
            last=np.asarray(event['residual_nm'])
            if rollback and np.isclose(poses[frame][1],start,atol=.0001,rtol=0):
                # The return image is the starting view for a smaller retry.
                previous=frame
                prior=last
                continue
            rollback=False
            if first is None:
                first=frame
                motion=last
                moves=[]
        elif action=='xy' and first is not None:
            moves.append(event['readback_nm'])
        elif action=='rollback':
            first=None
            advance=None
            rollback=True
        elif action=='centred':
            if first is None:
                raise ValueError('Missing image for a completed beta step')
            files=[previous,first,frame]
            markers=None
            if 'residual_nm' in event:
                # Residual = initial target offset + shift relative to the anchor.
                # Recover the offset from logged measurements, with no truth data.
                offset=np.asarray(event['residual_nm'])-last
                before=offset if prior is None else offset+prior
                positions=[before,offset+motion,offset+last]
                coords=[target_fraction(v,poses[f],field) for v,f in zip(positions,files)]
                if None not in coords:
                    markers=coords
            yield dict(files=files,anchor=anchor,beta0=start,field=field,markers=markers,
                       measured=motion.tolist(),moves=moves,advance=advance,**event)
            previous=frame
            prior=last
            advance=None
            start=event['ab_deg'][1]
            first=None
        elif action=='probe' and event['reason']=='beta_arrival':
            previous=first=None


def build(folder,out,title):
    rows=list(steps(folder))
    if not rows:
        raise ValueError('No completed beta step')
    images={}
    for row in rows:
        # Use a common display window across each sweep. Raw arrays stay intact.
        lo,hi=np.percentile(np.load(folder/row['anchor']),[1,99])
        for name in row['files']:
            if name in images:
                continue
            raw=np.load(folder/name).astype(float)
            gray=np.clip((raw-lo)*255/max(1.,hi-lo),0,255).astype('uint8')
            ok,png=cv2.imencode('.png',gray)
            if not ok:
                raise ValueError('Failed to render frame')
            images[name]=base64.b64encode(png).decode()
    page=PAGE.replace('@STEPS@',json.dumps(rows)).replace('@IMAGES@',json.dumps(images))
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(page.replace('@TITLE@',html.escape(title)),encoding='utf8')


PAGE="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>@TITLE@</title>
<style>
body{background:#101820;color:#edf2f6;font:16px/1.5 system-ui;margin:3vw auto;width:94%;max-width:1480px}
h1{font-weight:500;line-height:1.2;margin:.45em 0}small,footer{color:#abbcc9}b{color:#73e2c3}
.grid{display:grid;gap:1.2vw;grid-template-columns:repeat(3,1fr)}
.field{position:relative;aspect-ratio:1;overflow:hidden;margin:.45em 0}
.field img{position:absolute;display:block;width:100%;height:auto;image-rendering:pixelated}
.marker{position:absolute;width:var(--diameter,6%);aspect-ratio:1;border-radius:50%;
border:2px solid #73e2c3;box-shadow:0 0 0 1px #101820,inset 0 0 0 1px #101820;
box-sizing:border-box;transform:translate(-50%,-50%);pointer-events:none}
.options{display:flex;flex-wrap:wrap;gap:4px 1.5em;align-items:center;margin:0 0 .6em}
.options label{display:flex;align-items:center;gap:6px;min-height:40px}
.options input{min-width:1em;flex:none;width:1.1em;height:1.1em}
figure{margin:0;min-width:0}nav{display:flex;align-items:center;gap:16px;margin:20px 0}
input{flex:1;min-width:60px;accent-color:#73e2c3}button{background:#263c4d;color:white;
border:1px solid #7792a5;border-radius:6px;padding:8px 15px;cursor:pointer}button:disabled{opacity:.4}
#pose{font-size:1.2em}p,nav,footer{font-variant-numeric:tabular-nums}footer{border-top:1px solid #385061;padding:12px 0}
@media(max-width:700px){.grid{grid-template-columns:1fr}nav{position:sticky;top:0;z-index:2;background:#101820;padding:8px 0;gap:6px}
button{padding:11px 9px}input{min-width:40px}#index{white-space:nowrap}}
</style>
<small>EDMORE TITAN 300 &nbsp; / &nbsp; BM-CETA &nbsp; / &nbsp; TRACKING REVIEW</small>
<h1>@TITLE@</h1><div id="pose" aria-live="polite"></div>
<nav><button id="prev">← Back</button><input id="slider" type="range" min="1" value="1"
aria-label="Beta step"><b id="index"></b><button id="next">Next →</button></nav>
<div class="options">
<label><input type="checkbox" id="locate" checked> Show target estimate</label>
<label><input type="checkbox" id="zoom"> Zoom all three views</label>
<small id="scale"></small></div>
<main class="grid">
<figure>Before tilt<div class="field"><img alt="Previous field"><span class="marker" hidden></span></div><small></small></figure>
<figure>After beta tilt<div class="field"><img alt="Displaced field"><span class="marker" hidden></span></div><small></small></figure>
<figure>After XY correction<div class="field"><img alt="Verified field"><span class="marker" hidden></span></div><small></small></figure>
</main>
<p id="values"></p><footer>Use the arrow keys or slider to inspect each accepted wide-field step.
The ring shows the target position estimated from image registration. Its size is a visual guide.
Zoom uses the same crop in all three frames. The middle frame includes predictive X motion when indicated.
The last view repeats the middle one when no further XY correction was needed.
The measured shift is relative to the first frame of the sweep. The centring residual includes the initial target offset.
The images share the first frame’s 1st to 99th percentile intensity range.</footer>
<script>
const rows=@STEPS@,frames=@IMAGES@;
const byId=s=>document.getElementById(s), slider=byId("slider");
slider.max=rows.length;
const fixed=(v,p=2)=>v.toFixed(p), vec=v=>"("+v.map(x=>fixed(x,1)).join(", ")+") nm";
function show(i){
  i=Math.max(1,Math.min(rows.length,i));slider.value=i;
  const r=rows[i-1], [a,b]=r.ab_deg;
  byId("index").textContent=i+" / "+rows.length;
  byId("prev").disabled=i===1;byId("next").disabled=i===rows.length;
  byId("pose").textContent="α "+fixed(a,3)+"°     ·     β "+fixed(r.beta0,4)+"° → "+fixed(b,4)+
    "°     ·     Δβ "+fixed(r.step_deg,4)+"°     ·     Field "+fixed(r.field/1000)+" µm";
  const labels=["Before move","Measured shift "+vec(r.measured),"Centring residual "+vec(r.residual_nm)];
  byId("locate").disabled=!r.markers;
  const bounds=[0,1].map(k=>{
    const coords=r.markers?r.markers.map(p=>p[k]):[.5];
    return [Math.min(...coords),Math.max(...coords)];
  });
  const z=byId("zoom").checked?Math.max(1,Math.min(4,...bounds.map(([lo,hi])=>.78/Math.max(.01,hi-lo)))):1;
  const left=bounds.map(([lo,hi])=>Math.max(0,Math.min(1-1/z,(lo+hi-1/z)/2)));
  byId("scale").textContent=fixed(z,1)+"× display · "+fixed(r.field/z,0)+" nm across"+
    (r.markers?"":" · Position unavailable");
  document.querySelectorAll("figure").forEach((f,j)=>{
    const im=f.querySelector("img"),marker=f.querySelector(".marker");
    if(im.dataset.file!==r.files[j]){
      im.src="data:image/png;base64,"+frames[r.files[j]];
      im.dataset.file=r.files[j];
    }
    im.style.width=(100*z)+"%";
    im.style.left=(-100*left[0]*z)+"%";
    im.style.top=(-100*left[1]*z)+"%";
    marker.hidden=!r.markers||!byId("locate").checked;
    if(!marker.hidden){
      marker.style.left=(100*(r.markers[j][0]-left[0])*z)+"%";
      marker.style.top=(100*(r.markers[j][1]-left[1])*z)+"%";
      marker.style.setProperty("--diameter",(5+3*(z-1))+"%");
    }
    f.querySelector("small").textContent=r.files[j]+" · "+labels[j];
  });
  byId("values").textContent="Estimated β height "+fixed(r.beta_height_nm/1000,3)+
    " µm    ·    "+(r.advance===null?"":"Predictive X "+fixed(r.advance,1)+" nm    ·    ")+
    "Feedback XY   "+(r.moves.map(vec).join(" → ")||"None");
}
slider.oninput=()=>show(+slider.value);
byId("locate").onchange=byId("zoom").onchange=()=>show(+slider.value);
byId("prev").onclick=()=>show(+slider.value-1);byId("next").onclick=()=>show(+slider.value+1);
document.onkeydown=e=>{if(["ArrowLeft","ArrowRight"].includes(e.key)){
  e.preventDefault();show(+slider.value+(e.key==="ArrowLeft"?-1:1));}};
show(1)
</script></html>"""


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tracking',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--title',default='Beta tilt and particle tracking')
    args=parser.parse_args()
    build(args.tracking,args.output,args.title)
