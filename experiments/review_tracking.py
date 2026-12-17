"""Build a self-contained, step-by-step review of a completed beta sweep."""
import argparse
import base64
import html
import json
from pathlib import Path

import cv2
import numpy as np


def steps(folder):
    log=json.loads((folder/'travel.json').read_text())
    previous=anchor=first=None
    advance=None
    for event in log:
        action=event['event']
        if action=='image':
            frame=event['file']
            if previous is None:
                anchor=previous=frame
                start=event['ab_deg'][1]
                field=event['px_nm']*len(np.load(folder/frame))
        elif action=='predict_xy':
            advance=event['readback_nm']
        elif action=='registered' and first is None:
            first=frame
            motion=np.asarray(event['residual_nm'])
            moves=[]
        elif action=='xy':
            moves.append(event['readback_nm'])
        elif action=='rollback':
            first=None
            advance=None
        elif action=='centred':
            yield dict(files=[previous,first,frame],anchor=anchor,beta0=start,field=field,
                       measured=motion.tolist(),moves=moves,advance=advance,**event)
            previous=frame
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
.grid{display:grid;gap:1.2vw;grid-template-columns:repeat(3,1fr)}img{display:block;width:100%;margin:.45em 0}
figure{margin:0;min-width:0}nav{display:flex;align-items:center;gap:16px;margin:20px 0}
input{flex:1;min-width:60px;accent-color:#73e2c3}button{background:#263c4d;color:white;
border:1px solid #7792a5;border-radius:6px;padding:8px 15px;cursor:pointer}button:disabled{opacity:.4}
#pose{font-size:1.2em}p,nav,footer{font-variant-numeric:tabular-nums}footer{border-top:1px solid #385061;padding:12px 0}
@media(max-width:700px){.grid{grid-template-columns:1fr}nav{position:sticky;top:0;background:#101820;padding:8px 0}}
</style>
<small>EDMORE TITAN 300 &nbsp; / &nbsp; BM-CETA &nbsp; / &nbsp; TRACKING REVIEW</small>
<h1>@TITLE@</h1><div id="pose"></div>
<nav><button id="prev">← Back</button><input id="slider" type="range" min="1" value="1"
aria-label="Beta step"><b id="index"></b><button id="next">Next →</button></nav>
<main class="grid"><figure>Before tilt<img alt="Previous field"><small></small></figure>
<figure>After beta tilt<img alt="Displaced field"><small></small></figure>
<figure>After XY correction<img alt="Verified field"><small></small></figure></main>
<p id="values"></p><footer>Use the arrow keys or slider to inspect each accepted step. The middle image is the first
registered frame at the new tilt, including predictive X motion when indicated. The last image is the verified result after all XY moves. It repeats the middle
image when no correction was needed. X and Y are in specimen coordinates. Displacement is measured from the
sweep anchor. The centring residual also includes the estimated initial target offset. Images share a display
window set by the anchor's 1st and 99th percentiles. No intermediate frames are synthesized.</footer>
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
  document.querySelectorAll("figure").forEach((f,j)=>{
    f.querySelector("img").src="data:image/png;base64,"+frames[r.files[j]];
    f.querySelector("small").textContent=r.files[j]+" · "+labels[j];
  });
  byId("values").textContent="Estimated β height "+fixed(r.beta_height_nm/1000,3)+
    " µm    ·    "+(r.advance===null?"":"Predictive X "+fixed(r.advance,1)+" nm    ·    ")+
    "Feedback XY   "+(r.moves.map(vec).join(" → ")||"None");
}
slider.oninput=()=>show(+slider.value);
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
