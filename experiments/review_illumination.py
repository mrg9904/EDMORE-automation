"""Build an offline C2 inspection page from the original paired Flucam measurements."""
import argparse
import base64
import html
import json
from pathlib import Path
import cv2
import numpy as np


def pair_indices(measurements, label):
    """Find the last complete low/high pair at a common magnification."""
    for i in range(len(measurements)-2,-1,-1):
        a,b=measurements[i:i+2]
        if (a['label']==b['label']==label and a['intensity']<b['intensity']
                and a['px_nm']==b['px_nm'] and a.get('position_um')==b.get('position_um')):
            return i,i+1
    raise ValueError(f'Missing complete C2 {label} pair')


def prepare(folder):
    rows=json.loads((folder/'apertures.json').read_text())
    for row in rows.values():
        frames=np.load(folder/row['frames'],allow_pickle=False)
        view=[]
        measurements=row['measurements']
        if len(frames)!=len(measurements):
            raise ValueError('Cannot match C2 frames to recorded measurements')
        for i in pair_indices(measurements,'baseline')+pair_indices(measurements,'verify'):
            m=row['measurements'][i].copy()
            raw=frames[i]
            # The raw array is untouched. Use independent display levels per exposure.
            level=max(1.,float(np.percentile(raw,99.95)))
            ok,png=cv2.imencode('.png',np.clip(raw*(235./level),0,255).astype('uint8'))
            if not ok:
                raise ValueError('Flucam preview encoding failed')
            m['image']='data:image/png;base64,'+base64.b64encode(png).decode()
            view.append(m)
        row['view']=view
        for i,k in [(0,'before_nm'),(2,'after_nm')]:
            np.testing.assert_allclose(np.linalg.norm(np.subtract(view[i]['centre_nm'],
                                       view[i+1]['centre_nm'])),row[k])
    return rows


PAGE="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>C2 alignment · AutoZoneAxis</title><style>
*{box-sizing:border-box}body{max-width:1090px;background:#0d171e;color:#eaf5fc;font:16px/1.45 'Segoe UI',sans-serif;margin:auto;padding:20px}
h1,h2,p{margin:4px 0 12px}h1{font-size:29px}h2{font-size:19px}small{letter-spacing:.1em;color:#92ded5}
button,select{font:inherit;background:#19303c;color:inherit;padding:7px 12px;border:1px solid #587787;border-radius:6px;cursor:pointer}
[aria-pressed=true]{color:#09242a;background:#91e6d7}nav{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:15px 0}
section{display:grid;grid-template-columns:1fr 1fr;gap:14px}article{background:#142833;padding:14px;border-radius:10px}
canvas{display:block;width:100%;background:black;border-radius:4px}p,footer{color:#bfced8}strong{color:#ffd091}
#summary{margin-top:20px}.scroll{overflow:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;white-space:nowrap}
th,td{text-align:right;padding:8px 10px;border-bottom:1px solid #3b4d57}td:first-child,th:first-child{text-align:left}
footer{margin-top:20px;font-size:14px}label{cursor:pointer}input{accent-color:#7be4d2}
@media(max-width:660px){section{grid-template-columns:1fr}body{padding:10px}}
</style><small>AUTOZONEAXIS　 /　 TITAN 300　 /　 FLUCAM</small>
<h1>Does the beam move when the intensity changes?</h1>
<p>RUN_LABEL · seed RUN_SEED. Compare each pair at fixed beam shift. The orange cross marks the low-intensity centre and the cyan ring marks the high-intensity centre. The grey plus marks the screen centre.</p>
<nav><select id="hole" aria-label="Aperture"><option>150</option><option>50</option></select>µm C2
<button id="lo">Low</button><button id="hi">High</button><button id="blend">Overlay</button>
<label><input type="checkbox" checked id="marks"> Centres</label></nav>
<section><article><h2 id="pre"></h2><canvas width="700" height="560" id="before"></canvas></article>
<article><h2 id="post"></h2><canvas width="700" height="560" id="after"></canvas></article></section>
<p id="details"></p>
<p>Compare the low and high intensity marks within each view. Beam shift stays fixed within each pair and can change between pairs. The two views use the same distance scale, even at different magnifications. Contrast is adjusted for display.</p>
<div id="summary"></div>
<script>
const data=DATA_JSON,results=TABLE_JSON,$=id=>document.getElementById(id);
let kind='blend',version=0;
function draw(which,arr,pxPerNm,seq){
 const ctx=$(which).getContext('2d'),scale=arr[0].px_nm*pxPerNm;
 const ims=arr.map(d=>{let img=new Image();img.src=d.image;return img});
 Promise.all(ims.map(i=>i.decode())).then(()=>{
 if(seq!==version)return;
 ctx.fillStyle='#000';ctx.fillRect(0,0,700,560);
 ctx.save();ctx.translate(350,280);
 ims.forEach((im,i)=>{if((kind==='lo'&&i)||(kind==='hi'&&!i))return;
 ctx.globalAlpha=kind==='blend' && i ? .52 : 1;
 const w=im.naturalWidth*scale,h=im.naturalHeight*scale;
 ctx.drawImage(im,-w/2,-h/2,w,h)});
 ctx.globalAlpha=1;ctx.lineWidth=2.8;
 if($('marks').checked){
 ctx.strokeStyle='#89939b';ctx.beginPath();ctx.moveTo(-10,0);ctx.lineTo(10,0);ctx.moveTo(0,-10);ctx.lineTo(0,10);ctx.stroke();
 arr.forEach((a,i)=>{let x=a.centre_nm[0]*pxPerNm,y=-a.centre_nm[1]*pxPerNm;ctx.strokeStyle=i?'#39f8ed':'#ffad42';ctx.beginPath();
 if(i)ctx.arc(x,y,14,0,2*Math.PI);else{ctx.moveTo(x-9,y);ctx.lineTo(x+9,y);ctx.moveTo(x,y-9);ctx.lineTo(x,y+9)}
 ctx.stroke()})}
 const length=[1000,500,200,100,50,20,10].find(n=>n*pxPerNm<=145)||10;
 ctx.fillStyle='#fff';ctx.fillRect(-315,218,length*pxPerNm,4);
 ctx.font='20px Segoe UI';ctx.fillText(length+' nm',-315,250);ctx.restore()})
}
function display(){
 const n=++version,r=data[$('hole').value],v=r.view;
 const extent=k=>Math.max(...v.map(a=>Math.abs(a.centre_nm[k])+a.radius_nm+Math.hypot(...a.stig_nm)));
 const scale=Math.min(310/extent(0),204/extent(1));
 $('lo').textContent='Low '+v[0].intensity.toFixed(4);$('hi').textContent='High '+v[1].intensity.toFixed(4);
 ['lo','hi','blend'].forEach(k=>$(k).setAttribute('aria-pressed',String(k===kind)));
 const mag=m=>m.mag?' · '+m.mag/1000+' kx':'';
 $('pre').textContent='Before · '+r.before_nm.toFixed(2)+' nm walk'+mag(v[0]);$('post').textContent='After · '+r.after_nm.toFixed(2)+' nm walk'+mag(v[2]);
 $('details').textContent='Aperture travel in µm　X '+(r.final_um[0]-r.start_um[0]).toFixed(2)+'　Y '+(r.final_um[1]-r.start_um[1]).toFixed(2)+'　|　'+r.measurements.length+' Flucam frames　|　'+r.seconds.toFixed(1)+' s';
 draw('before',v.slice(0,2),scale,n);draw('after',v.slice(2),scale,n)}
$('hole').onchange=$('marks').onchange=display;
for(let k of ['lo','hi','blend'])$(k).onclick=()=>{kind=k;display()};
display();
if(results.length){
 const pair=a=>a.map(n=>n.toFixed(2)).join(' → ');
 $('summary').innerHTML='<h2>Separate mode-switch tests</h2><p>These tests stop before HRTEM. They check both aperture positions, common beam tilt and condenser stigmation, probe placement and camera flags. Distances are in nm.</p><div class="scroll"><table><thead><tr><th>Specimen</th><th>Seed</th><th>150 µm walk</th><th>50 µm walk</th><th>Probe error</th><th>Checks</th></tr></thead><tbody>'+results.map(r=>'<tr><td>'+r.sample+'</td><td>'+r.seed+'</td>'+(r.passed?'<td>'+pair(r.walk_nm['150'])+'</td><td>'+pair(r.walk_nm['50'])+'</td><td>'+r.footprint_nm.toFixed(2)+'</td><td>Pass</td>':'<td colspan="4">Failed</td>')+'</tr>').join('')+'</tbody></table></div>'
}
</script><footer>Displacements refer to fitted centres in the simulated specimen plane. Subpixel residuals describe numerical repeatability in this run. They do not measure mechanical aperture offsets or establish accuracy on hardware.</footer></html>"""


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('record',type=Path)
    ap.add_argument('checks',nargs='*',type=Path)
    args=ap.parse_args()
    info=json.loads((args.record/'run.json').read_text(encoding='utf8'))
    rows=prepare(args.record/info['sample'])
    checks=[r for folder in args.checks for r in json.loads((folder/'checks.json').read_text())]
    checks.sort(key=lambda r:r['seed'])
    label=info.get('label',info['sample'].replace('_',' '))
    src=PAGE.replace('RUN_LABEL',html.escape(label)).replace('RUN_SEED',str(int(info['seed'])))
    src=src.replace('DATA_JSON',json.dumps(rows)).replace('TABLE_JSON',json.dumps(checks))
    out=args.record/'illumination.html'
    out.write_text(src,encoding='utf8')
    print(out)
