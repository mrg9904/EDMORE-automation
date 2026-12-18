"""Build an offline English player from one local session."""
from pathlib import Path
import json,base64,sys,re
HERE=Path(__file__).parent


def highlights(events):
    """Keep original operation numbers and the last acquisition visible at that instant."""
    selected=set()
    def pick(stage,prefix,last=False):
        rows=[e for e in events if e['step']==stage and e['action'].startswith(prefix)]
        if rows:
            selected.add(rows[-1 if last else 0]['n'])
    pick(1,'Load ')
    pick(1,'Set the simulated beta')
    pick(1,'Verify the corrected')
    # Include the accepted pair, even if an earlier field had to be rejected.
    for prefix in ('Capture the coarse image before','Capture the coarse image after'):
        captured=None
        for event in events:
            if event['step']!=2:continue
            if event['action'].startswith(prefix):captured=event['n']
            if event['action'].startswith('Reject this measurement'):
                selected.add(event['n'])
                captured=None
            if event['action'].startswith('Register the tilt pair'):
                if captured:selected.add(captured)
                break
    pick(2,'Register the tilt pair')
    pick(2,'Register the tilt pair',last=True)
    pick(3,'Acquire a BM-Ceta survey and select')
    pick(3,'Acquire another BM-Ceta image',last=True)
    pick(3,'Store the selected')
    pick(4,'Measure the probe footprint')
    pick(5,'Start with ')
    pick(5,'Record diffraction frame',last=True)
    pick(6,'Fit a candidate')
    pick(6,'Acquire a wide-field BM-Ceta')
    pick(6,'Verify centring after')
    # Keep the largest directly measured X walk with its subsequent check.
    shifts=[]
    for e in events:
        if e['action'].startswith('Register the wide field'):
            x=re.match(r'Displacement \(([+-]?[0-9.]+),',e['extra'])
            if x:shifts.append((abs(float(x[1])),e['n']))
    if shifts:
        n=max(shifts)[1]
        selected.add(n)
        for e in events[n:]:
            if e['action'].startswith('Verify centring after'):
                selected.add(e['n'])
                break
    pick(6,'Verify centring after',last=True)
    pick(6,'Record diffraction frame',last=True)
    pick(6,'Select [')
    pick(7,'Image the illumination disc')
    pick(7,('Measure +','Measure -','Retain the geometric'))
    pick(7,'Register the tilted field')
    pick(8,'Check ',last=True)
    pick(8,'Save the unmodified')
    pick(9,'Compare residual height')
    pick(9,'Check crystal orientation')
    pick(9,'Review the BM-Ceta')
    pick(9,'Calculate the ')
    # Older recordings may use other wording. Always keep all nine chapters.
    for stage in range(1,10):
        chapter=[e for e in events if e['step']==stage]
        if not any(e['n'] in selected for e in chapter):
            selected.add(chapter[0]['n'])
    last_frame=None
    result=[]
    for e in events:
        if e['frame']:last_frame=e
        if e['n'] in selected:
            item=e.copy()
            if last_frame:
                item.update(frame=last_frame['frame'],label=last_frame['label'],frame_n=last_frame['n'])
            result.append(item)
    return result


def build(folder):
    folder=Path(folder)
    data=[json.loads(s) for s in (folder/'timeline.jsonl').read_text('utf8').splitlines()]
    info=json.loads((folder/'run.json').read_text('utf8'))
    assert {d['step'] for d in data}==set(range(1,10))
    assert all(d['action'] and d['why'] and d['n']==i+1 for i,d in enumerate(data))
    def image(path):
        mime='jpeg' if path.suffix=='.jpg' else 'png'
        return 'data:image/'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode('ascii')
    ui=next(folder/n for n in ['ui-80.png','ui-40.png','ui-9.png','ui-2.png'] if (folder/n).is_file())
    doc=(HERE/'player.html').read_text(encoding='utf8')
    assert not re.search(r'[\u4e00-\u9fff]',doc+json.dumps(data,ensure_ascii=False))
    for name,events in [('index.html',data),('highlights.html',highlights(data))]:
        files={file for d in events for file in (d['screen'],d['frame']) if file}
        items={file:image(folder/file) for file in sorted(files)}
        items['panel']=image(ui)
        meta=dict(info,highlights=name=='highlights.html',total_actions=len(data))
        payload=json.dumps(dict(events=events,info=meta,assets=items),separators=(',',':')).replace('</','<\\/')
        (folder/name).write_text(doc.replace('/*DATA*/',payload),encoding='utf8')
    return folder/'index.html'
if __name__=='__main__':print(build(sys.argv[1]))
