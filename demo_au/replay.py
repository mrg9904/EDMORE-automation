"""Build an offline English player from one local session."""
from pathlib import Path
import json,base64,sys,re
HERE=Path(__file__).parent
def build(folder):
    folder=Path(folder)
    data=[json.loads(s) for s in (folder/'timeline.jsonl').read_text('utf8').splitlines()]
    info=json.loads((folder/'run.json').read_text('utf8'))
    assert {d['step'] for d in data}==set(range(1,10))
    assert all(d['action'] and d['why'] and d['n']==i+1 for i,d in enumerate(data))
    def image(path):
        mime='jpeg' if path.suffix=='.jpg' else 'png'
        return 'data:image/'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode('ascii')
    items={name:image(folder/name) for d in data for name in (d['screen'],d['frame']) if name}
    ui=next(folder/n for n in ['ui-80.png','ui-40.png','ui-9.png','ui-2.png'] if (folder/n).is_file())
    items['panel']=image(ui)
    doc=(HERE/'player.html').read_text(encoding='utf8')
    assert not re.search(r'[\u4e00-\u9fff]',doc+json.dumps(data,ensure_ascii=False))
    payload=json.dumps(dict(events=data,info=info,assets=items),separators=(',',':')).replace('</','<\\/')
    output=folder/'index.html'
    output.write_text(doc.replace('/*DATA*/',payload),encoding='utf8')
    return output
if __name__=='__main__':print(build(sys.argv[1]))
