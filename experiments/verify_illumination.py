"""Exercise the shared optics on one dedicated Twin. Stop before HRTEM. No scoring."""
from datetime import datetime
from pathlib import Path
import argparse
import json
import sys
import traceback
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'demo_au'))
import launch
from microscope import observer
from nanobeam import xy, IMG
from mlm3 import zone_axis as za


class FinishCheck(Exception):
    pass


def check(client, sample, seed, folder):
    dest=folder/sample
    dest.mkdir()
    za.prepare(client,sample,seed)
    transitions=[]
    def capture(event,**info):
        if event not in ('optics_checked','c2_aligned','target_check','target_found',
                          'target_verified','tilted','relock','registered','hrtem'):
            return
        o=client.optics
        c2=o.aperture_mechanisms.get_mechanism('C2')
        transitions.append(dict(event=event,mode='IMG' if o.projector_mode==IMG else 'DIFF',
            aperture=c2.aperture.name,position_um=(xy(c2.position)*1e6).tolist(),
            tilt_mrad=(xy(o.deflectors.beam_tilt)*1e3).tolist(),
            beam_nm=(xy(o.deflectors.beam_shift)*1e9).tolist(),
            stig=xy(o.stigmators.condenser_stigmator).tolist()))
        if event=='hrtem':
            raise FinishCheck()
    token=observer.set(capture)
    try:
        try:
            launch.run(client,sample,dest)
        except FinishCheck:
            pass
        else:
            raise AssertionError('Expected to stop at HRTEM setup')
    finally:
        observer.reset(token)
        (dest/'transitions.json').write_text(json.dumps(transitions,indent=2))
    def read(filename):
        return json.loads((dest/filename).read_text())
    rows=read('apertures.json')
    assert set(rows)=={'50','150'}
    for row in rows.values():
        assert row['accepted'] and row['after_nm']<=3.
        measures=row['measurements']
        raw=np.load(dest/row['frames'])
        assert len(raw)==len(measures)
        assert np.linalg.norm(np.subtract(*[i['centre_nm'] for i in measures[-2:]]))<=3.
    states={i['event']:i for i in transitions}
    assert states['target_verified']['mode']=='DIFF'
    assert states['target_found']['mode']==states['hrtem']['mode']=='IMG'
    assert all(np.allclose(i['tilt_mrad'],transitions[0]['tilt_mrad'],atol=1e-6)
               for i in transitions)
    for i in transitions[transitions.index(states['target_check'])+1:]:
        h=i['aperture']
        assert np.allclose(i['stig'],states['target_check']['stig'],atol=1e-6)
        assert np.allclose(i['position_um'],rows[h]['final_um'],atol=.05)
        if i['mode']=='IMG':
            assert h=='150'
            assert np.allclose(i['beam_nm'],rows[h]['beam_nm'],atol=.01)
        else:
            assert h=='50'
    # Independent read after the controller has stopped.
    camera,over,damage=za.camera_safety(client)
    assert camera==1 and over==0 and damage==0
    probe=read('probe/checks.json')[-1]
    assert probe['accepted'] and probe['footprint_error_nm']<1.5
    return dict(sample=sample,seed=seed,passed=True,over=over,damage=damage,
                footprint_nm=probe['footprint_error_nm'],origin_px=probe['direct_change_px'],
                walk_nm={h:[r['before_nm'],r['after_nm']] for h,r in rows.items()},
                frames=sum(len(r['measurements']) for r in rows.values()))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--port',type=int,default=27500)
    ap.add_argument('--indices',type=int,nargs='+',default=list(range(len(za.SAMPLES))))
    args=ap.parse_args()
    folder=root/'outputs'/'illumination'/(datetime.now().strftime('%Y%m%d-%H%M%S-%f')+f'-{args.port}')
    folder.mkdir(parents=True)
    print(folder,flush=True)
    launch.snapshot(folder)
    results=[]
    port=launch.available(args.port)
    with launch.twin(folder,port,True):
        client=za.connect(host='127.0.0.1',port=port)
        try:
            for i in args.indices:
                sample=za.SAMPLES[i]
                try:
                    row=check(client,sample,args.seed+i,folder)
                except Exception as exc:
                    traceback.print_exc()
                    row=dict(sample=sample,seed=args.seed+i,passed=False,error=repr(exc))
                results.append(row)
                print('CHECK',row,flush=True)
                (folder/'checks.json').write_text(json.dumps(results,indent=2))
        finally:
            client.disconnect()
    if not all(r['passed'] for r in results):
        raise SystemExit(1)


if __name__=='__main__':
    main()
