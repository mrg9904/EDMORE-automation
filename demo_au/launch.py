"""Run the local controller with an English guide on a dedicated JEOL-style Twin."""
import argparse, base64, contextlib, ctypes, hashlib, json, math, os, socket, subprocess, sys, time, traceback
from ctypes import wintypes
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode
import cv2
import numpy as np
import psutil
from playwright.sync_api import sync_playwright

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CODE=HERE.parent
VERSION='v70'
SAMPLE='Au_on_holey_carbon'
SPECIMENS={'au':(SAMPLE,'Au on holey carbon','Au',17350),
           'zno':('needles_on_holey','ZnO needles on holey carbon','ZnO',911745)}
RUNTIME=Path(os.environ.get('AUTOZONE_TWIN_ROOT',ROOT)).resolve()
if (ROOT/'.browsers').is_dir():
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH',str(ROOT/'.browsers'))
os.environ.update(EDMORE=str(RUNTIME/'EDMORE'),
                  TEM_TWIN_INSTRUMENT='titan_3217',TEM_TWIN_FAST='0',TEM_TWIN_WAVE_CACHE='1',TEM_TWIN_LEAN='1')
sys.path[:0]=[str(CODE),str(RUNTIME/'MLM3_Challenges')]
from mlm3 import zone_axis as za
from zones_solution import run
from microscope import observer
from narration import STAGES,TABS,Narration,Monitor

def snapshot(folder):
    if Path(sys.modules[run.__module__].__file__).resolve()!=CODE/'zones_solution.py':
        raise RuntimeError('Controller import path changed')
    lines=[hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name for p in sorted(CODE.glob('*.py'))]
    (folder/'SOURCES.sha256').write_text('\n'.join(lines)+'\n')

def preview(image,diff):
    if isinstance(image,Path):return image.read_bytes()
    a=image.astype('float32')
    if diff:a=np.log1p(np.maximum(a,0))
    lo,hi=np.percentile(a,[.15,99.9])
    return cv2.imencode('.png',np.clip((a-lo)*255/max(hi-lo,1e-6),0,255).astype('uint8'))[1].tobytes()

def geometry(title):
    u=ctypes.windll.user32
    rect=wintypes.RECT()
    u.SystemParametersInfoW(48,0,ctypes.byref(rect),0)
    w,h=rect.right-rect.left,rect.bottom-rect.top
    split=max(int(.665*w),min(970,w-390))
    wnd=u.FindWindowW(None,title) or ctypes.windll.kernel32.GetConsoleWindow()
    if wnd and u.IsWindowVisible(wnd):
        u.ShowWindow(wnd,9)
        u.MoveWindow(wnd,rect.left+split,rect.top,w-split,h,True)
    return dict(left=rect.left,top=rect.top,width=split,height=h)

def available(port):
    for base in range(port,port+120,3):
        try:
            for pt in [base,base+1253,base+1254]:
                with socket.socket() as s:s.bind(('127.0.0.1',pt))
        except OSError:continue
        return base
    raise RuntimeError('No free Twin ports found.')

@contextlib.contextmanager
def twin(folder,port,record,specimen='au'):
    _,label,material,_=SPECIMENS[specimen]
    pageport=port+1254
    logfile=folder/'server.log'
    args=[sys.executable,'-u','-m','tem_twin3','--no-browser','--no-workbench','--host','127.0.0.1',
          '--web-host','127.0.0.1','--page-port',str(pageport),'--port',str(port),'--link-port',str(port+1253)]
    with logfile.open('wb') as out:
        server=subprocess.Popen(args,cwd=RUNTIME/'EDMORE/vendor/talos-twin',stdout=out,stderr=subprocess.STDOUT,
                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    def ready(message):
        start=time.monotonic()
        while time.monotonic()-start<95 and server.poll() is None:
            if message in logfile.read_text(encoding='utf8',errors='replace'):return
            time.sleep(.2)
        raise RuntimeError('Twin startup failed. See server.log.')
    try:
        ready('Twin page: http')
        with sync_playwright() as pw:
            options=dict(headless=record,args=['--lang=en-US','--disable-background-timer-throttling',
                '--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows','--disable-features=Translate'])
            if not record:options.update(channel='msedge')
            browser=pw.chromium.launch(**options)
            try:
                page=browser.new_page(locale='en-US',**({'viewport':{'width':1260,'height':880}} if record else {'no_viewport':True}))
                if not record:
                    cdp=page.context.new_cdp_session(page)
                    wid=cdp.send('Browser.getWindowForTarget')['windowId']
                    cdp.send('Browser.setWindowBounds',dict(windowId=wid,bounds=geometry(f'AutoZoneAxis - {material} - English')))
                page.route('https://**/*',lambda route:route.abort())
                query=urlencode(dict(skin='jeol',layoutmenu=0,title=f'TEM twin | {material}'))
                page.goto(f'http://127.0.0.1:{pageport}/?{query}',wait_until='domcontentloaded')
                page.wait_for_selector('html.skin-jeol #uxCol.v-jeol')
                page.wait_for_selector('.lv-row #screen')
                if (HERE/'guide.js').is_file():
                    page.evaluate((HERE/'guide.js').read_text(encoding='utf8'),dict(steps=TABS,sample=label))
                ready('Twin ready at')
                yield page
            finally:browser.close()
    finally:
        if server.poll() is None:
            with contextlib.suppress(psutil.NoSuchProcess):
                children=psutil.Process(server.pid).children(recursive=True)
                for proc in reversed(children):
                    with contextlib.suppress(psutil.NoSuchProcess):proc.terminate()
                # On Windows the venv launcher can exit before the worker releases server.log.
                if children:psutil.wait_procs(children,timeout=10)
            if server.poll() is None:server.terminate()
            server.wait(timeout=20)

class Guide(Narration):
    def __init__(self,page,folder,record,specimen='au'):
        self.page,self.folder,self.record=page,folder,record
        self.sample,self.label,self.material,_=SPECIMENS[specimen]
        self.init_trace()
        self.started=time.monotonic()
        self.keys=[]
        self.paused=self.fast=self.continuous=False
        self.waited=0
        self.sequence=0
        self.frames=folder/'frames'
        self.frames.mkdir()
        self.logfile=(folder/'terminal.log').open('w',encoding='utf8')
        self.page.expose_function('experimentKey',self.keys.append)
        self.ui=self.page.evaluate("typeof window.showExperimentFrame === 'function'")
    def log(self,text):
        print(text,file=sys.__stdout__,flush=True)
        print(text,file=self.logfile,flush=True)
    def status(self,text):
        if self.ui:self.page.evaluate('t=>window.experimentStatus(t)',text)
    def busy(self,text):
        self.status('Computing image')
        self.log('  '+text)
    def controls(self):
        if sys.stdin.isatty() and sys.platform=='win32':
            import msvcrt
            while msvcrt.kbhit():self.keys.append(msvcrt.getwch().lower())
        for key in self.keys:
            if key==' ':
                self.paused=not self.paused
                self.log('  Paused. Press Space to resume.' if self.paused else '  Resuming.')
            elif key=='d':
                self.continuous=not self.continuous
                self.log('  Continuous diffraction '+('on.' if self.continuous else 'off.'))
            elif key=='f':
                self.fast=not self.fast
                self.log('  Five-second holds '+('off.' if self.fast else 'on.'))
        if self.keys and self.ui:
            self.page.evaluate('s=>window.experimentControls(s)',dict(paused=self.paused,continuous=self.continuous,fast=self.fast))
        self.keys.clear()
    def hold(self,scan):
        if self.record:return
        start=last=time.monotonic()
        remaining=5.
        previous=None
        while True:
            now=time.monotonic()
            if not self.paused:remaining-=now-last
            last=now
            self.controls()
            if self.paused:msg='Paused | Space to resume'
            elif self.fast or (scan and self.continuous) or remaining<=0:break
            else:msg=f'Next in {math.ceil(remaining)} s | Space to pause'
            if msg!=previous:
                self.status(msg)
                previous=msg
            self.page.wait_for_timeout(60)
        self.waited+=time.monotonic()-start
        self.status('Running | Space to pause')
    def say(self,action,why,image=None,label='',extra='',*,scan=False,diff=False):
        self.sequence+=1
        n=self.sequence
        self.log(f'\n  {n:03d}  ACTION      {action}\n       MOTIVATION  {why}'+(f'\n       DATA        {extra}' if extra else ''))
        item=dict(n=n,step=self.step,title=STAGES[self.step-1],action=action,why=why,
                  extra=extra,frame=None,label=label,elapsed=round(time.monotonic()-self.started,2),
                  scan=scan,detector='Screen down' if self.screen else 'Screen up' if self.screen is not None else 'Starting',
                  imaging='Diffraction' if self.diff else 'Imaging',mag=self.mag,cl=self.cl)
        src=''
        if image is not None:
            raw=preview(image,diff)
            item['frame']=f'frames/acq-{n:03}.png'
            (self.folder/item['frame']).write_bytes(raw)
            src='data:image/png;base64,'+base64.b64encode(raw).decode('ascii')
        if self.ui:self.page.evaluate('d=>window.showExperimentFrame(d)',dict(item,src=src,text=action,progress=self.step))
        screen=self.page.evaluate("""async () => {
          await new Promise(resolve=>{setTimeout(resolve,220);requestAnimationFrame(()=>requestAnimationFrame(resolve))})
          const c=document.querySelector('#screen')
          const z=document.createElement('canvas');z.width=z.height=384
          z.getContext('2d').drawImage(c,0,0,384,384)
          return z.toDataURL('image/jpeg',0.82).split(',')[1]
        }""")
        item['screen']=f'frames/twin-{n:03}.jpg'
        (self.folder/item['screen']).write_bytes(base64.b64decode(screen))
        with (self.folder/'timeline.jsonl').open('a',encoding='utf8') as fp:print(json.dumps(item),file=fp)
        if n in (2,9) or (self.record and n in (40,80,125)):
            self.page.screenshot(path=str(self.folder/f'ui-{n}.png'))
        self.hold(scan or (self.step in (5,6) and action.startswith('Tilt to ')))

def experiment(g,seed,port,beta_z=0.):
    out=g.folder/g.sample
    out.mkdir()
    g.phase(1)
    client=za.connect(host='127.0.0.1',port=port)
    m=Monitor(client,g)
    try:
        g.say('Connect to the local Titan 300 Twin.',f'Run the {g.material} experiment on a dedicated simulator.')
        za.prepare(m,g.sample,seed,**({'beta_z_um':beta_z} if beta_z else {}))
        start=time.perf_counter()
        waiting=g.waited
        token=observer.set(g)
        try:
            result=run(m,g.sample,out)
        finally:observer.reset(token)
        duration=time.perf_counter()-start
        held=g.waited-waiting
        g.phase(9)
        g.say('Hand the final state to the challenge evaluator.',
              'Measure the result independently of the controller.')
        score=za.score_sample(m,g.sample,result,duration)
        (out/'score.json').write_text(json.dumps(score,indent=2,default=float))
        z=1000*json.loads(client.service.autoscript.server.configuration.get_value('twin.metrics'))['eucentricZ_um']
        angle=score['misorientation_mrad']
        offset=score['centre_offset_fraction']
        g.say('Compare residual height and defocus errors.','Distinguish stage height from objective focus.',
              extra=f"Height {z:+.2f} nm | defocus {score['defocus_error_nm']:+.1f} nm")
        geom=('No eligible crystal in the check frame.' if angle is None or offset is None else
              f'Optical error {angle:.5f} mrad | centre offset {offset:.2%}')
        g.say('Check crystal orientation and centring.','Verify alignment to the optical axis and the 25% centring limit.',
              extra=geom)
        g.say('Review the BM-Ceta exposure log.','Check for saturation and detector damage flags.',
              extra=f"Overexposed {score['overexposed_frames']} | damage risk {score['damage_risk_frames']}")
        g.say(f"Calculate the {g.material} score: {100*score['score']:.2f}/100.",
              'Combine alignment, focus, centring, camera checks and elapsed time.',
              np.load(out/'hrtem.npy'),'BM-Ceta | saved HRTEM',
              f"Controller {duration:.1f} s | includes {held:.1f} s of demo holds")
        g.log('  Finished. The detector array and the evaluator check are separate images.')
    finally:
        client.disconnect()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--specimen',choices=SPECIMENS,default='au')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--beta-z',type=float,default=0.,help='Beta axis height above alpha in micrometres.')
    parser.add_argument('--port',type=int,default=24730)
    parser.add_argument('--record',action='store_true')
    a=parser.parse_args()
    sample,label,material,default_seed=SPECIMENS[a.specimen]
    if a.seed is None:a.seed=default_seed
    if not math.isfinite(a.beta_z):parser.error('Beta height must be finite.')
    if sample not in za.SAMPLES:parser.error(f'Specimen {sample} missing from this Twin.')
    if a.beta_z:
        import inspect
        if 'beta_z_um' not in inspect.signature(za.prepare).parameters:
            parser.error('Set AUTOZONE_TWIN_ROOT to the directory containing both beta-aware repositories.')
    port=available(a.port)
    folder=HERE.parent/'outputs'/datetime.now().strftime(material+'-English-'+('record-' if a.record else 'live-')+'%Y%m%d-%H%M%S')
    folder.mkdir(parents=True)
    snapshot(folder)
    if not a.record and sys.platform=='win32':
        ctypes.windll.kernel32.SetConsoleTitleW(f'AutoZoneAxis - {material} - English')
    print('  AutoZoneAxis   /   '+label+'   /   '+VERSION)
    print(f'  Twin setup   |   beta axis {a.beta_z:+g} um above alpha   |   automatic resolution')
    print(f'  Titan 300   |   JEOL-style interface   |   seed {a.seed}')
    if not a.record:
        print('  Each action holds for 5 seconds. Space pauses or resumes.')
        print('  D toggles continuous diffraction. F toggles all holds.')
        print('  During exposure, controls take effect at the next checkpoint.')
        print('  Time and specimen drift continue in live mode. Ctrl+C stops the run.')
    print('  Starting a dedicated local Twin on port',port,flush=True)
    print('  Files:',folder,flush=True)
    (folder/'run.json').write_text(json.dumps(dict(seed=a.seed,port=port,record=a.record,stages=STAGES,
                 tabs=TABS,version=VERSION,sample=sample,label=label,material=material,
                 beta_z_um=a.beta_z,interval_s=5),indent=2))
    (HERE/('record-path.txt' if a.record else 'live-path.txt')).write_text(str(folder),encoding='utf8')
    try:
        with twin(folder,port,a.record,a.specimen) as page:
            g=Guide(page,folder,a.record,a.specimen)
            try:
                with (folder/'solver.log').open('w',encoding='utf8') as raw,contextlib.redirect_stdout(raw):
                    experiment(g,a.seed,port,a.beta_z)
                if (HERE/'replay.py').exists():
                    from replay import build
                    g.log('  Replay: '+str(build(folder)))
                if not a.record:
                    g.status('Complete | Enter in the terminal to close')
                    g.log('  Press Enter in this terminal to close the Twin.')
                    import msvcrt
                    while not page.is_closed():
                        if msvcrt.kbhit() and msvcrt.getwch()=='\r':break
                        page.wait_for_timeout(300)
            finally:g.logfile.close()
    except KeyboardInterrupt:
        print('  Demo stopped.')
    except Exception:
        (folder/'error.log').write_text(traceback.format_exc(),encoding='utf8')
        print('  Demo interrupted. Details in',folder/'error.log')
        raise

if __name__=='__main__':main()
