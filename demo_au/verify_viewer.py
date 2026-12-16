"""Offline playback and the same English controls used by the visible demo."""
import re,sys,tempfile,json,time
from pathlib import Path
from playwright.sync_api import sync_playwright
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import launch
folder=Path((here/'record-path.txt').read_text())
timeline=[json.loads(line) for line in (folder/'timeline.jsonl').read_text().splitlines()]
assert not re.search(r'[\u4e00-\u9fff]', (folder/'terminal.log').read_text('utf8'))
assert all(t['n']==i+1 and t['why'] and t['action'] for i,t in enumerate(timeline))
assert [t['step'] for t in timeline]==sorted(t['step'] for t in timeline)
zones=json.loads((folder/launch.SAMPLE/'zones.json').read_text())
assert sum(t['action'].startswith('Record diffraction frame') for t in timeline)==zones['frames']
assert len({t['step'] for t in timeline})==9
def check_en(page):
    assert page.evaluate("document.documentElement.lang")=='en'
    assert not re.search(r'[\u4e00-\u9fff]',page.locator('body').inner_text())
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True)
    page=browser.new_page(locale='en-US',viewport={'width':1380,'height':875})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto((folder/'index.html').as_uri())
    page.wait_for_selector('#chapters button')
    check_en(page)
    assert page.locator('#purpose b').inner_text()=='MOTIVATION'
    page.keyboard.press('Space')
    assert page.locator('#timer').inner_text()=='Paused'
    page.wait_for_timeout(5200)
    assert page.locator('#seek').input_value()=='0'
    page.keyboard.press('Space')
    page.wait_for_function('document.querySelector("#seek").value==="1"',timeout=6500)
    page.keyboard.press('Space')
    page.keyboard.press('ArrowRight')
    assert page.locator('#seek').input_value()=='2'
    for j in range(9):
        page.locator('#chapters button').nth(j).click()
        assert page.locator('#no').inner_text()==f'STAGE {j+1} / 9'
    page.click('#final')
    page.wait_for_function('document.querySelector("#image").naturalWidth===1024')
    page.click('#image')
    assert page.locator('#zoom').is_visible()
    page.keyboard.press('Escape')
    page.click('#panel')
    assert page.locator('#zoom').is_visible()
    page.keyboard.press('Escape')
    page.evaluate('move(156)')
    page.wait_for_timeout(250)
    page.screenshot(path=str(folder/'replay-check.png'))
    for w,h in [(1420,880),(1024,750),(390,810)]:
        page.set_viewport_size(dict(width=w,height=h))
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1'),w
    assert not errors,errors
    print('Replay language, controls, timing and frames OK',flush=True)
    browser.close()
out=folder/'ui-test'
out.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=out) as d:
    tmp=Path(d)
    with launch.twin(tmp,launch.available(25300),True) as page:
        check_en(page)
        g=launch.Guide(page,tmp,False)
        try:
            g.phase(1)
            page.evaluate("""() => {
                setTimeout(()=>document.querySelector('[data-key=" "]').click(),800)
                setTimeout(()=>window.dispatchEvent(new KeyboardEvent('keydown',{code:'Space',key:' '})),2100)
            }""")
            start=time.monotonic()
            g.say('Test the screen controls.','Confirm the paused countdown resumes correctly.')
            dt=time.monotonic()-start
            assert page.locator('#watch .lines b').nth(1).inner_text().upper()=='MOTIVATION'
            assert 'MOTIVATION  Confirm' in (tmp/'terminal.log').read_text('utf8')
            print('Live hold seconds',dt,flush=True)
            assert 6.0<dt<8 and not g.paused
            page.keyboard.press('f')
            g.say('Check the shortcut.','Test skipped holds.')
            assert g.fast
            page.keyboard.press('f')
            page.keyboard.press('d')
            g.say('Check scan controls.','Test the diffraction shortcut.',scan=True)
            assert g.continuous and not g.fast
            check_en(page)
            for w,h in [(1260,880),(980,700),(900,650)]:
                page.set_viewport_size(dict(width=w,height=h))
                page.evaluate('d=>showExperimentFrame(d)',timeline[156])
                page.evaluate('()=>experimentStatus("Next in 5 s | Space to pause")')
                page.wait_for_timeout(180)
                dims=page.evaluate('''()=>{let q=s=>document.querySelector(s).getBoundingClientRect()
                return [document.documentElement.scrollWidth,q('#watch').bottom,q('#stages').bottom,q('#capture').width]}''')
                print('Live UI bounds',w,h,dims)
                assert dims[0]<=w+1 and dims[2]<=h and dims[3]>200
                if w==980:page.screenshot(path=str(folder/'live-small.png'))
        finally:g.logfile.close()
print('Live control tests complete')
