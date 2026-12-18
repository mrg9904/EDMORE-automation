"""Post-run tracking display uses only recorded images and stage data."""
import json

import numpy as np

from experiments.review_tracking import steps, target_fraction


def test_detector_axes_include_rotation_foreshortening_and_shear():
    position=np.array([100.,-24.])
    a,b=np.radians([43.,24.])
    r=np.radians(83.7769)
    u=np.cos(b)*position[0]+np.sin(a)*np.sin(b)*position[1]
    v=np.cos(a)*position[1]
    expected=[u*np.cos(r)+v*np.sin(r),u*np.sin(r)-v*np.cos(r)]
    projected=target_fraction(position,[43.,24.],2140.22)
    np.testing.assert_allclose(np.subtract(projected,.5)*2140.22,expected)
    np.testing.assert_allclose(target_fraction([0.,0.],[12.,-4.],1291.84),[.5,.5])
    assert target_fraction([3100.,0.],[0.,0.],3409.3) is None
    assert target_fraction(position,[0.,0.],1234.) is None


def test_correction_and_retry_use_the_right_images(tmp_path):
    log=[]
    def frame(i,angle,measured):
        np.save(tmp_path/f'{i}.npy',np.zeros((32,32)))
        log.append(dict(event="image",file=f'{i}.npy',ab_deg=[2.,angle],px_nm=2140.22/32))
        if measured is not None:
            log.append(dict(event='registered',residual_nm=[measured,1.]))
    frame(1,0.,None)
    frame(2,.18,30.)
    log.append(dict(event='xy',readback_nm=[36.,0.]))
    frame(3,.18,1.)
    log.append(dict(event='centred',ab_deg=[2.,.18],residual_nm=[4.,0.],step_deg=.18))
    frame(4,.65,None)
    log.append(dict(event='rollback'))
    frame(5,.18,2.)
    frame(6,.35,10.)
    log.append(dict(event='centred',ab_deg=[2.,.35],residual_nm=[13.,0.],step_deg=.17))
    (tmp_path/'travel.json').write_text(json.dumps(log))
    one,two=steps(tmp_path)
    assert one['files']==['1.npy','2.npy','3.npy']
    assert two['files']==['5.npy','6.npy','6.npy']
    assert one['moves']==[[36.,0.]] and two['moves']==[]
    np.testing.assert_allclose(one['markers'][0],target_fraction([3.,-1.],[2.,0.],2140.22))
    np.testing.assert_allclose(one['markers'][1],target_fraction([33.,0.],[2.,.18],2140.22))
    np.testing.assert_allclose(one['markers'][2],target_fraction([4.,0.],[2.,.18],2140.22))
    np.testing.assert_allclose(two['markers'][0],target_fraction([5.,0.],[2.,.18],2140.22))
    np.testing.assert_allclose(two['markers'][1],two['markers'][2])
