import ast
from pathlib import Path

import cv2
import numpy as np
import pytest

from eucentric import ALPHA_DIRECTION, measure
from microscope import plan
from orientation import rot, angles, follow_beam, lattice, index, intersections, reflections
from shapes import needles, tubes, prisms


@pytest.mark.parametrize('ab', [[.1, -.13], [-.4, .25], [1., -.45]])
def test_beam_following_uses_correct_stage_order(ab):
    pole = rot(*ab)[2]
    np.testing.assert_allclose(angles(pole), ab, atol=1e-12)
    for tilt in [[0., 0.], [1.2, -2.], [-4., 1.]]:
        corrected = follow_beam(ab, tilt)
        beam = np.r_[np.array(tilt)*.001, 1.]
        np.testing.assert_allclose(rot(*corrected) @ pole, beam/np.linalg.norm(beam), atol=1e-12)


@pytest.mark.parametrize('mat', ['Ag', 'Au', 'MgO', 'Fe2O3', 'ZnO', 'graphite'])
def test_reciprocal_indexing(mat):
    expected = np.array([.015, -.024])
    _, g = lattice(mat)
    v = g @ rot(*expected)
    # Distinct incident reciprocal vectors, with both off-plane and in-plane spots.
    v = v[(v[:,0] > .1) & (abs(v[:,2]) < 7)]
    rng = np.random.default_rng(15)
    rng.shuffle(v)
    v = v[:32]
    weight = np.linspace(100., 30., len(v))
    data = np.column_stack([v + rng.normal(0, .0001, v.shape), weight])
    result, chosen, uvw, rotation = index(data, mat)
    assert len(chosen) >= 5 and np.max(abs(uvw)) <= 3
    assert np.linalg.det(rotation) == pytest.approx(1.)
    np.testing.assert_allclose(result, expected, atol=.0002)


def test_missing_reflections_fail_closed():
    with pytest.raises(ValueError):
        index(np.zeros((0, 4)), 'MgO')
    with pytest.raises(ValueError):
        intersections(np.array([[1., 0., 0., 20.], [2., 0., 0., 50.]]))
    assert reflections(np.empty((0,7))).shape == (0,4)


@pytest.mark.parametrize('fault',[None,'same_frame','same_sign','weak','off_plane','oblique'])
def test_subdominant_friedel_mate_needs_independent_geometric_agreement(fault):
    rows=np.array([[15.,6.,-1.95,36000.,4.,15.,6.],
                   [15.,6.,-2.02,7800.,8.,-15.,-6.]])
    if fault=='same_frame':
        rows[1,4]=4.
    if fault=='same_sign':
        rows[1,5:]*=-1
    if fault=='weak':
        rows[1,3]=2000.
    if fault=='off_plane':
        rows[1,2]=(-2.07)
    if fault=='oblique':
        rows[1,6]=-1.
    assert not len(reflections(rows))
    vectors=reflections(rows,recover_pairs=True)
    assert len(vectors)==int(fault is None)
    if fault is None:
        assert -2.02<vectors[0,2]<-1.95 and vectors[0,3]==36000.


@pytest.mark.parametrize('sign', [-1, 1])
def test_diagonal_walk_cancels_particle_elevation(sign):
    rng = np.random.default_rng(14)
    a = cv2.GaussianBlur(rng.normal(0, 30, (512,512)).astype('float32'), (0,0), 1.)
    height, elevation, px, angle = 85., 18., 2.52, .09
    beta = np.array([-ALPHA_DIRECTION[1], ALPHA_DIRECTION[0]])
    shift = ((height-elevation)*ALPHA_DIRECTION + sign*(height+elevation)*beta)*2*np.sin(angle)/px
    b = cv2.warpAffine(a, np.float32([[1,0,shift[0]], [0,1,shift[1]]]), a.shape)
    est = measure(a, b, px, -angle, angle, -angle*sign, angle*sign)
    assert est['height_nm'] == pytest.approx(height, abs=1.3)


def test_shape_detection_rejects_blank_fields():
    s = np.ones((512,512), 'float32')
    for func in (needles, tubes, prisms):
        assert list(func(s,3.33)) == []
    cv2.rectangle(s,(120,230),(380,237),.5,-1)
    found = list(needles(s,3.33))
    assert len(found)==1
    np.testing.assert_allclose(found[0].xy, [250,233.5], atol=.1)


def test_hrtem_exposure_obeys_photon_budget():
    bright = np.full((512,512), 60.)
    p = plan(bright, 1e-9, .05, max_exposure=8)
    assert p['upper_rate'] * p['exposure_s'] / p['frames'] <= 1000.01
    with pytest.raises(ValueError):
        plan(bright, 1e-5, .05, max_exposure=8)


def test_submission_modules_separated_from_evaluation():
    root = Path(__file__).resolve().parents[1]
    for source in root.glob("*.py"):
        tree = ast.parse(source.read_bytes(), filename=source.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith(('mlm3','tem_twin3','trials','evaluate_zone'))
            if isinstance(node, ast.Import):
                assert not any(n.name.startswith(('mlm3','tem_twin3','trials','evaluate_zone')) for n in node.names)
            if isinstance(node, ast.Attribute):
                assert node.attr not in ('configuration','get_value','service','truth','mtruth')



def test_weak_but_unique_registration_and_noise():
    rng=np.random.default_rng(478)
    pattern=rng.standard_normal((512,512)).astype('float32')
    image1=pattern+rng.normal(0,3.8,pattern.shape).astype('float32')
    image2=cv2.warpAffine(pattern,np.float32([[1,0,21],[0,1,17]]),pattern.shape)
    image2+=rng.normal(0,3.8,pattern.shape).astype('float32')
    a=np.deg2rad(5)
    measured=measure(image1,image2,2.523,-a,a,-a,a)
    assert .035 < measured['correlation'] < .22
    np.testing.assert_allclose(measured['shift_px'], [21,17], atol=.4)
    with pytest.raises(ValueError,match='registration'):
        measure(image1,rng.normal(0,1,pattern.shape),2.523,-a,a,-a,a)



@pytest.mark.parametrize('n,px', [(512,.61),(1024,3.33)])
def test_final_tracking_physical_coordinates(n, px):
    from targets import register_final, matrix
    rng=np.random.default_rng(19)
    a=rng.normal(0,2,(n,n)).astype('float32')
    b=cv2.warpAffine(a,np.float32([[1,0,13],[0,1,-21]]),(n,n))
    offset=np.array([-4.,8.])
    v,score=register_final(a,b,px,84.,offset)
    assert score>.95
    np.testing.assert_allclose(v,offset+matrix(84.)@[13*px,21*px],atol=.1)
    assert register_final(a,np.zeros_like(b),px,84.,offset)[0] is None



@pytest.mark.parametrize('material', ['MgO','Au','ZnO'])
def test_powder_phase_selection(material):
    from orientation import index_mixture
    goal=np.array([.04,.02])
    _,g=lattice(material)
    v=g@rot(*goal)
    v=v[(v[:,0]>.1)&(np.abs(v[:,2])<5)]
    phase,ab,*_=index_mixture(np.column_stack([v,np.full(len(v),1e4)]))
    assert phase==material
    np.testing.assert_allclose(ab,goal,atol=.0001)



def test_stationary_illumination_edge_is_not_the_target():
    from targets import survey_texture
    a=np.ones((512,512),'float32')
    cv2.line(a,(177,180),(204,374),.62,4)
    b=cv2.warpAffine(a,np.float32([[1,0,65],[0,1,-34]]),a.shape,borderValue=1)
    a[:,:85]=0
    b[:,:85]=0
    tpl=survey_texture(a)[120:420,40:340]
    _,score,_,xy=cv2.minMaxLoc(cv2.matchTemplate(survey_texture(b),tpl,cv2.TM_CCOEFF_NORMED))
    assert score>.95
    assert xy==(105,86)
