import numpy as np
import pytest

from orientation import rot, follow_beam
from zones_refine import (R200, UnreliableZone, double_tilt, laue_center, read_center,
                          refine, refinement_length, check_orders, bracket_laue)
from zones_solution import run


def test_through_origin_circle_and_rank_check():
    t = np.linspace(0,2*np.pi,30,endpoint=False)
    center = np.array([5.7,-2.8])
    q = center + np.linalg.norm(center)*np.column_stack((np.cos(t),np.sin(t)))
    np.testing.assert_allclose(laue_center(q,np.arange(1,31)),center,atol=1e-12)
    with pytest.raises(UnreliableZone):
        laue_center([[1,1],[2,2],[3,3]],[1,1,1])


def test_solve_indexed_zone_with_tilted_beam():
    expected = np.array([.048,-.068])
    tilt = np.array([-3.,1.])
    center = np.array([.9,-1.2])
    ab = follow_beam(expected,tilt+center)
    g=rot(*ab)@rot(*expected).T
    pair=np.eye(3)[:2]
    target=np.array([0.,0.,1.])
    result=double_tilt(ab,tilt,center,(pair@g.T)[:,:2],pair,target)
    np.testing.assert_allclose(result,expected,atol=1e-10)


def test_cubic_zone_transfer_113_to_001():
    # Two indexed planes with cross product [113].
    hkl=np.array([[1.,-1.,0.],[2.,1.,-1.]])
    axis=np.array([1.,1.,3.])/np.sqrt(11.)
    frame=np.stack([hkl[0]/np.sqrt(2.),np.cross(axis,hkl[0])/np.sqrt(2.),axis])
    ab=np.deg2rad([-16.,2.])
    q=(hkl@frame.T)[:,:2]
    goal=double_tilt(ab,np.zeros(2),np.zeros(2),q,hkl,[0,0,1])
    np.testing.assert_allclose(rot(*goal)@rot(*ab).T@frame[:,2],[0,0,1],atol=1e-12)


def test_camera_length_shortens_before_spot_clips():
    available=[.19,.235,.295,.38]
    assert refinement_length(np.array([4.82,-1.44]),np.array([3.59,-2.68]),available)==.235
    assert refinement_length(np.array([-2.33,3.39]),np.array([-3.24,2.37]),available)==.295
    with pytest.raises(UnreliableZone):
        refinement_length(np.array([12.,12.]),np.zeros(2),available)


def test_deficient_ring_is_rejected():
    p=np.array([[R200,0,1000],[-R200,0,2000],[0,R200,2000]])
    with pytest.raises(UnreliableZone):
        read_center(p)


def test_closed_loop_tracks_local_response_and_reacquires(monkeypatch):
    truth=np.deg2rad([3.4,.1])
    initial=truth+[.001,-.001]
    tau=np.array([-2.,1.8])
    monkeypatch.setattr('zones_refine.estimate', lambda views,tau:initial)
    log=dict(frames=0,pairs=[],centers=[])
    def measure(ab,kind):
        log['frames']+=1
        g=rot(*ab)@rot(*truth)[2]
        c=(1000*g[:2]/g[2]-tau)*[.7,1.4] if kind!='survey' else np.zeros(2)
        q=R200*np.array([[1,0],[-1,0],[0,1],[0,-1]])
        intensity=1+2*q@c/R200**2
        return ab,np.column_stack((q,1e4*intensity))
    result=refine(measure,tau,log)
    assert log['frames']==10
    assert log['centers'][-1]['kind']=='verify'
    np.testing.assert_allclose(result,truth,atol=2e-6)


def test_all_samples_attempt_adaptive_indexing(monkeypatch):
    monkeypatch.setattr('zones_solution.align',lambda *args,**kwargs:kwargs['short_method'])
    from adaptive_zones import acquire_adaptive
    from tracked_zones import acquire_tracked
    SAMPLES = (
        'Au_on_holey_carbon',
        'MgO_cubes_on_lacey',
        'MgO_small_cubes',
        'FeOx_core_shell',
        'nanotubes_on_lacey',
        'needles_on_holey',
        'Ag_nanoprisms',
        'MgO_Au_ZnO_powder',
    )
    for sample in SAMPLES:
        policy=run(None,sample,None)
        assert policy.func is acquire_tracked and policy.keywords['sample']==sample
        assert run(None,sample,None,tracked=False).func is acquire_adaptive


def test_rejects_false_balance_of_inner_shell():
    q = R200*np.array([[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,-1]])
    p = np.column_stack((q,[100,100,100,100,30,10]))
    np.testing.assert_allclose(read_center(p)[0],0,atol=1e-12)
    with pytest.raises(UnreliableZone,match='Higher-order'):
        check_orders(p)
    p[-1,2]=30
    check_orders(p)


def test_opposite_rocking_peaks_determine_signed_offset():
    pole = np.array([.021,-.035])
    tau = np.array([2.,-1.])
    q = R200*np.array([[1,0],[-1,0],[0,1],[0,-1]])
    diagonal = R200*np.array([[1,1],[-1,-1],[1,-1],[-1,1]])
    radius = R200*np.sqrt(2)
    e = np.array([1.3,-2.2])
    def measure(ab,kind):
        v = rot(*ab)@rot(*pole)[2]
        offset = v[:2]*1000/v[2]-tau
        excitation = (diagonal/radius)@(offset+e)-radius/2
        intensity = np.maximum(1.,1000-40*excitation**2)
        return ab,np.column_stack((diagonal,intensity))
    initial = np.column_stack((q,np.ones(4)))
    correction = bracket_laue(measure,pole,tau,initial,{})
    np.testing.assert_allclose(correction,e,atol=1e-6)


def test_recover_cube_touching_thin_support():
    from targets import recover_cube
    frame = np.full((512,512),100.,np.float32)
    frame[235:240,:] = 25
    assert not recover_cube(frame,.23)
    frame[160:260,190:290] = 42
    particle, = recover_cube(frame,.23)
    np.testing.assert_allclose(particle.xy,[239.5,209.5],atol=1)
    assert abs(particle.diameter_nm-23)<1


def test_rejected_survey_keeps_observations_and_restores_stage(monkeypatch,tmp_path):
    import json
    import zones_refine as zones
    positions=[]
    def move(m,target,exact=False):
        positions.append(np.array(target))
        return positions[-1]
    monkeypatch.setattr(zones,'tilt',move)
    monkeypatch.setattr(zones,'length',lambda m,c:c)
    monkeypatch.setattr(zones,'flu',lambda *args:(np.zeros((512,512)),None))
    assert zones.acquire_zone(None,tmp_path,np.zeros(2),np.zeros(2)) is None
    log=json.loads((tmp_path/'zones.json').read_text())
    assert not log['accepted'] and 'survey' in log['reason']
    assert len(list((tmp_path/'zones_probe').glob('*.npy')))==log['frames']==4
    assert not (tmp_path/'series').exists()
    np.testing.assert_allclose(positions[-1],[0,0])


def test_steep_negative_response_after_bracketing(monkeypatch):
    truth=np.array([.032,-.015])
    tau=np.array([.7,-.2])
    monkeypatch.setattr('zones_refine.estimate',lambda views,tau:truth+[.0005,-.0004])
    def bracket(acquire,pole,tau,spots,log):
        v=rot(*follow_beam(pole,tau))@rot(*truth)[2]
        return 1000*v[:2]/v[2]-tau-[.09,-.06]
    monkeypatch.setattr('zones_refine.bracket_laue',bracket)
    log=dict(frames=0,pairs=[],centers=[])
    def measure(ab,kind):
        log['frames']+=1
        v=rot(*ab)@rot(*truth)[2]
        offset=1000*v[:2]/v[2]-tau
        c=-3.2*np.tanh(offset*4.5)
        q=R200*np.array([[1,0],[-1,0],[0,1],[0,-1]])
        intensity=1+2*q@c/R200**2
        return ab,np.column_stack((q,1e4*intensity))
    result=refine(measure,tau,log)
    assert np.trace(log['fine_response'])<0
    assert log['centers'][-1]['kind']=='verify'
    np.testing.assert_allclose(result,truth,atol=3e-5)
