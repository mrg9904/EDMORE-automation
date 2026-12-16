import numpy as np

from mgo_templates import estimate, R200
from orientation import rot


def test_sparse_templates_reject_missing_or_collinear_spots():
    parallel = np.array([[R200,0,90],[-R200,0,110],[2*R200,0,50]])
    assert estimate([((0,0), np.empty((0,3))), ((.05,0),parallel)], (0,0)) is None


def test_four_view_geometry_with_in_plane_rotation():
    pole = np.deg2rad([-2.55, 3.175])
    tau = np.array([1.5, -2.3])
    xy = R200 * np.array([(h,k) for h in range(-2,3) for k in range(-2,3) if 0<h*h+k*k<=5])
    phi = 1.23
    xy = xy @ np.array([[np.cos(phi), np.sin(phi)], [-np.sin(phi), np.cos(phi)]])
    views = []
    for ab in [[.1,0],[0,.1],[-.1,0],[0,-.1]]:
        g = xy @ (rot(*ab) @ rot(*pole).T)[:,:2].T
        g2 = np.sum(g*g,axis=1)
        excitation = g[:,2]+.001*(g[:,:2]@tau+.5*g2)
        intensity = 1e6/((excitation**2+.04**2)*g2**1.5)
        views.append((ab,np.column_stack((g[:,:2],intensity))))
    np.testing.assert_allclose(estimate(views,tau),pole,atol=1e-6)
