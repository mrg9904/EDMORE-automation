"""A support edge should not determine the final centre of a prism."""
import cv2
import numpy as np
import pytest

from shapes import prism_centre


def outline(angle=0., intensity=.5):
    theta=np.radians(angle+np.arange(3)*120.)
    points=64.+12.5*np.stack([np.cos(theta),np.sin(theta)],axis=1)
    image=np.ones((128,128),np.float32)
    cv2.polylines(image,[np.rint(points).astype('int32')],True,intensity,2)
    return image


@pytest.mark.parametrize('angle',[0.,25.,80.,130.])
def test_closed_outline_refines_a_displaced_template_at_any_rotation(angle):
    image=outline(angle)
    cv2.line(image,(45,81),(102,81),.2,2)
    result=prism_centre(image,3.,np.array([66.,62.]),66.)
    np.testing.assert_allclose(result,[64.,64.],atol=.55)


def test_require_the_same_local_particle_and_multiple_thresholds():
    image=outline()
    centre=np.full(2,64.)
    for bad in [outline(intensity=.93),np.ones_like(image),np.full_like(image,np.nan)]:
        assert prism_centre(bad,3.,centre,66.) is None
    assert prism_centre(image,3.,centre+[14.,0.],66.) is None
    assert prism_centre(image,3.,centre,120.) is None
    assert prism_centre(image,3.,centre-40.,66.) is None
