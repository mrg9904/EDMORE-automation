"""Use two magnifications before replacing an apparent small target."""
import cv2
import numpy as np
import pytest

from particle_search import Particle
from shapes import expanded_square


def field(px,angle,*,square=True,offset=28.,side=61.):
    image=np.ones((512,512),np.float32)
    if square:
        centre=(255.5,255.5+offset/px)
        pts=cv2.boxPoints((centre,(side/px,side/px),angle))
        cv2.polylines(image,[np.int32(pts)],True,.475,max(2,int(round(2./px))))
    cv2.line(image,(70,195),(420,306),.35,4)
    return image


@pytest.mark.parametrize('angle',[0.,15.,-25.,32.,48.])
def test_a_support_crossing_is_checked_at_two_scales(angle):
    p=Particle(255.5,255.5,11.,17.)
    q=expanded_square(field(1.25,angle),1.25,p,field(.61,angle),.61,p)
    np.testing.assert_allclose(q.xy,[255.5,255.5+28./.61],atol=2.)
    assert q.diameter_nm==pytest.approx(61.,abs=6.)


@pytest.mark.parametrize('issue',[
    'missing','blank','no_zoom','size','angle','position','outside','already_large'])
def test_cannot_replace_a_target_without_agreement(issue):
    p=Particle(255.5,255.5,11.,17.)
    first=field(1.25,32.)
    last=field(.61,32.)
    scale=1.25
    if issue=='missing':
        first=field(1.25,32.,square=False)
    elif issue=='blank':
        last[:]=0
    elif issue=='no_zoom':
        first,scale=last,.61
    elif issue=='size':
        first=field(1.25,32.,side=76.)
    elif issue=='angle':
        first=field(1.25,-25.)
    elif issue=='position':
        first=field(1.25,32.,offset=10.)
    elif issue=='outside':
        first,last=[field(px,32.,offset=45.) for px in (1.25,.61)]
    elif issue=='already_large':
        p.diameter_nm=32.
    assert expanded_square(first,scale,p,last,.61,p) is None
