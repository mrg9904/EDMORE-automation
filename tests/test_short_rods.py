"""A rod cap in a mixed powder can resemble an isolated sphere."""
import cv2
import numpy as np
import pytest

from particle_search import Particle
from shapes import short_rod


def field(mid, dims, angle, size=384):
    image=np.full((size,size),1000.,np.float32)
    corners=cv2.boxPoints((tuple(mid),dims,angle))
    cv2.fillConvexPoly(image,np.int32(np.rint(corners)),500.)
    return image


@pytest.mark.parametrize('angle',[-87.,-26.,0.,33.,89.,123.])
@pytest.mark.parametrize('side',[-1.,1.])
def test_rod_cap_to_whole_particle(angle,side):
    mid=np.array([180.,210.])
    image=field(mid,(88,16),angle)
    image+=np.random.default_rng(83).normal(0,24,image.shape)
    axis=np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle))])
    target=Particle(*(mid+side*39*axis),6.,17.)
    whole=short_rod(image,.6,target)
    assert whole is not None
    assert np.linalg.norm(whole.xy-mid)<1.0
    assert 18.<whole.diameter_nm<28.


@pytest.mark.parametrize('dims',[(35,25),(120,9),(20,6),(68,68)])
def test_compact_and_long_objects_keep_their_own_geometry(dims):
    image=field([180.,210.],dims,36.)
    assert short_rod(image,.6,Particle(180.,210.,9.,23.)) is None


def test_other_object_outside_closed_contour_is_not_replaced():
    a=field([180.,210.],(90,19),11.)
    cv2.circle(a,(228,236),7,440,-1)
    assert short_rod(a,.6,Particle(228.,236.,8.,20.)) is None


def test_partial_rod_has_no_trusted_centre():
    a=field([352.,210.],(90,19),11.)
    assert short_rod(a,.6,Particle(315.,201.,8.,20.)) is None


def test_hidden_continuation_blocks_secondary_short_segment():
    a=field([180.,210.],(90,19),0.)
    a[202:219,231:278]=800.
    assert short_rod(a,.6,Particle(140.,210.,7.,25.)) is None


def test_dark_image_cannot_confirm_a_rod():
    assert short_rod(np.zeros((512,512)),.6,Particle(200.,209.,7.,18.)) is None
