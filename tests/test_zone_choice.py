"""Test which pole is chosen separately from final angular precision."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from orientation import lattice, nearest, rot


def on_axis(cell, uvw):
    vector = np.asarray(uvw) @ cell
    z = vector / np.linalg.norm(vector)
    x = np.cross([1., 0., 0.], z)
    x /= np.linalg.norm(x)
    return np.stack((x, np.cross(z, x), z))


@pytest.mark.parametrize("material", ["Fe2O3", "ZnO", "graphite", "hBN"])
def test_low_order_zone_unchanged_by_three_equivalent_indexings(material):
    cell, _ = lattice(material)
    rng = np.random.default_rng(423520)
    for crystal in Rotation.random(32, random_state=rng).as_matrix():
        start = np.deg2rad([0., rng.uniform(-4., 4.)])
        chosen, _ = nearest(crystal, cell, start)
        for angle in (0., 120., 240.):
            basis = Rotation.from_euler("z", angle, degrees=True).as_matrix()
            pole, uvw = nearest(crystal @ basis, cell, start)
            np.testing.assert_allclose(pole, chosen, atol=1.e-12)
            assert np.max(np.abs(uvw)) <= 3
            assert np.all(np.abs(np.rad2deg(pole)) <= [69., 29.])
            # Recover the index geometrically, without using the selection mask.
            direction = rot(*chosen)[2] @ crystal @ basis @ np.linalg.inv(cell)
            direction *= np.sign(direction @ uvw)
            np.testing.assert_allclose(direction/np.linalg.norm(direction),
                                       uvw/np.linalg.norm(uvw), atol=1.e-12)


def test_equivalent_hexagonal_bases_can_cross_the_index_limit():
    cell, _ = lattice("Fe2O3")
    # An exactly aligned pole is allowed in only one of three representations.
    rotation = on_axis(cell, [-1, 3, -1])
    beam = np.array([0., 0., 1.])
    equivalent = Rotation.from_euler("z", [[0.], [120.], [240.]], degrees=True)
    for basis, label in zip(equivalent.as_matrix(),
                            ([-1, 3, -1], [4, 1, -1], [-3, -4, -1])):
        direction = rotation @ basis @ (label @ cell)
        np.testing.assert_allclose(direction/np.linalg.norm(direction), beam, atol=1.e-12)
    pole, _ = nearest(rotation, cell, [0., 0.])
    assert np.linalg.norm(pole) > .01


@pytest.mark.parametrize("material", ["MgO", "Ag", "Au"])
def test_cubic_axes_retain_the_full_index_box(material):
    cell, _ = lattice(material)
    rotation = on_axis(cell, [-1, 3, -1])
    pole, uvw = nearest(rotation, cell, [0., 0.])
    np.testing.assert_allclose(pole, 0., atol=1.e-12)
    np.testing.assert_array_equal(np.abs(uvw), [1, 3, 1])
