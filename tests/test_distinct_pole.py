"""Physical non-uniqueness is different from a symmetry change of labels."""
import numpy as np
import pytest

from alpha_index import distinct_pole
from orientation import lattice, nearest, rot


COPLANAR = np.array([[2, 2, 0], [1, 3, -1], [-3, -1, -1], [-4, 0, -2]])


def geometry(material, uvw, hkl, roll=0.):
    cell, reciprocal = lattice(material)
    beam = np.asarray(uvw) @ cell
    z = beam / np.linalg.norm(beam)
    x = np.cross([1., 0., 0.], z)
    x /= np.linalg.norm(x)
    cs, sn = np.cos(roll), np.sin(roll)
    orientation = np.array([[cs, -sn, 0.], [sn, cs, 0.], [0., 0., 1.]]) @ np.stack(
        (x, np.cross(z, x), z))
    g = (np.asarray(hkl) @ np.linalg.inv(cell).T) * 19.6875437
    np.testing.assert_allclose(np.linalg.norm(g[:, None]-reciprocal[None, :], axis=2).min(1),
                               0., atol=1.e-7)
    chosen = np.column_stack((g @ orientation.T, np.ones(len(g))))
    start = np.array([0., -.04])
    pole, _ = nearest(orientation, cell, start)
    return cell, reciprocal, orientation, chosen, start, pole


@pytest.mark.parametrize("material", ["Au", "MgO", "Ag"])
@pytest.mark.parametrize("roll", [0., .41, 1.4])
def test_two_different_destinations_fit_the_exact_same_rocking_vectors(material, roll):
    args = geometry(material, [-1, 1, 3], COPLANAR, roll)
    other = distinct_pole(*args)
    assert other is not None
    assert np.linalg.norm(rot(*other)[2] - rot(*args[-1])[2]) > .03


@pytest.mark.parametrize("material", ["Au", "MgO", "Ag"])
def test_friedel_mates_signs_and_order_cannot_break_the_ambiguity(material):
    indices = np.vstack((COPLANAR[::-1], -COPLANAR))
    args = geometry(material, [-1, 1, 3], indices)
    args[3][:, :3] += np.random.default_rng(467).normal(0., .003, (len(indices), 3))
    assert distinct_pole(*args) is not None


@pytest.mark.parametrize("material", ["Au", "MgO", "Ag"])
def test_an_independent_measured_reflection_resolves_the_indexing(material):
    indices = np.vstack((COPLANAR, [1, 1, 1]))
    assert np.linalg.matrix_rank(indices) == 3
    args = geometry(material, [-1, 1, 3], indices)
    assert distinct_pole(*args) is None


@pytest.mark.parametrize("material", ["Au", "MgO", "Ag"])
def test_coplanar_reflections_can_still_define_a_unique_physical_pole(material):
    indices = [[2, 0, 0], [-1, -3, -1], [1, -3, -1], [3, -3, -1]]
    assert np.linalg.matrix_rank(indices) == 2
    args = geometry(material, [0, -1, 3], indices)
    assert distinct_pole(*args) is None


def test_parallel_orders_do_not_define_a_basis():
    args = geometry("Ag", [0, 0, 1], [[2, 0, 0], [-2, 0, 0], [4, 0, 0]])
    with pytest.raises(ValueError, match="Collinear"):
        distinct_pole(*args)
