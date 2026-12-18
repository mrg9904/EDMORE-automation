"""Fresh rocking angles must independently support a saved phase hypothesis."""
import numpy as np
import pytest

from alpha_index import verify_later_views
from orientation import rot


def check(*, angles=(2., 3., 4.), drift=0., offset=0., intensity=7500., n=8,
          copies=0, **overrides):
    basis = np.array([[6.,0.,0.], [0.,6.,0.], [6.,6.,0.], [6.,-6.,0.]])
    reciprocal = np.vstack([basis, -basis])
    metrics = dict(views=9, support=7, span=[16., 6., .8], flux=.35,
                   variation_mrad=.5, correction_mrad=1.)
    metrics.update(overrides)
    a = np.deg2rad(list(range(-7, 2))+list(angles))
    b = np.zeros_like(a)
    b[-1] = drift
    poses = np.column_stack([a, b])
    # Deliberately empty training images. Only unseen views count.
    patterns = [np.empty((0, 3))]*9
    for angle in poses[9:]:
        q = reciprocal[:n]@rot(*angle).T
        spots = np.column_stack([q[:,:2]+offset, np.full(n, intensity)])
        patterns.append(np.tile(spots, (copies+1, 1)))
    return verify_later_views(reciprocal, metrics, poses, patterns, np.zeros(2))


def test_independent_angles_support_distinct_positions():
    evidence = check()
    assert evidence.pop('median_cost')<.02
    assert evidence == dict(fit_views=9, new_views=3, distinct=8, new_fraction=1.)


@pytest.mark.parametrize('change', [
    dict(angles=(2.,3.)), dict(angles=(2.,2.,4.)), dict(angles=(2.,2.25,2.5)),
    dict(angles=(1.,2.,3.)), dict(drift=.0002), dict(offset=.1),
    dict(intensity=3000.), dict(support=6), dict(span=[7.,6.,.1]),
    dict(variation_mrad=1.6), dict(correction_mrad=3.), dict(n=4, copies=1),
    dict(copies=4), dict(flux=.86), dict(requires_validation=True, flux=.10)
])
def test_ambiguous_or_dependent_evidence_is_rejected(change):
    assert check(**change) is None


def test_provisional_index_never_stops_the_sweep_by_itself():
    from tracked_zones import sufficient
    for count in (9,17,25,33,42):
        assert not sufficient(dict(views=count,requires_validation=True))


def test_low_flux_needs_extra_angles_and_accurate_fresh_spots():
    ab=np.deg2rad(np.c_[np.arange(-10,7),np.zeros(17)])
    g=np.array([[x,y,0.] for x in (-6.,0.,6.) for y in (-6.,-3.,3.,6.)])
    meta=dict(views=12,support=8,flux=.10,requires_validation=True,span=[6.,5.,2.],
              variation_mrad=.4,correction_mrad=.5)
    def verify(offset,end=17):
        patterns=[np.column_stack([(g@rot(*a).T)[:,:2]+offset,np.full(len(g),7000.)])
                  for a in ab[:end]]
        return verify_later_views(g,meta,ab[:end],patterns,np.zeros(2))
    assert verify(0.)['distinct']==12
    assert verify(0.,15) is None
    assert verify(.021) is None
