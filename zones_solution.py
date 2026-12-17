"""Common adaptive diffraction, optics and imaging policy for all specimens."""
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from zone_solution import align
    from adaptive_zones import acquire_adaptive
    from tracked_zones import acquire_tracked
finally:
    sys.path.pop(0)


def run(microscope, sample, out_dir, *, follow_initial=False, screen_height=False, tracked=True):
    if tracked and follow_initial:
        raise ValueError('Tracked alignment targets the optical axis')
    short = partial(acquire_tracked if tracked else acquire_adaptive, sample=sample)
    return align(microscope, sample, out_dir, limit=2.7, check_position=True,
                 short_method=short,correct_optics=True,hold_tilt=True,adaptive=True,
                 screen_height=screen_height,follow_initial=follow_initial,tracked=tracked)
