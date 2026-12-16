# From camera frames to a zone axis

[AutoZoneAxis](README.md) uses the same [controller entry point](zones_solution.py) for all eight MLM3 particle specimens. The specimen name supplies a prior over phases and shapes. A candidate's orientation and position come from measurements.

## 1. Estimate the eucentric height

At 46,000×, register pairs of equal-scale images and project their displacement onto the calibrated tilt direction. For an alpha-only measurement, the signed estimate is

```text
height error (nm) = projected shift (px) × pixel size (nm/px)
                    / (sin(alpha_after) − sin(alpha_before))
```

The angles are stage readbacks in radians. The code checks registration quality, the size of the angular baseline and displacement across the expected direction. A coarse adjustment precedes a finer correction and a verification pair. The joint path uses information from both tilt axes. [eucentric.py](eucentric.py) records the observed shifts and residuals.

Eucentricity controls how far the particle moves when the stage tilts. The final defocus is a separate objective-lens setting.

## 2. Find a target and preserve its identity

[particle_search.py](particle_search.py), [targets.py](targets.py), [shapes.py](shapes.py) and [filaments.py](filaments.py) detect and rank targets using local contrast, surrounding support, outlines and morphology. Compact particles, triangular prisms, needles and nanotubes have different localization cues. A reference patch and a position relative to the field centre are saved for later registration. If the first survey produces no measurable diffraction, the controller can try another field once.

## 3. Calibrate the illumination and diffraction geometry

[nanobeam.py](nanobeam.py) condenses the illumination while the fluorescent screen is inserted. The controller fits the illumination footprint at increasing magnifications and corrects its displacement and astigmatism. [rocking.py](rocking.py) measures the transmitted disc at several camera lengths to separate projector offset from residual beam tilt.

[diffraction_alignment.py](diffraction_alignment.py) applies the optical correction, recentres the beam after pivot walk, compensates the projector shift and checks both residuals. When verification fails, the earlier usable settings and measured offsets are retained. The alignment target remains the **optical axis**.

## 4. Index a sparse tilt series

The stage is tilted mechanically. Flucam records nano-beam patterns with the screen inserted. [diffraction_peaks.py](diffraction_peaks.py) removes the radial background and localizes peaks at subpixel precision. The controller stores the observed angles for each exposure.

- **Initial survey.** Four separated views sample the angular range. The survey radii are 106 or 164.3 mrad depending on the specimen group. These are radii in the two-axis stage command plane.
- **MgO candidate.** [mgo_templates.py](mgo_templates.py) and [zones_refine.py](zones_refine.py) test square reciprocal-lattice projections and use near-axis reflections for refinement. A failed consistency check lets the general search continue.
- **General indexing.** [adaptive_zones.py](adaptive_zones.py) reuses previously measured views and adds views when support is insufficient. [orientation.py](orientation.py) projects observations through the measured stage rotations and tests reciprocal vectors against candidate lattices. Mixed powder allows MgO, Au and ZnO.
- **Refinement and fallback.** [adaptive_fit.py](adaptive_fit.py) checks geometric agreement and uses opposite reflections when they constrain both directions. Extra measurements can resolve weak or conflicting evidence. If sparse fits fail, the controller can complete the 88-position rocking grid. Local probes can make the total frame count exceed 88.

A zone-axis estimate based on a single opposite pair has limited directional information. The solver tests angular coverage and agreement between estimates. The number of images therefore varies across particles and orientations.

## 5. Recover the target and capture the image

[zone_solution.py](zone_solution.py) approaches the target in increments and verifies the stage readback. The controller switches back to imaging and registers the original target **at the final tilt**. This avoids a return to zero and another approach to the same angle. [lens_drift.py](lens_drift.py) models short-term drift and a profile-specific magnification shift. After saving the unmodified detector array, the controller may adjust image shift to account for drift during readout. This affects the following check frame.

A compact and confidently registered target can use 830,000×. Other targets retain the wider field at 660,000×. The controller sets nominal defocus to −57.7 nm for the Titan 300 profile and checks illumination before BM-Ceta acquisition. This release uses a calibrated defocus setpoint without an image-based through-focus search.

## Camera policy and scope

[microscope.py](microscope.py) checks screen intensity, illuminated area, current and exposure limits. It can reuse a verified plan for a bounded height or search series under compatible conditions. The final HRTEM acquisition has its own preflight. All diffraction exposures use Flucam. The assumptions about detector response, tilt geometry, magnification history and focusing are specific to the simulated profile.

## Relationship to Zones

[Zhang et al., Ultramicroscopy 211 (2020), 112941](https://doi.org/10.1016/j.ultramic.2020.112941) and [Raven-Yan/Zones](https://github.com/Raven-Yan/Zones) motivated the indexed double-tilt geometry and the use of diffraction symmetry near a zone axis. In reciprocal space, two independent indexed planes define a common zone direction. The known stage geometry converts that direction into candidate tilt angles.

This implementation automates peak assignment and validation for the Twin, combines multiple observed views and falls back to broader surveys. It does not require the upstream Zones program at runtime. The [upstream MIT notice](third_party/Zones-LICENSE.txt) applies to Zones.
