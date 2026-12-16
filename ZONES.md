# From camera frames to a zone axis

[AutoZoneAxis](README.md) uses the same [controller entry point](zones_solution.py) for all eight MLM3 particle specimens. The specimen name supplies a prior over phases and shapes. A candidate's orientation and position come from measurements.

## 1. Estimate the eucentric height

Before the first tilt pair, [probe_lock.py](probe_lock.py) uses Flucam to estimate illumination tilt and projector offset at multiple camera lengths. A second set of measurements verifies the correction. The solution holds that beam tilt in both imaging and diffraction.

At 46,000×, register pairs of equal-scale images and project their displacement onto the calibrated tilt direction. For an alpha-only measurement, the signed estimate is

```text
height error (nm) = projected shift (px) × pixel size (nm/px)
                    / (sin(alpha_after) − sin(alpha_before))
```

The angles are stage readbacks in radians. The code checks registration quality, the size of the angular baseline and displacement across the expected direction. A coarse adjustment precedes a finer correction and a verification pair. The joint path uses information from both tilt axes. [eucentric.py](eucentric.py) records the observed shifts and residuals.

Eucentricity controls how far the particle moves when the stage tilts. The final defocus is a separate objective-lens setting.

## 2. Find a target and preserve its identity

[particle_search.py](particle_search.py), [targets.py](targets.py), [shapes.py](shapes.py) and [filaments.py](filaments.py) detect and rank targets using local contrast, surrounding support, outlines and morphology. Compact particles, triangular prisms, needles and nanotubes have different localization cues. A reference patch and a position relative to the field centre are saved for later registration. If the first survey produces no measurable diffraction, the controller can try another field once.

## 3. Centre the apertures and verify the probe

[illumination.py](illumination.py) centres the 150 µm C2 aperture after the height adjustment and the 50 µm aperture when first condensing the beam. For each hole the controller holds beam shift fixed and measures the movement of the fitted Flucam disc centre between two condenser intensities. It uses the measured response of the Titan 3217 to move the aperture, then verifies the result with a new pair. If needed it estimates the two-axis response with small test moves. The target is 1.5 nm of residual beam motion. A residual above 3 nm after the last attempt causes a rollback of the aperture position and stops the run. These tolerances refer to simulated beam motion at the specimen plane.

[nanobeam.py](nanobeam.py) refines the probe position and ellipticity. The controller keeps the measured condenser stigmation across mode changes, checks the position of each selected aperture and restores the appropriate broad-beam or probe shift. It registers a fresh BM-Ceta image against the original survey and checks the probe footprint and diffraction origin on Flucam. The projector correction requires a compensating beam shift to illuminate the same area. The alignment target remains the **optical axis**.

## 4. Index a sparse tilt series

The stage is tilted mechanically. Flucam records nano-beam patterns with the screen inserted. [diffraction_peaks.py](diffraction_peaks.py) removes the radial background and localizes peaks at subpixel precision. The controller stores the observed angles for each exposure.

After several empty patterns the controller can revisit an orientation with strong reflections. If the signal is still missing, it registers the original field again and repositions the probe. When a reference pattern exists, matching reflections must return before the survey can restart. This recovery is triggered by signal loss. The solver does not verify particle identity at every intermediate stage move.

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
