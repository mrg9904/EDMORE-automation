# From camera frames to a zone axis

[AutoZoneAxis](README.md) uses the same [controller entry point](zones_solution.py) for all eight MLM3 particle specimens. The specimen name supplies a prior over phases and shapes. A candidate's orientation and position come from measurements.

## 1. Estimate the eucentric height

Before the first tilt pair, [probe_lock.py](probe_lock.py) uses Flucam to estimate illumination tilt and projector offset at multiple camera lengths. A second set of measurements verifies the correction. The solution holds that beam tilt in both imaging and diffraction.

At 46,000×, register pairs of equal-scale images and project their displacement onto the calibrated tilt direction. For an alpha-only measurement, the signed estimate is

```text
height error (nm) = projected shift (px) × pixel size (nm/px)
                    / (sin(alpha_after) − sin(alpha_before))
```

The angles are stage readbacks in radians. The code checks registration quality, the angular baseline and motion transverse to the expected direction. After a coarse correction, [eucentric.py](eucentric.py) measures from −5° to +5° in alpha, adjusts Z, then checks the reverse pair. Beta stays at its initial value throughout height measurement. In the new Twin the beta-axis offset adds a constant translation at fixed beta, which cancels between frames. Relief in the features used for registration can still bias the estimate of the holder height.

Eucentricity controls how far the particle moves when the stage tilts. The final defocus is a separate objective-lens setting.

## 2. Find a target and preserve its identity

[particle_search.py](particle_search.py), [targets.py](targets.py), [shapes.py](shapes.py) and [filaments.py](filaments.py) detect and rank targets using local contrast, surrounding support, outlines and morphology. Compact particles, triangular prisms, needles and nanotubes have different localization cues. A reference patch and a position relative to the field centre are saved for later registration. The tracked path stops if it cannot verify the selected particle.

## 3. Centre the apertures and verify the probe

[illumination.py](illumination.py) centres the 150 µm C2 aperture after the height adjustment and the 50 µm aperture when first condensing the beam. For each hole the controller holds beam shift fixed and measures the movement of the fitted Flucam disc centre between two condenser intensities. It uses the measured response of the Titan 3217 to move the aperture, then verifies the result with a new pair. If needed it estimates the two-axis response with small test moves. The target is 1.5 nm of residual beam motion. A residual above 3 nm after the last attempt causes a rollback of the aperture position and stops the run. These tolerances refer to simulated beam motion at the specimen plane.

[nanobeam.py](nanobeam.py) refines the probe position and ellipticity. The controller keeps the measured condenser stigmation across mode changes, checks the position of each selected aperture and restores the appropriate broad-beam or probe shift. It registers a fresh BM-Ceta image against the original survey and checks the probe footprint and diffraction origin on Flucam. The projector correction requires a compensating beam shift to illuminate the same area. The alignment target remains the **optical axis**.

## 4. Measure orientation and follow the original field

[tracked_zones.py](tracked_zones.py) holds beta at the readback used during height measurement. Alpha moves in increments up to 1°. Starting at −12°, Flucam samples every 2° and checks for a solution after 9, 12 and 13 views. If needed the controller interleaves more views on the return, testing at 17, 21 and 25. The next extension to ±20° gives 33 total. A final option uses a tracked 3° beta change and nine more alpha views.

[alpha_index.py](alpha_index.py) groups the measured peaks into rocking maxima, tests reciprocal lattices and fits a rotation with a bounded correction to the diffraction origin. It checks angular coverage, the span of indexed vectors, matched intensity and sensitivity to leaving out groups of frames. A provisional pole is chosen near the starting orientation of the centred particle. The optical axis is the reference.

[tilt_tracking.py](tilt_tracking.py) verifies the particle every 5–15° of alpha travel depending on recent motion, probe radius and field size. Three consecutive empty patterns trigger an earlier check against a known diffraction pattern when one is available. Failed recovery stops the survey. Every beta step uses wide-field imaging with registration to the same anchor throughout that sweep. The solver compensates for projection, estimates the height difference from observed X displacement per change in sin β and corrects XY with readback and repeat exposures. Once two signed displacement slopes agree, it can apply a predicted X correction before measuring the residual. Only uncompensated observations update the height fit. Uncertain tilt matches trigger a return and a smaller step. An unverified position stops the run. [Tracking tests and limits](docs/optimized-tilt.md) describe the step limits and how identity was checked.

On arrival after a beta sweep, a verified wide-field position can help recover a weak high-magnification registration. A fallback checks the original patch and three previously verified images in both directions. All four have to agree with the wide-field position. A recovered image cannot become a template for a later recovery.

At the predicted pole the solver measures the response of independent opposite reflections to small alpha perturbations. A two-axis correction has to improve the measured imbalance. When only a single opposite pair is visible, the solver can seek another strong reflection measured in the survey. It holds beta fixed, predicts an alpha angle within 10° of the pole and requires both signs of a non-parallel reflection at the new readback. This verifies the indexed lattice without inferring a two-axis correction from one pair. If a second phase dominates the intensity, the solver requires geometric agreement at two extra alpha views. The previous double-axis survey is available for comparison through `tracked=False` on a shared-height holder.

## 5. Recover the target and capture the image

[zone_solution.py](zone_solution.py) approaches the target in increments and verifies the stage readback. The controller switches back to imaging and registers the original target **at the final tilt**. This avoids a return to zero and another approach to the same angle. [lens_drift.py](lens_drift.py) models short-term drift and a profile-specific magnification shift. After saving the unmodified detector array, the controller may adjust image shift to account for drift during readout. This affects the following check frame.

A compact and confidently registered target can use 830,000×. Other targets retain the wider field at 660,000×. [screen_focus.py](screen_focus.py) measures signed defocus at the final tilt from the difference between illumination radii on opposite sides of the condenser crossover. The two 190,000× Flucam exposures use spot 1 and the 150 µm aperture. The objective approaches the measured Scherzer setting from survey underfocus to avoid a reversal. A rejected measurement retains the geometric estimate and the previous approach from zero. A fresh illumination check precedes BM-Ceta acquisition.

## Camera policy and scope

[microscope.py](microscope.py) checks screen intensity, illuminated area, current and exposure limits. It can reuse a verified plan for a bounded height or search series under compatible conditions. The final HRTEM acquisition has its own preflight. All diffraction exposures use Flucam. The assumptions about detector response, tilt geometry, magnification history and focusing are specific to the simulated profile.

## Relationship to Zones

[Zhang et al., Ultramicroscopy 211 (2020), 112941](https://doi.org/10.1016/j.ultramic.2020.112941) and [Raven-Yan/Zones](https://github.com/Raven-Yan/Zones) motivated the indexed double-tilt geometry and the use of diffraction symmetry near a zone axis. In reciprocal space, two independent indexed planes define a common zone direction. The known stage geometry converts that direction into candidate tilt angles.

This implementation automates peak assignment and validation for the Twin, combines multiple observed views and falls back to broader surveys. It does not require the upstream Zones program at runtime. The [upstream MIT notice](third_party/Zones-LICENSE.txt) applies to Zones.
