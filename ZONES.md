# From camera frames to a zone axis

[ZoneLock](README.md) uses one [v70r entry point](solution.py) for all eight MLM3 particle specimens. The specimen name supplies a prior over phases and shapes. A candidate's orientation and position come from measurements. Each survey calls the [single-field controller](zones_solution.py).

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

[particle_search.py](particle_search.py), [targets.py](targets.py), [shapes.py](shapes.py) and [filaments.py](filaments.py) rank candidates by contrast, shape and isolation within the intended probe footprint. A detector tuned for small particles can mistake the end of a short rod for a separate particle. At 190,000× the controller checks for a closed elongated contour with consistent tips at three or more thresholds. It checks for a continuation beyond both tips before using the midpoint.

Where a carbon strand crosses a cube, the intersection can resemble a small particle. The controller checks for opposing pairs of edges enclosing the matched feature. A separate detection can support a wider search if the four measured sides agree with its centre and size. For a larger square that has no such detection, the 94,000× and 190,000× frames must agree on the side length, edge directions and displacement from the feature to the centre.

The controller retains the original survey image, target position and pixel size. At later poses it corrects image foreshortening and checks the same region. It can use previously verified views to check a weak match. Recovery based on these views cannot supply another reference. If the evidence is contradictory or insufficient, the run stops.

## 3. Centre the apertures and verify the probe

[illumination.py](illumination.py) centres the 150 µm C2 aperture after height adjustment and the 50 µm aperture when first condensing the beam. It measures the displacement of the Flucam disc between two condenser intensities with fixed beam shift. A subpixel fit to the rim reduces sensitivity to the sample inside the disc. After a mechanical correction based on the Titan 3217 response, a second pair tests the residual walk at higher magnification. A clipped disc triggers a wider view and a repeat of both intensities. Unexpected motion can trigger a new local calibration. The goal is 1.5 nm of residual walk. Above 3 nm after the last attempt the controller restores the aperture position and stops.

[nanobeam.py](nanobeam.py) sets the probe radius and corrects ellipticity. The controller keeps the measured beam tilt and condenser stigmation across mode changes. It checks the selected aperture position and restores the corresponding beam shift. The projector correction requires a compensating beam shift to illuminate the same area. Probe checks combine an image of the original target with Flucam measurements of the illumination footprint and diffraction origin.

## 4. Find a zone axis while following the particle

### Start at fixed beta

[tracked_zones.py](tracked_zones.py) starts with seven Flucam views at alpha angles −4°, −2°, 0°, 2°, 4°, 6° and 8°. If the fit is uncertain, the controller fills gaps on the way back, then extends to ±12° and finally ±20°. The successive cumulative fit sizes are 7, 9, 11, 13, 15, 17, 21, 25 and 33. A final fallback uses a tracked 3° change in beta and nine additional alpha views. These counts exclude verification, local refinement and recovery frames.

[alpha_index.py](alpha_index.py) groups rocking maxima, tests reciprocal lattices and estimates a rotation and a shared diffraction-origin correction. It checks angular coverage, independent directions, matched intensity and sensitivity to leaving out entire frames. A provisional minority phase requires confirmation on new angles. The controller selects a nearby accessible zone by angular distance from the starting direction. Alignment is relative to the **optical axis**.

[orientation.py](orientation.py) measures this distance between unit vectors at the start of the diffraction survey, after the height measurement. The stage can reach a different set of poles at the limits of travel. For a hexagonal cell the same physical direction can carry different indices in three equivalent basal bases. A rotation of the basis through 120° maps the first two indices to (v − u, −u). The controller requires |u|, |v|, |w| and |u − v| all to be at most 3, so each equivalent indexing stays within the challenge limits. This can exclude the nearest direction under the evaluator's particular choice of basis. The evaluator scores the angle at arrival, without a separate penalty for choosing a more distant pole.

### Check that the measured reflections identify a target

Even four accurately measured reciprocal vectors can support two different orientations. A small projection residual alone cannot distinguish the alternatives. The controller takes the two best-separated assigned vectors and lists all reciprocal pairs with the same two lengths and dot product. Each pair defines a proper rotation. It discards any rotation that fails to map every assigned vector onto the reciprocal lattice.

For each remaining assignment, the controller computes the nearest reachable physical axis. If any of these directions disagree, the survey continues with fresh views. Repeating an observation or measuring its Friedel mate cannot resolve that ambiguity. Equivalent index labels that lead to the same physical axis need no additional views. The [separate indexing study](docs/pole-validation.md) describes the case that motivated the check and its evaluation.

### Refine the target at fixed beta

[axis_balance.py](axis_balance.py) tests the signed intensity difference of a Friedel pair across a predicted crossing at fixed beta. When two independent broad rocking curves are resolved, the controller can fit the zero of each half-log intensity ratio and estimate both components of the angular error. Two new images must confirm the predicted zeros before it uses this estimate. A single reliable crossing can refine alpha alone. A predicted single row can trigger a check of opposite Bragg maxima on another direction before leaving the original beta.

Two directions can be well separated yet have very different intensity slopes. If weighting by uncertainty makes the fit poorly conditioned, the controller requires four distinct excitation values per direction, low residual scatter, a well-conditioned geometry and a correction of at least 1.75 times its estimated uncertainty. The independent images are still required. A bright, monotone single crossing that fails its first check can be narrowed to an inner bracket. A fourth measurement must confirm its new zero.

If the indexed maxima offer no suitable second direction, the controller can recheck both signs of a lower order in two distinct survey views at the original beta. This only nominates a direction for a new test. The two new diffraction patterns must confirm the predicted reversal before the beta move. The arrival pattern must still show the expected row.

### Move the stage and measure the target

[TiltTracker](tilt_tracking.py) divides the alpha path into steps of at most 1°. The threshold for another image check varies from 5° to 15° according to recent displacement, probe radius and field size. The controller also counts travel across reversals. Three empty diffraction patterns prompt a check when a prior pattern is available, with a longer allowance before the first useful pattern. A weak image during alpha travel can trigger a retreat towards a confirmed pose.

On a new beta sweep the controller starts with a step of at most 0.18°. It compares each new image with the same wide-field anchor. For compact particles the sweep uses 46,000× for short legs and 28,500× from 5° onward. Large objects retain their wider survey field. The controller estimates the height difference from X motion measured before any compensating stage translation.

```text
sᵢ = sin(βᵢ) − sin(βᵢ₋₁)
estimated height = Σ(sᵢ × Δxᵢ) / Σ(sᵢ²)
predicted focus contribution = estimated height × (1 − cos β)
```

After two consistent observations in the direction of travel, the controller can predict the next X correction. It measures the residual after the movement, checks stage readback and images again following further XY corrections. During transit it can carry a small measured residual into the next step, capped at the smaller of 1% of the field width and 60% of the probe radius. It tightens the tolerance for arrival. A failed registration prompts a rollback and a smaller step. The beta step cap is 1.25°. The working range of this particular profile is ±69° in alpha and ±29° in beta.

When the first two tracking patches give different shifts, two more crop sizes can be checked in the same exposure. The first crop and two others must agree with the phase estimate within 2 nm. After an XY correction at constant tilt, a weak forward match can be checked in reverse against the original wide image. A separate comparison to the direct image just before XY must verify that movement. This recovery cannot be chained into a second correction.

For a small refinement within 1.2 mrad of the current beta and at most 5 nm of predicted motion, a recent, reliable fit may permit a direct high-magnification check. This still requires a fresh camera measurement. A weak image triggers a return to the last verified pose and another measurement. The controller never treats a prediction alone as proof that the target is present.

When the wide and narrow views differ, a recovery can use the original and two directly verified images from distinct angles. All three must agree in both directions on two spatial scales. The resulting positions must be within 2 nm of one another and within 8 nm of the wide-field estimate.

If a local crop is ambiguous, a separate check requires agreement between the full field, a reversible match to the original patch, the independently measured wide position and at least two prior direct observations. These recovery results cannot become new templates. During a fine beta step, a mismatch above 8 nm with the motion model triggers another check. Only two directly registered views with strong local and full-field agreement qualify. Their relative displacement must be supported by the phase correlation and reciprocal patch matches to within 1.5 nm. A discrepancy over 12 nm stops the run.

### Verify the orientation at arrival

[adaptive_fit.py](adaptive_fit.py) uses two small alpha perturbations to measure the response of independent opposite reflections. It can use a half-log intensity ratio for steep responses or pool weak signals when at least three measured pairs support a common slope model. Large corrections are split into bounded trials. Each retained correction must improve the imbalance in a fresh image.

Harmonics of one row constrain only one direction. For a sparse arrival the controller checks other measured reflections against the same lattice, including opposite Bragg conditions at distinct angles where available. A second phase can require additional views around an independent crossing. A single row by itself cannot support a two-axis correction. The older double-axis survey is available with `tracked=False` for comparisons on a shared-height holder.

On a broad reflection, the two members of a Friedel pair can remain bright on both sides of the crossing. If the two images already show reversed dominance by at least 10% and both spots remain strong, the controller may double the excitation interval at fixed beta. The outer pair must show the expected reversal by at least 30% on both sides, with better contrast than the inner pair. Missing spots, inconsistent signs or stage readback errors invalidate this check.

### Check a single row before giving up

In [v70](docs/harmonic-validation.md) the last check for a sparse pattern can use a reflection from the earlier survey. It only runs when the existing tests have not established an independent direction. A contradictory observation still stops the run. Two or more different reciprocal lengths along the same row establish a repeatable feature. They constrain just one direction.

[tracked_zones.py](tracked_zones.py) selects a nonparallel surveyed vector with a well-conditioned projection at the arrival and at the two predicted Bragg angles. The controller keeps beta fixed. It can move up to 20° from the current alpha, in steps of at most 1° with the usual particle checks. It requires opposite members of the pair to dominate at the two angles. A broad response can require a second pair of exposures. After returning to the original pose, it verifies every initially observed order used in this check. Failed tilt readback, an absent reversal or a missing order prevents acceptance.

## 5. Recover the target and record the image

[screen_focus.py](screen_focus.py) measures signed defocus at the final tilt from two illumination radii on opposite sides of the condenser crossover. Both 190,000× Flucam exposures use spot 1 and the 150 µm aperture. When the predicted focus change exceeds 100 nm, the objective temporarily compensates up to 2.5 µm so the discs stay in the measurable range. The controller restores the lens after the measurement, registers the original target at the final tilt and approaches the measured Scherzer setting from below. If measurement fails, it retains the geometric prediction.

[lens_drift.py](lens_drift.py) estimates drift from images acquired at the same tilt. It models stage settling separately from slow drift when the measured intervals support the fit. [zone_solution.py](zone_solution.py) selects 830,000× for compact, well-registered targets and 660,000× for a wider field. A fresh Flucam preflight protects BM-Ceta. If a long preflight requires a new image shift, the controller repeats the preflight. It saves the original detector array before any readout compensation. The evaluator subsequently measures the live end state in a separate image, so the saved and evaluated positions can differ.

### Confirm rapid drift and limit recovery to one fresh field

In v70r a rapid drift estimate requires consistent motion on two time scales. Both observed rates must exceed 0.27 nm/s and remain at or below 0.55 nm/s. The cosine between their directions must exceed 0.9. The controller limits the thermal component to 0.44 nm/s and the incremental correction after readout to 12 nm.

If target registration or orientation verification fails, or the twin reports its crystal rendering limit, [solution.py](solution.py) can abandon the field before saving an image. It blanks the beam, holds β fixed, returns α in steps of at most 1° and starts one fresh survey. It logs both attempts and saves the detector array and calibration from the verified field. Camera and stage safety errors stop the run. See the [recovery tests](tests/test_attempts.py) and [drift tests](tests/test_rapid_drift.py).

## Camera policy and scope

[microscope.py](microscope.py) checks screen intensity, illuminated area, current and exposure limits. It can reuse a verified plan for a bounded height or search series under compatible conditions. The final HRTEM acquisition has its own preflight. All diffraction exposures use Flucam. The assumptions about detector response, tilt geometry, magnification history and focusing are specific to the simulated profile.

## Relationship to Zones

[Zhang et al., Ultramicroscopy 211 (2020), 112941](https://doi.org/10.1016/j.ultramic.2020.112941) and [Raven-Yan/Zones](https://github.com/Raven-Yan/Zones) motivated the indexed double-tilt geometry and the use of diffraction symmetry near a zone axis. In reciprocal space, two independent indexed planes define a common zone direction. The known stage geometry converts that direction into candidate tilt angles.

This implementation automates peak assignment and validation for the Twin, combines multiple observed views and falls back to broader surveys. It does not require the upstream Zones program at runtime. The [upstream MIT notice](third_party/Zones-LICENSE.txt) applies to Zones.
