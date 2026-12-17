# Focus, tracking and diffraction with a displaced beta axis

The mean score for the eight development starts rose from **80.17 to 87.78**. The largest change came from measuring defocus at the final tilt, especially for the needles and mixed powder. The controller still tracked and verified the original particle at every beta step.

## Matched starts with a +10 µm offset

| Specimen | Seed | Points before → after | Signed defocus error (nm) | Diffraction frames | Wide frames | Final angle error (mrad) |
|---|---:|---:|---:|---:|---:|---:|
| Au | 17400 | 84.62 → 89.83 | +5.4 → 0.0 | 17 → 13 | 17 → 15 | 0.0092 |
| MgO | 17401 | 85.33 → 88.18 | +2.7 → 0.0 | 28 → 24 | 7 → 6 | 0.1157 |
| Small MgO | 17402 | 82.02 → 87.23 | +6.5 → 0.0 | 17 → 25 | 14 → 19 | 0.0010 |
| Iron oxide | 17403 | 82.33 → 87.12 | −5.0 → +0.3 | 17 → 17 | 40 → 32 | 0.0056 |
| Nanotubes | 17404 | 79.65 → 83.75 | −0.3 → +0.2 | 17 → 17 | 17 → 10 | 0.1841 |
| ZnO needles | 17405 | 73.91 → 91.31 | −17.1 → 0.0 | 29 → 15 | 18 → 12 | 0.0305 |
| Ag prisms | 17406 | 81.72 → 85.44 | −2.4 → 0.0 | 28 → 24 | 10 → 8 | 0.0709 |
| Mixed powder | 17407 | 71.77 → 89.37 | +18.0 → 0.0 | 29 → 21 | 8 → 8 | 0.0132 |

Small MgO selected a different crystal in the two runs. Across the seven matching crystals the means were 79.90 and 87.86. In each optimized run the original crystal remained the nearest one at every audited narrow exposure and at the final image centre. All 192 narrow requests and all eight final checks agreed. The largest narrow-probe offset was 7.04 nm. The largest observed wide-field offset was 11.84% of the field width. No overexposure or damage-risk frames were logged.

| Metric | Baseline | Optimized |
|---|---:|---:|
| Mean absolute alpha height error (nm) | 7.14 | 6.73 |
| Mean absolute defocus error (nm) | 7.18 | 0.06 |
| Mean optical-axis error (mrad) | 0.0632 | 0.0538 |
| Mean controller time (s) | 270.0 | 239.2 |
| Mean time for optics, diffraction and tilting (s) | 179.8 | 139.9 |
| Mean time for final preflight and acquisition (s) | 23.6 | 23.1 |
| Target checks | 56 | 36 |
| Accepted beta increments | 43 | 39 |
| Wide tracking images | 131 | 110 |
| Survey patterns | 152 | 127 |
| All diffraction patterns | 182 | 156 |

The two screen images and fitting added 4.1 s on average. All eight fits passed the quality gates. The tracker used predictive X motion 19 times and no rollback was needed. At the end of the mixed powder run the residual alpha height error was still +17.21 nm. The objective correction brought the displayed defocus error to 0.0 nm.

Using rounded table values in the official score formula and averaging over all six orders of replacing the three factors gives approximately +6.31 points from focus, +1.23 from time and +0.08 from alignment. Rounding accounts for about 0.01 point. This is an accounting of the scores. It does not isolate the effects of each code change. At the new speeds, the time factor alone costs about 11.69 points even if all other factors are perfect.

## New starting conditions and recovery

The first test of seeds 21500–21507 used the same controller as the 87.78-point batch. Six of eight runs finished, giving **65.71 points** with both stops counted as zero. Both stopped before a final exposure. The first batch remains in `new_seeds`. The `recheck` runs reuse those starts after investigating the stops. They measure recovery on known cases. An independent estimate of generalization would require further starts.

* **MgO, seed 21501.** After eight verified beta increments, the high-magnification registration failed. The post-run crystal centre was 0.43 nm from the image centre. A new fallback at beta arrival requires a recent wide-field position plus reciprocal patch matches to the original image and three verified images. It rejects weak scores, inconsistent positions and excessive reverse error. Such a match never enters the template bank. Replaying the original failed exposure gave an estimated centre of (−0.01, −0.25) nm. Holding the wide-field position fixed and shifting the high-magnification image by 12, 20 and 35 nm in eight directions yielded 24 rejections out of 24. A separate pilot on the same crystal completed with 87.82 points using the existing reciprocal patch check.
* **Nanotubes, seed 21504.** The first run indexed 12 alpha views, then saw only one opposite pair at the predicted pole. The additional check uses a strong non-parallel reflection already measured during indexing. It predicts an alpha rocking maximum within 10° at fixed beta and requires both signs of the second reflection near their projected coordinates. This is an identity and orientation check. It supplies no two-axis intensity correction.
* **Other weak directions.** The first Au run had sufficient geometric matches but no usable two-axis imbalance. The first powder run had rank-deficient intensity gradients. They retained their provisional poses with errors of 0.613 and 0.523 mrad. More reliable refinement in weak geometries remains an opportunity.

### Results after the two recovery changes

All eight rechecks finished for a mean of **85.08**. All eight runs selected the same crystals as their respective first attempts. The new arrival fallback was used once on MgO. The second reflection check was used once on nanotubes. With beta held at −8.523°, moving alpha from −0.155° to +8.345° increased the number of detected reflections from two to eight. The controller returned to the predicted pole and verified the particle again before imaging.

![Flucam diffraction with two spots at the pole and eight at the supplementary tilt. Circles identify the predicted pairs.](images/tilt-independent-pair.png)

| Specimen | Seed | First score | Recheck score | Recheck angle (mrad) | Defocus error (nm) | Diffraction frames | Beta steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Au | 21500 | 85.80 | 87.41 | 0.4234 | 0.0 | 14 | 5 |
| MgO | 21501 | 0 | 85.56 | 0.2975 | +0.2 | 28 | 8 |
| Small MgO | 21502 | 89.14 | 89.59 | 0.0131 | +0.1 | 16 | 3 |
| Iron oxide | 21503 | 89.96 | 75.97 | 1.6752 | +0.1 | 16 | 3 |
| Nanotubes | 21504 | 0 | 80.36 | 0.3182 | +0.1 | 14 | 5 |
| ZnO needles | 21505 | 90.85 | 91.09 | 0.0084 | 0.0 | 13 | 14 |
| Ag prisms | 21506 | 83.35 | 83.33 | 0.0044 | 0.0 | 13 | 5 |
| Mixed powder | 21507 | 86.56 | 87.36 | 0.4172 | 0.0 | 12 | 2 |

The rechecks averaged 232.3 seconds, 15.75 diffraction frames, 0.395 mrad angular error and 0.06 nm absolute defocus error. The independent audit found the original crystal at all 164 narrow requests and all eight final checks. The largest wide-field offset was 11.67% of the width. On ZnO the controller could not identify a unique peak in one wide field. It rolled back, remeasured and finished using smaller steps. Neither batch logged any overexposure or damage-risk frame.

Iron oxide was the largest regression. Replaying the measured imbalances gave a proposed correction of 1.516 mrad with estimated uncertainty 0.101 mrad. The existing 1.5 mrad guard rejected it, leaving a residual of 1.675 mrad. A possible follow-up is to test a bounded fraction of a large correction with another diffraction exposure and keep it only if the observed imbalance decreases.

## Pilots, stops and controls

The four `focus_pilot` runs on needles, powder, iron oxide and nanotubes showed a nearly constant −3 nm bias. After a second four-specimen pilot with predictive motion, the final lens motion was changed to approach from survey underfocus. The initial full run with adaptive indexing then scored **76.61 including one stop**. Seven runs finished with a mean absolute defocus error of 0.09 nm.

The stop occurred on a MgO cube at seed 17401. The controller could not verify the illumination footprint. No final image was recorded. The failed frame was unavailable, so the cause remains uncertain. The revised [probe check](../probe_lock.py) can accept agreement between two neighbouring contour levels, each subject to the original diameter, shape and clipping limits. It saves abnormal frames and stops if the contours remain inconsistent. A synthetic notched disc exercised the alternative path. The optimized MgO rerun selected a different crystal from the failed run and passed the primary check. It does not establish that the original failure has been eliminated.

Three additional runs checked the two signs of the height offset, shared heights and atomic image formation. The same crystal was verified throughout each run, with no overexposure or damage-risk frames. The Au atomic run spent 96.9 s in final preflight and capture, which is included in its score.

| Specimen | Seed | Height offset (µm) | Imaging | Angle error (mrad) | Defocus error (nm) | Points |
|---|---:|---:|---|---:|---:|---:|
| Au | 17350 | +10 | Atomic, 830,000× | 0.0081 | 0.0 | 87.17 |
| Au | 17351 | −10 | Meso, 660,000× | 0.0128 | −0.1 | 90.18 |
| Small MgO | 2028 | 0 | Meso, 660,000× | 0.0050 | +0.1 | 88.57 |

## What changed

1. **Measure defocus at the final tilt.** The alpha height measurement still minimizes particle motion. The separate [focus routine](../screen_focus.py) measures total defocus from two 0.10 s Flucam images at 190,000×, with spot 1 and the 150 µm C2 aperture. It measures the disc on either side of the condenser crossover at intensity 0.4786 ± 0.0032. For each contour it averages the two ellipse semi-axes. The signed estimate in nm is (r₊ − r₋) / (2 × 0.0048), with radii in nm. The fit uses the median of estimates from three edge levels. It rejects clipping, saturation, poor fits, a spread above 1.8 nm or disagreement with the geometric prediction above 65 nm. A rejected fit retains the earlier height-based correction. A valid fit sets the objective to −60.71 nm minus the measured error, approaching from survey underfocus to avoid reversal. This calibration is specific to the Titan 3217 Twin. It requires no extra BM-Ceta exposure.
2. **Predict motion and verify it with images.** The [tracker](../tilt_tracking.py) limits alpha commands to 1° and adapts the separation between position checks to 5–15° using recent motion, field size and probe radius. Loss of diffraction can trigger an earlier check. Beta starts with at most 0.18° and always stays within 1.25° per command. The initial displacement budget is 11.5% of the wide field. Once two free displacements of at least 15 nm agree with the fitted slope within 8% in the current direction, the budget rises to 14%. For predicted motion above 30 nm, the controller can compensate in X before taking the first image at the new tilt. Every accepted beta increment still requires a fresh image registered to the original wide field. Only uncompensated increments update the height fit. Ambiguous matches trigger rollback and a smaller step. A failed recovery stops acquisition.
3. **Stop the alpha survey when the data suffice.** The [indexing loop](../tracked_zones.py) checks fits after 9, 12, 13, 17, 21, 25 and 33 views. Early decisions require at least four supporting constraints, stability under refitting and small corrections. Before 13 views it also requires a flux fraction above 0.75, variation below 0.7 mrad and correction below 1.8 mrad. If the entire alpha survey is inconclusive, it can acquire a second series after a tracked beta change. Arrival verification remains mandatory. A proposed beta refinement below 0.020 mrad can be omitted while testing the alpha correction by diffraction.

## Evaluation protocol

The [trial table](optimized-tilt.csv) records local headless runs using the official `prepare` and `score_sample` functions from MLM3_Challenges `22869598` and the EDMORE Titan 3217 Twin at `aaf8d5f`. Only the evaluator sets the beta height. Each specimen ran in its own Twin. Runs overlapped on one computer, so elapsed time includes contention. The main comparisons use `TEM_TWIN_FAST=1` with mesoscopic images and a +10 µm beta offset. The official default is zero. The historical 91.25-point study used a different configuration and seed set.

For the command-line equivalent, use the [local setup](../README.md#run-locally) and run in the harness checkout with a fresh output folder.

```powershell
& $python -m mlm3.zone_axis $solution --port 7524 --seed 17400 --beta-z 10 --out ..\runs\optimized-17400
```

Each seed fixes the starting conditions. Noise can change which particle the solver selects. The comparisons therefore describe whole runs. The pilot groups use fewer specimens, and differences between successive batches cannot isolate the causal effect of a single change.

### Independent checks

The controller receives only AutoScript observations and the specimen name. After the run, the audit identifies the nearest crystal at the first narrow diffraction request. It compares that crystal with the nearest one at every subsequent narrow request and at the final image centre. These samples do not establish continuous visibility between exposures. The audit also measures the largest radial offset relative to full field width in image requests wider than 1 µm after the first narrow request.

In the CSV, `diffraction_frames` counts recorded diffraction patterns including verification. `probe_exposures` counts narrow render requests including probe work. `position_checks` counts logged target checks, and `wide_frames` counts wide tracking images. `seconds` sums the controller's stage timers for completed runs. The official score uses the elapsed time around the full controller call. Errors in defocus are rounded to 0.1 nm by the scorer. A displayed zero is subject to that rounding.

Run `python experiments/compare_tilts.py` in this repository to reproduce the batch means and the factor breakdown. The [review script](../experiments/review_tracking.py) can display a saved sweep, including the first exposure after predictive X motion. The three images for each step show the previous field, the first measurement at the new tilt and the verified field after any remaining XY correction.
