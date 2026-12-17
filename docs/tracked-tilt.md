# Tracking a particle with a displaced beta axis

This report describes the initial tracking controller. The [optimization study](optimized-tilt.md) compares it with the later autofocus, predictive motion and early survey decisions.

The [controller](../zones_solution.py) uses the same motion policy for all eight specimens. Only the evaluator receives the imposed beta height. The solver reads stage angles and XY positions, measures shifts in images and uses the known lattice candidates for the named specimen. The [first alpha survey](alpha-survey.md) stopped after prediction. The new path continues to a verified pose and an HRTEM exposure.

## How far can the stage move?

The [challenge scorer](https://github.com/christophys/MLM3_Challenges/blob/22869598d4662abd09d95ef509d1f6e68bbcf054/mlm3/zone_axis.py#L38-L40) and [Titan Twin](https://github.com/ben-mengz/EDMORE/blob/aaf8d5f9cf0cb6f18fd68546ea89dbd1fcdcf0ae/vendor/talos-twin/tem_twin3/handlers.py#L901-L924) allow absolute tilts of ±70° in alpha and ±30° in beta. The solver reserves a 1° margin on each axis. The option `--beta-z 10` sets a height difference of +10 µm. The 10° tilt in the challenge README is a displacement example. The alignment score reaches zero at 10 mrad of residual error, about 0.573°.

In a development run on iron oxide at seed 2029, beta went from +2.5538° to +19.7961° in 23 verified steps, the largest 0.861°. The final alpha readback was −10.4723°. The measured height difference was +10.005 µm. After completion, enumeration using the scorer’s lattice and orthogonalized orientation at (1033.21, 96.95) nm gave 145 distinct primitive axes up to index 3. Of these, 38 were reachable within the mechanical limits and none within a hypothetical ±10° on both axes. The nearest pole to the survey start at (0°, +2.5538°) was [0 3 1], equivalent to [0 −3 −1]. Another run at the same seed selected a different grain and ended at beta −0.3956°. A seed fixes the starting conditions. It does not guarantee the same selected grain across runs.

## Tracking and verification

1. Measure alpha height at fixed beta and save an image of the selected particle. Collect 13, 25 or 33 alpha survey patterns, as needed. The controller limits alpha motion to 1° per command during orientation search and verifies the target periodically. Signal loss can trigger an earlier check. A second survey at a tracked beta offset is available if indexing remains inconclusive.
2. Move alpha first. At the start of each beta sweep acquire a wide reference field at 46,000× or lower. Start with at most 0.18° until the height difference is observable. Bound each subsequent step by 1.25° and an estimated shift of 11.5% of the field width. A small residual move may use the entire remaining angle.
3. Correct the change of projection before matching the same wide reference. Confirm a distinct correlation peak across crops where possible. A failed tilt match triggers a return to the last angle, a new measurement and a smaller step. The controller aborts if it cannot verify the return or the XY correction.
4. Fit the signed slope of incremental X displacement against changes in sin β, excluding XY moves. Use readback to estimate stage response, compensate in XY and reimage until the residual is small. Record every measured shift, correction and accepted step in `tracking/travel.json`. Verify the particle at the original search magnification after arrival.
5. Confirm the proposed zone by diffraction. Register the final field at the held angles and compensate the focus by subtracting the fitted height times (1 − cos β) from the objective setpoint. The height fit also contains residual alpha height error, drift and projection error. A short beta baseline makes it less precise.

## Test protocol

Follow the [local setup](../README.md#run-locally) with the pinned Twin and harness. For a faster development run set `TEM_TWIN_FAST=1` before starting the server. In the harness checkout, with the variables from terminal B, run

```powershell
& $python -m mlm3.zone_axis $solution --port 7524 --seed 17400 --beta-z 10 --out ..\runs\tracked-17400
```

The [local results](tracked-tilt.csv) use individual headless Twins with the official `prepare` and `score_sample` calls and seeds 17400 through 17407 in specimen order. The runs overlapped on one computer, so timing includes contention. These are development scores. Fast runs use mesoscopic images. Trial 29560 separately exercised atomic imaging on Au. The official scoring configuration keeps the two axes at the same height.

The uniform batch uses one controller snapshot. Development, stress and pilot rows document earlier iterations, including stopped runs. Keep those groups separate when computing means. Trial numbers are local run identifiers. A failed run contributes zero. Diffraction counts exclude optical calibration and direct-beam verification. `probe_exposures` includes narrow-beam render requests during verification.

For the independent audit, a separate Twin process recorded render centres and field widths in memory and wrote them after the client disconnected. Offline analysis identified the nearest crystal at the first narrow diffraction exposure, checked its identity at subsequent narrow exposures and compared it with the crystal nearest the evaluator's final image centre. The controller had no access to these records. No identity recording was available for the early 19.8° pilot.

`max_wide_offset_pct` is the largest radial distance from the initial crystal centre to the centre of any wide image (field over 1 µm) after the first narrow probe, as a percentage of full field width. It is independent of the controller's own estimated residual. This checks sampled positions. It cannot certify continuous visibility between acquisitions. During mode changes the Twin may render transient narrow previews with the previous projector shift before imaging settings are restored. Those previews do not drive beta motion.

## Uniform batch at +10 µm

All eight runs finished using a fixed-beta diffraction survey. Four needed 13 views and four needed 25. The mean score was **80.17/100**. Median optical-axis error was 0.0068 mrad. Each run saved one HRTEM frame with the fast imaging model. No BM-Ceta exposure exceeded the full-well or damage threshold.

| Specimen | Seed | Survey / total patterns | Beta steps | End beta (°) | Error (mrad) | Focus error (nm) | Points |
|---|---:|---:|---:|---:|---:|---:|---:|
| Au | 17400 | 13 / 17 | 6 | −0.776 | 0.0078 | +5.4 | 84.62 |
| MgO | 17401 | 25 / 28 | 2 | −2.849 | 0.0911 | +2.7 | 85.33 |
| Small MgO | 17402 | 13 / 17 | 5 | +5.213 | 0.0046 | +6.5 | 82.02 |
| Iron oxide | 17403 | 13 / 17 | 13 | +10.720 | 0.0027 | −5.0 | 82.33 |
| Nanotubes | 17404 | 13 / 17 | 5 | −0.676 | 0.3708 | −0.3 | 79.65 |
| ZnO needles | 17405 | 25 / 29 | 6 | +5.992 | 0.0058 | −17.1 | 73.91 |
| Ag prisms | 17406 | 25 / 28 | 3 | +1.212 | 0.0181 | −2.4 | 81.72 |
| Mixed powder | 17407 | 25 / 29 | 3 | −2.895 | 0.0050 | +18.0 | 71.77 |

The batch used 131 wide-field tracking images over 43 accepted beta increments. The largest radial offset observed in the wide fields was 11.87% of full width. Across 238 narrow-beam render requests and eight final checks, the nearest crystal always matched the one identified at the start of that run. The residual after XY compensation was at most 5.58 nm according to registration. This is a controller estimate. The independent largest narrow-probe offset was 8.29 nm.

The study covers one base seed with development feedback on these specimens. Further seeds and atomic imaging across all specimens are needed for a general success-rate estimate. In separate controls, the estimated height difference was −9.971 µm for a −10 µm Au case and −0.019 µm for a shared-height small MgO case. The separate +10 µm atomic Au pilot scored 83.00. Residual focus error still matters, particularly on needles and mixed powder.

## Inspect a sweep

Run the [review script](../experiments/review_tracking.py) from this repository with the sample's tracking folder. The generated HTML is self-contained. Use the arrow keys to compare the field before the step, after tilting and after correction.

```powershell
..\.venv\Scripts\python.exe experiments\review_tracking.py path\to\tracking outputs\review.html
```
