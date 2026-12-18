# Tracking and alignment on new random starts

This study compares the starting controller with the frozen **v67** snapshot. The [subsequent v68 indexing check](pole-validation.md) is evaluated separately. The 576 trials below use the two original snapshots.

The candidate averaged **80.16/100** in the mesoscopic comparison, up from **68.85** on the [published baseline](https://github.com/mrg9904/EDMORE-automation/commit/fb81bf5b912ba8fa9c03a81e8442e2818b826332). Both averages include every zero. The score uses the elapsed time on this machine. The experiment ran several local Twins concurrently.

## Paired starts

| Experiment | Pairs | Baseline | Candidate | Δ points | Positive runs | 95% interval for Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default · 0 µm | 96 | 68.31 | 80.28 | +11.97 | 81 → 90 | [+5.97, +18.24] |
| Displaced · +10 µm | 96 | 69.39 | 80.04 | +10.65 | 83 → 90 | [+5.01, +17.13] |
| Both heights | 192 | 68.85 | 80.16 | +11.31 | 164 → 180 | [+7.16, +15.75] |

The candidate scored higher on 170 starts, lower on 13 and tied on 9. Of the 192 pairs, 19 gained a positive score and 3 lost one. The two versions chose the same initial crystal coordinates in 148 pairs, with an average difference of +10.23 points. These are descriptive subsets. Motion, detector noise and timing can change which particle is selected.

Each row below combines both heights. Scores include all 24 starts per specimen. Angle and position summaries use positive candidate runs.

| Specimen | Baseline | Candidate | Δ points | Positive runs | Candidate median mrad | Candidate median saved offset (nm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Au | 83.83 | 87.61 | +3.79 | 24 → 24 | 0.0262 | 0.65 |
| MgO cubes | 54.32 | 81.90 | +27.58 | 16 → 23 | 0.0082 | 1.12 |
| Small MgO | 72.61 | 82.54 | +9.92 | 21 → 23 | 0.0046 | 0.51 |
| Iron oxide | 57.64 | 68.76 | +11.12 | 17 → 19 | 0.0139 | 1.25 |
| Nanotubes | 73.11 | 79.58 | +6.47 | 24 → 24 | 0.1245 | 1.53 |
| ZnO needles | 71.88 | 77.83 | +5.95 | 20 → 21 | 0.0139 | 2.17 |
| Ag prisms | 73.09 | 84.29 | +11.19 | 23 → 24 | 0.0018 | 1.03 |
| Mixed powder | 64.31 | 78.74 | +14.43 | 19 → 22 | 0.0133 | 1.04 |

### Where the points changed

Newly successful starts contributed +8.60 points. Newly unsuccessful starts contributed -1.26. Among paired successes, time contributed +2.75, orientation +1.22 and focus +0.0017. Each contribution uses all 192 pairs as the denominator. Rounding of the recorded focus and elapsed time accounts for +0.0041 points. These contributions explain the score change arithmetically. The study changed several parts of the controller at once, so it cannot identify the effect of one change in isolation.

Both versions scored positively on 161 of the same starts. In the subset of 127 that also selected the same initial target, the average score changed by +5.00 points.

| Mean on shared successes | Baseline | Candidate | Change |
| --- | ---: | ---: | ---: |
| Total elapsed time (s) | 384.8 | 294.1 | -90.7 |
| Diffraction and tilt (s) | 225.5 | 136.4 | -89.0 |
| Final imaging interval (s) | 44.7 | 49.7 | +5.0 |
| Profiled client CPU (s) | 7.68 | 7.04 | -0.64 |
| Survey frames | 15.35 | 14.94 | -0.42 |
| All diffraction frames | 18.75 | 21.21 | +2.47 |
| Wide tracking frames | 10.89 | 8.43 | -2.45 |
| Saved offset (nm) | 5.20 | 1.41 | -3.78 |
| Optical alignment error (mrad) | 0.2430 | 0.0771 | -0.1659 |
| Absolute defocus error (nm) | 0.086 | 0.083 | -0.003 |
| Absolute α height error (nm) | 6.03 | 6.01 | -0.02 |

## Automatic resolution

| Experiment | Pairs | Baseline | Candidate | Δ points | Positive runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original atomic block | 16 | 67.15 | 79.73 | +12.58 | 14 → 16 |
| Atomic replication | 48 | 66.96 | 73.85 | +6.89 | 43 → 45 |
| Both atomic blocks | 64 | 67.01 | 75.32 | +8.31 | 57 → 61 |

The first block used one base seed per height. After that study started we reserved another three full base seeds per height, with both controller snapshots unchanged. These smaller samples support a descriptive comparison. We verified atomic detail on all 120 saved frames in these two blocks. This setting changes HRTEM image formation. Diffraction retained the Twin's standard two-beam model.

In positive candidate runs the median fraction of the final imaging interval overlapping Twin render calls was 98.4%. The interval begins at the HRTEM event and ends when the file is saved. This includes the protective Flucam check. Concurrent work can overlap rendering, and this measurement cannot isolate multislice CPU cost. All times remain in the official score.

## Other beta-axis heights

The candidate earned a positive score on 62 of 64 additional mesoscopic trials. The mean across all 64 trials was 83.51 points. Each offset has its own base seed, so the table cannot isolate the effect of height.

| β offset (µm) | Positive runs | Mean score | Confirmed β steps | Median mrad | Median saved offset (nm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| -20 | 8/8 | 84.15 | 58 | 0.0306 | 1.23 |
| -15 | 8/8 | 86.53 | 42 | 0.0258 | 1.05 |
| -10 | 7/8 | 76.99 | 39 | 0.0182 | 0.84 |
| -5 | 8/8 | 85.97 | 42 | 0.0250 | 1.85 |
| +2.5 | 8/8 | 87.01 | 42 | 0.0239 | 0.98 |
| +5 | 7/8 | 75.54 | 32 | 0.0048 | 0.90 |
| +15 | 8/8 | 86.30 | 56 | 0.0045 | 1.17 |
| +20 | 8/8 | 85.55 | 52 | 0.0159 | 0.69 |

The two stops were iron oxide at +5 µm, with insufficient independent opposite reflections, and MgO at −10 µm, with insufficient support for either survey. Both ±20 µm blocks completed in full.

## Post-run checks

The checks below combine the 320 candidate attempts across all panels. They describe the recorded exposures. They cannot establish continuous visibility between exposures.

- **Alpha height.** Of 320 attempts with paired height readbacks, the maximum beta change during measurement was 0.000000°. Median absolute alpha-height error was 4.53 nm in successful runs. The objective lens subsequently controls defocus.
- **Survey and tracking.** 303 of 303 positive runs used one beta setting for all survey diffraction frames. We linked 1469 accepted beta steps to wide-field measurements and 139 fine steps to direct particle images. The largest change between logged beta readbacks was 1.250°. The greatest absolute beta angle was 14.68°. The largest radial offset across 2939 wide tracking frames was 12.46% of field width.
- **Height estimate.** For the 200 successful runs with at least 2° net beta travel and a fitted height, the median absolute difference from the configured offset was 0.024 µm. The 95th percentile was 0.088 µm. Very short moves offer little leverage for this estimate.
- **Target identity.** Among positive runs, 303/303 kept the same nearest crystal at every narrow probe request, the saved image and the later validation exposure. This uses the first diffraction request with a beam radius below 35 nm as the reference. A nearest-coordinate check cannot establish phase purity or distinguish overlapping crystals. In 303 of the successful runs the original target also lay within 25% of the saved field width. The official threshold applies to the later validation image.
- **Zone choice.** The independent angle check covered 303 positive runs, including 111 with a hexagonal cell. Measured from the start of the diffraction survey, 20 choices were more than 0.01 mrad farther away than the closest accessible pole in the evaluator’s particular basis. Using only indices within bounds in all three equivalent basal bases, 0 differed from the nearest distance by more than 0.01 mrad. See the [selection rule](../ZONES.md). The score uses the angle at arrival.
- **Camera.** The candidate logged 8,807 BM-Ceta acquisitions and 35,228 native frames. Across both controllers the log contains 0 overexposure and 0 damage-risk flags. Candidate maxima were 25.00% of full well and 4,999.35 electrons per native pixel per second. These measurements apply to the simulated Titan profile.

## Separate runs with the official command

| Base seed | Mode | β offset (µm) | Baseline | Candidate | Δ points | Positive runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026 | auto | 0 | 73.72 | 77.45 | +3.74 | 8 → 8 |
| 2026 | meso | 0 | 68.44 | 85.58 | +17.14 | 7 → 8 |
| 2026 | meso | 10 | 68.67 | 64.50 | -4.16 | 7 → 6 |
| 949530 | auto | 0 | 62.35 | 77.60 | +15.25 | 7 → 8 |

Each row uses a fresh unmodified Twin per controller, with all eight specimens evaluated sequentially by the unmodified command in the [run instructions](../README.md#run-locally). These runs have different stage histories and processor loads from the isolated trials. They are excluded from the tables above. The [individual results](official-comparison.csv) record their scores, elapsed time and image hashes. The +10 µm command exposed a discrete indexing ambiguity on the Au start and a failed particle confirmation on the larger MgO cubes. Both v67 scores remain zero in this comparison.

## Experimental design and reproduction

1. The [primary experiment](generalization.csv) covers 384 matched mesoscopic runs, 64 additional height tests and 32 automatic-resolution runs. A [separate replication](atomic-replication.csv) adds 96 automatic-resolution runs. We locked the inputs before each block. The combined set uses 40 new base seeds, each supplying all eight specimens in the official order. The seed for specimen index *i* is the base seed plus *i*. No specimen seed overlaps the development series.
2. Each isolated trial uses a fresh Titan 3217 instance. We call the pinned challenge’s `prepare` and `score_sample` and assign zero if the controller stops without an image. The controller receives only AutoScript, the specimen name and the output directory. A passive recorder in the local validation harness stores render times and centres separately. The harness reads camera metrics and saved image metadata after the controller exits, before the evaluator takes its independent check image. Post-run analysis joins these records to the logged readbacks. No truth information enters the controller.
3. We alternated controller order within pairs. The main comparison used 12 workers, and each of the height and atomic blocks used four. These blocks overlapped. The uncertainty intervals resample whole eight-specimen seed groups within each height 10,000 times with paired differences intact. The intervals describe variation across these starts on this local setup. The score decomposition averages all six orders of replacing the time, focus and orientation factors.
4. From the repository root run `python experiments/compare_generalization.py` to check both ordered plan digests and controller identities, reconstruct the pairs and recompute the main tables. Run `python experiments/review_generalization.py` for the interactive comparison. To reproduce an individual input on a fresh Twin, use its specimen name, **specimen seed**, mode and beta height. Allow for noise, drift and elapsed-time variation.

| SHA-256 input | Digest |
|---|---|
| Baseline module list | `88e8a178f17430f091cbafbd3911466d8ae2f0464bc736e65eec43f525fd33c1` |
| Candidate module list | `08989ada499aa9f052e44626f8ace6ea170dcaa9293ba022ab5b8ffe05f22983` |
| Primary input order | `fcd7ec0400885004b809f2cf16b6c8e7a272b0a3b7a774eb8fc9fef7bfa0b4ab` |
| Replication input order | `c8779e8f7044994e6d8d10a4ad6f9638c9da4e3013738dc5930558a13f82205f` |

The module digests cover the bytes of each snapshot’s `SOURCES.sha256`. A row’s `hrtem_sha256` covers the saved detector array. Missing measurements are blank. Trial IDs identify isolated local evaluations, and `initial_target` is a short hash of specimen name and particle coordinates computed after acquisition. The raw image data remains local.
