# A single row at arrival

The **v70** controller added one more check to [v68](pole-validation.md) in [tracked_zones.py](../tracked_zones.py). Its code runs where the earlier sparse-pattern checks would otherwise stop without two independent pairs. Strong contradictory measurements still stop the run. The new branch does not change target selection, the height measurement or the XY tracker. The [v70r submission](../README.md#v70r-results) adds field recovery and changes drift compensation.

Across the four new mesoscopic base seeds below, v70 averaged **82.63/100**, including the one zero. These 32 inputs include the 16 pairs and 16 additional starts. The separate eight-specimen auto-mode run averaged **76.24/100**. All eight saved images were atomic according to the render logs. The default mesoscopic challenge command on seed 2026 averaged **86.74/100**. These settings and workloads differ.

## Direct comparison with the published controller

The [last comparison](current-comparison.csv) used two additional base seeds. Both endpoints used meso rendering. Adjacent slots ran the same specimen and offset with alternating launch order. Each run had an isolated Twin. The runs shared computing resources and the score includes elapsed time.

| Base seed and β height | Pairs | fb81bf5b | v70 | Δ pts | Positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| 411310 · 0 µm | 8 | 62.12 | 86.64 | +24.52 | 6 → 8 |
| 477570 · +10 µm | 8 | 69.63 | 75.59 | +5.96 | 7 → 7 |
| **0 / +10 µm** | 16 | 65.87 | 81.11 | +15.24 | 13 → 15 |

v70 scored higher in 14 pairs, lower in 1 and the same in 1. The first target coordinates agreed in 13 pairs. Among the 13 pairs where both scored, mean elapsed time changed from 382.6 to 289.9 s, zone error from 0.2517 to 0.0237 mrad and displacement at capture from 5.86 to 1.19 nm. One base seed per height gives a descriptive comparison only.

| Specimen | 0 µm · baseline → v70 | +10 µm · baseline → v70 | +10 µm · v70 auto |
| --- | ---: | ---: | ---: |
| Au | 87.89 → 91.56 | 81.12 → 91.38 | 76.50 |
| MgO cubes | 0.00 → 89.27 | 85.21 → 88.43 | 75.49 |
| Small MgO | 82.92 → 86.07 | 81.11 → 84.13 | 82.03 |
| Iron oxide | 0.00 → 88.05 | 86.28 → 89.01 | 82.06 |
| Nanotubes | 73.58 → 78.35 | 61.68 → 78.40 | 66.57 |
| ZnO needles | 90.91 → 90.63 | 91.24 → 91.99 | 70.49 |
| Ag prisms | 72.76 → 77.54 | 70.42 → 81.37 | 77.60 |
| Mixed powder | 88.87 → 91.64 | 0.00 → 0.00 | 79.17 |

### Auto-mode verification

The [last column](harmonic-atomic.csv) uses a different base seed, 113740, and has no paired baseline. The mean was **76.24/100**, including all zeros, with 8/8 positive. The render log identifies 8 atomic output images. A separate repeat of iron oxide seed 345663 scored 72.62. The extra reversal check was not triggered in this repeat. The post-run target check matched the earlier meso run. The repeat is excluded from the eight-specimen mean. The extra check ran 0 times and passed 0 times across these 25 v70 runs.

## Target tracking and camera records

The isolated v70 tests cover 57 acquisitions from start to finish, including selected repeats and failures. The official command runs had a separate evaluator without the exposure recorder. Of the 53 positive isolated tests, 53 kept the same nearest crystal at each narrow probe exposure, image save and final evaluation. These coordinates are checked only after the controller stops. In 53 of the positive runs, beta was constant during the survey.

The 284 accepted beta steps included 265 wide-field checks and 19 direct high-magnification checks. The largest absolute beta readback was 17.404° and the largest adjacent change was 1.2500°. The controller commands at most 1° per alpha step. High-magnification images are taken at intervals. The maximum accumulated alpha path recorded at an accepted probe check was 15.990°.

BM-Ceta recorded 1,590 acquisitions and 6,360 native frames. The peak charge reached 8.53% of the Twin's well and the peak rate was 1706.5 electrons per native pixel per second. All safety observations refer to the simulator.

## Other fresh specimen starts

v70 scored **84.15/100** on 16 fresh starts, with 16 positive results. A separate run of the unmodified official command scored **86.74/100** on seed 2026. Both use mesoscopic rendering. All scores include time and zeroes.

| Specimen | 606170 · 0 µm | 810310 · +10 µm | 2026 · 0 µm · CLI |
| --- | ---: | ---: | ---: |
| Au | 84.20 | 85.22 | 89.08 |
| MgO cubes | 84.96 | 85.22 | 85.10 |
| Small MgO | 83.94 | 82.90 | 87.55 |
| Iron oxide | 84.12 | 84.16 | 83.53 |
| Nanotubes | 81.97 | 78.71 | 79.77 |
| ZnO needles | 88.12 | 85.39 | 90.94 |
| Ag prisms | 82.98 | 82.64 | 88.00 |
| Mixed powder | 86.16 | 85.68 | 89.94 |
| **Mean** | 84.56 | 83.74 | 86.74 |

The first two columns after the specimen are isolated runs on two new base seeds, one per height. The final column is one continuous official evaluation with all eight samples in sequence. Each specimen seed is the listed base plus its zero-based position in the table. The three columns have different starting conditions and execution loads. They do not estimate an incremental gain over v68. For the larger comparisons, see the [primary](generalization.md) and [v68](pole-validation.md) studies.

## What was tested

Two or more orders of a single row provide a repeatable marker but no second direction. Given an accepted survey and measured harmonics, v70 selects a previously observed nonparallel reflection. Two alpha settings at the arrival beta test the predicted switch in the brighter member of the pair. A broad response may need two additional settings. The instrument then returns to the original pose and checks the initial orders again. See [the method](../ZONES.md).

| Runs | Attempts | Positive | Mean score | New check entered | Check passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh starts | 16 | 16 | 84.15 | 0 | 0 |
| Selected difficult starts, including repeats | 16 | 13 | 67.47 | 7 | 5 |

The 16 selected trials were chosen after inspecting earlier failures. Of 7 actual entries to the new check, 5 passed the diffraction test and 5 resulted in a positive score. The maximum absolute change in alpha from the arrival position to a test observation was 19.446°. The beta readback span was at most 0.000000°. Rotations use the existing image feedback and alpha steps of at most 1°. A test observation may require many small stage movements.

### Earlier zero scores with matching crystal coordinates

| Seed | Specimen | β offset (µm) | Earlier version | Added DP frames | Final mrad | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 345663 | Iron oxide | 10 | v67 | 3 | 0.1105 | 78.07 |
| 335783 | Iron oxide | 5 | v67 | 3 | 0.1211 | 87.98 |
| 316363 | Iron oxide | 0 | v68 | 3 | 0.2539 | 85.61 |
| 316363 | Iron oxide | 0 | v68 | 3 | 0.2675 | 86.05 |
| 420617 | Mixed powder | 10 | v67 | 3 | 0.0595 | 81.97 |

Rows require the same specimen seed, beta offset and initial nearest crystal coordinates, an earlier zero, a successful new check, a positive final score and consistent target identity in the new run. Coordinates were compared after acquisition. An independent rerun can change the noise, drift, measurement history and time.

The table describes 5 runs on 4 distinct starts. Seed 316363 was repeated twice. Selected retries are excluded from the fresh-start means. The new reversal check did not trigger on the 40 fresh meso and auto starts, so they cannot establish an incremental benefit over v68.

### All zero scores

| Sample | Seed | Group | Stop reason |
| --- | ---: | ---: | ---: |
| FeOx core shell | 788653 | selected | UnreliableZone('Minority phase failed the independent reflection check') |
| FeOx core shell | 509163 | selected | UnreliableZone('Broad crossing failed its signed contrast check') |
| MgO Au ZnO powder | 805817 | selected | TargetLost('Particle and field registrations disagree') |
| FeOx core shell | 411313 | current · baseline | UnreliableZone('Neither survey determined a reliable target') |
| MgO cubes on lacey | 411311 | current · baseline | TargetLost('Beam missed the registered position') |
| MgO Au ZnO powder | 477577 | current · baseline | zero credit |
| MgO Au ZnO powder | 477577 | current | zero credit |

Mixed powder seed 477577 is the only zero among the 40 fresh v70 starts above. Its error was 0.0143 mrad and its focus error was 0.2 nm. The final registration used a weak local match after tilt. The offset occupied 28.67% of the image width at capture and 30.63% at evaluation. Both exceed the evaluator's 25% threshold. The same nearest crystal was retained.

No overexposure or damage-risk frames were logged in these 81 evaluations of the simulated Titan 3217. They include 65 runs of v70 and 16 paired baseline runs. The [eight CLI runs](harmonic-command.csv) have a separate table. Raw observations are held locally.

## Reproduction

Run `python experiments/compare_generalization.py` from the project checkout. It verifies the [ordered inputs](harmonic-validation.csv) before reporting the two 16-trial groups. The [tests](../tests/test_harmonic_return.py) check that a missing order, inconsistent angle readback, a collinear candidate or an absent sign reversal cannot confirm the pole.

- Historical v70 manifest digest · `c8fb7438e18018c3154a0dc8cb3c0c249e61e75649bb39d26c4a2178da3cf746`
- Combined input digest · `b441741ae15ec3b48da842edfd93101768aa11189c3058974795a662882f7e02`
- Auto inputs · `f77af470deef9087131afb85acd67f01fb7c1ddec20f03b321c3ca651f8565cf`
- Baseline and v70 pairs · `b9c5d79086b105d2f4e8e2e3a7f370fb6168f028f1433f6b56fbe8dd42439aac`
