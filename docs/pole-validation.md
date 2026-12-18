# Does a diffraction fit determine the destination?

The **v68** snapshot adds one check to [v67](generalization.md). It asks whether the same measured reflections support another reachable zone axis. The direct comparison below uses new specimen seeds. Every score includes time and zeros. The [v70 arrival check](harmonic-validation.md) is evaluated separately.

## Direct comparison with the published baseline

| β height | Pairs | Baseline | v68 | Change | Positive runs | 95% interval for Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 µm | 32 | 75.52 | 73.53 | -1.98 | 30 → 28 | [-6.87, +2.90] |
| +10 µm | 32 | 68.61 | 78.11 | +9.50 | 28 → 30 | [+4.13, +19.68] |
| Both | 64 | 72.06 | 75.82 | +3.76 | 58 → 58 | [-0.16, +8.91] |

Each height has four new base seeds. Each group includes all eight specimens. Both controllers used isolated mesoscopic Twins. Runs entered the queue in alternating order within pairs. The 95% percentile intervals are descriptive. They resample the eight-specimen groups 10,000 times within height. The machine ran other simulations concurrently.

The score rose in 56 pairs, fell in 4 and tied in 4. There were 2 gains from zero and 2 losses to zero. The first illuminated crystal coordinates agreed on 48 starts. On the 56 pairs with two positive scores, mean time changed from 442.2 to 341.0 s, mean optical-axis error from 0.1532 to 0.0625 mrad and mean saved offset from 4.88 to 1.34 nm.

| Specimen | Baseline | v68 | Δ points | Positive runs | v68 median mrad | v68 median saved offset (nm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Au | 83.47 | 85.91 | +2.45 | 8 → 8 | 0.0295 | 0.38 |
| MgO cubes | 60.65 | 71.74 | +11.09 | 6 → 7 | 0.0318 | 0.92 |
| Small MgO | 71.92 | 74.75 | +2.84 | 7 → 7 | 0.0037 | 0.81 |
| Iron oxide | 52.06 | 64.38 | +12.32 | 5 → 6 | 0.0250 | 1.47 |
| Nanotubes | 69.40 | 77.91 | +8.51 | 8 → 8 | 0.1048 | 1.27 |
| ZnO needles | 86.33 | 87.57 | +1.24 | 8 → 8 | 0.0161 | 2.63 |
| Ag prisms | 72.56 | 81.46 | +8.89 | 8 → 8 | 0.0059 | 1.44 |
| Mixed powder | 80.12 | 62.85 | -17.27 | 8 → 6 | 0.0252 | 1.28 |

## What changed after the primary study

The official command with seed 2026 and a +10 µm beta height returned zero on Au with v67. The final offset was just 0.60% of the field, but the reported misorientation was **34.8133 mrad**. Four indexed directions lay in one reciprocal plane. Two assignments explained the same data and predicted stage targets about 34.5 mrad apart in the two-angle coordinate system. A small projection residual could not exclude the wrong target.

[alpha_index.py](../alpha_index.py) chooses a well-separated pair among the assigned reciprocal vectors and compares their squared lengths and dot product with the public lattice. Each alternative must map every assignment to an allowed reciprocal vector with a proper rotation. If a valid alternative would take the optical axis to a different direction, the controller requests more evidence. Equivalent assignments that give the same direction require no extra view. This tests geometric ambiguity in an indexed set. It cannot remove all mixed-phase errors or compensate for illuminating the wrong particle.

On the v68 official repeat, the fit was ambiguous after 7, 9, 11 and 13 survey views. View 15 provided support from a fifth direction. Total diffraction frames changed from 17 to 19. The final error was **0.4092 mrad** and the score was **86.15**. The first two runs below independently returned to the same Au coordinates. They are diagnostics selected after the failure.

| Specimen | Seed | β offset (µm) | Ambiguous at | Survey | All DP | mrad | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Au on holey carbon | 2026 | 10 | 7 9 11 13 | 15 | 19 | 0.1321 | 86.96 |
| Au on holey carbon | 2026 | 10 | 7 9 11 13 | 15 | 19 | 0.0760 | 87.46 |
| Au on holey carbon | 413240 | 20 | 7 9 11 | 13 | 20 | 0.0060 | 85.59 |
| FeOx core shell | 630123 | 10 | 9 11 13 | 21 | 25 | 0.0169 | 82.94 |
| needles on holey | 170055 | 10 | — | 21 | 27 | 0.0329 | 87.98 |
| needles on holey | 141045 | 20 | 7 | 13 | 20 | 0.0060 | 88.79 |
| needles on holey | 463575 | 0 | 9 11 13 15 | 17 | 24 | 0.0084 | 88.86 |
| MgO cubes on lacey | 2027 | 10 | — | 13 | 20 | 0.0041 | 87.92 |
| needles on holey | 513425 | 10 | 7 | 21 | 30 | 0.0046 | 87.95 |
| needles on holey | 536855 | 10 | 11 13 | 15 | 21 | 0.0055 | 88.24 |
| needles on holey | 516595 | 10 | 13 | 17 | 23 | 0.0087 | 65.88 |

The last three rows repeat starts selected by replay. Of 303 positive v67 surveys, the archived Flucam frames reproduced the original phase and tilt estimate in all 303 with the new check disabled. Enabling the check on that same evidence left 300 fits unchanged, requested further evidence in 3 cases and selected another fit in 0. Replay evaluates the recorded input to the final index fit. It cannot establish how new exposures or elapsed time would have changed a live run.

## How often did the check matter on fresh starts?

The separate v67 to v68 comparison used four more base seeds, two per height. It had **32 pairs**. Means were **83.12 and 81.36**, with 32 and 31 positive scores. The paired interval for the mean change was [-4.88, +1.36] points. The alternative-pole check requested more evidence in 2 of the 32 v68 runs here and 4 of the 64 above. The two panels have different earlier versions. Only the smaller comparison isolates the code change. Noise, stage drift, target selection and load still differ between runs.

The two versions scored on the same initial crystal coordinates in 22 of the 32 pairs. The mean difference in that descriptive subset was +0.60. Of the 1 pairs that went from positive to zero, 0 had matching initial crystal coordinates and 0 showed the new ambiguity flag. Flag counts below refer to logged survey decisions. Other stopping conditions can also require more views.

For the 96 new v68 runs across these two panels, 89 returned positive scores and 89 kept the same closest crystal at every narrow exposure, save and scoring check. Of 469 accepted beta increments, 434 had wide-field evidence and 35 had direct high-magnification checks. The maximum absolute beta readback was 12.305° and the largest adjacent change 1.2500°. BM-Ceta recorded 2,633 acquisitions and 10,532 native frames with zero overexposure and zero damage-risk flags. These checks apply to this Twin.

### Fresh runs with an ambiguity flag

| Specimen | Seed | β offset (µm) | Ambiguous at | Survey | All DP | mrad | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MgO Au ZnO powder | 575747 | 10 | 9 | 21 | 27 | 0.0293 | 81.85 |
| Au on holey carbon | 153130 | 0 | 11 13 | 15 | 19 | 0.2452 | 85.62 |
| needles on holey | 408765 | 0 | 9 | 11 | 18 | 0.0045 | 88.41 |
| Au on holey carbon | 883520 | 10 | 7 9 | 13 | 20 | 0.0135 | 85.56 |
| needles on holey | 890865 | 0 | 11 13 | 25 | 32 | 0.0041 | 87.95 |
| Au on holey carbon | 471010 | 10 | 9 11 13 15 | 25 | 29 | 0.0129 | 82.64 |

### Zero scores in the 96 fresh v68 runs

| Specimen | Seed | Mode | β offset (µm) | Zero score |
| --- | ---: | ---: | ---: | ---: |
| MgO Au ZnO powder | 153137 | meso | 0 | ValueError('Original target not verified at final angle') |
| MgO cubes on lacey | 408761 | meso | 0 | WeakField('Original particle could not be registered') |
| FeOx core shell | 316363 | meso | 0 | UnreliableZone('No two independent opposite pairs') |
| FeOx core shell | 509163 | meso | 10 | UnreliableZone('No two independent opposite pairs') |
| MgO small cubes | 509162 | meso | 10 | UnreliableZone('Neither survey determined a reliable target') |
| MgO Au ZnO powder | 765927 | meso | 0 | TargetLost('Particle and field registrations disagree') |
| MgO Au ZnO powder | 805817 | meso | 0 | UnreliableZone('No two independent opposite pairs') |

## Unmodified challenge command

| Base seed | Mode | β offset (µm) | Baseline | v67 | v68 | Positive runs of 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026 | auto | 0 | 73.72 | 77.45 | 67.47 | 8 → 8 → 7 |
| 2026 | meso | 0 | 68.44 | 85.58 | 85.51 | 7 → 8 → 8 |
| 2026 | meso | 10 | 68.67 | 64.50 | 85.32 | 7 → 6 → 8 |
| 949530 | auto | 0 | 62.35 | 77.60 | 78.23 | 7 → 8 → 8 |

Each block uses a new headless Titan 3217 Twin for all eight specimens in official order. The automatic setting allows atomic HRTEM. The fast setting uses mesoscopic frames. All 96 CLI evaluations had zero overexposure and damage-risk counts. Versions started together in each of two groups, seed 949530 with automatic resolution and seed 2026 with mesoscopic rendering at zero offset. The other runs started in separate waves with different load. Comparisons of elapsed time across these runs have that limitation. The Au failure at +10 µm motivated the change. That specific input is a regression case.

### Zero scores in the v68 CLI series

| Specimen | Seed | Mode | β offset (µm) | Zero score |
| --- | ---: | ---: | ---: | ---: |
| MgO Au ZnO powder | 2033 | auto | 0 | TargetLost('Particle and field registrations disagree') |

## Reproduce the summaries

| Item | Version | Runs | Role |
| --- | ---: | ---: | ---: |
| [Primary](generalization.md) | Baseline and v67 | 576 | Original comparisons and offset sweep |
| [Direct](direct-comparison.csv) | Baseline and v68 | 128 | 64 new pairs |
| [Indexing](pole-validation.csv) | v67 and v68 | 64 | 32 new pairs |
| [Diagnostic](pole-validation.csv) | v68 | 11 | 8 targeted and 3 rechecks |
| [Survey replay](indexing-replay.csv) | v67 | 303 | Existing positive surveys, no new runs |
| [Official CLI](pole-command.csv) | v68 | 32 | Four series of eight |
| [Previous CLI](official-comparison.csv) | Baseline and v67 | 64 | Same four settings per version |

Run `python experiments/compare_generalization.py` to check the input plans and recompute the changes. Run `python experiments/review_generalization.py` to inspect the matched starts. The original and follow-up plans have disjoint specimen seeds. The controller used images and AutoScript readbacks. The instrument logs, identity checks, exposure totals and final scores were reviewed separately after each run.

- Frozen v68 controller manifest digest · `a50718b42c7d780e5af41cec0935cca0175919dec837f0efe4344907d78dcd49`
- Baseline versus v68 input digest · `fbfaa35930fc1131a4fb08facb7ca5ef5eb81c6b11e3b1e174574e6b7f61faa2`
- v67 versus v68 input digest · `4f75e33beab786fd7b55e2f673980a34aa59c67daac173965d4d67846756f1f0`
