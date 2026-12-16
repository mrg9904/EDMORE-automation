# Local benchmark · release01

The controller averaged **91.25/100** across 128 local evaluations on the Titan 300 (3217) digital twin. All 128 returned an image and received a nonzero score. The evaluator reported zero BM-Ceta overexposure flags and zero damage-risk flags. These observations apply to this run series only.

[Download the per-run CSV](benchmark.csv) · [Read the benchmarked algorithm](https://github.com/mrg9904/EDMORE-automation/blob/81fb07a08a7666f1e852e52fb63164cc73251fcd/ZONES.md) · [Run release01](https://github.com/mrg9904/EDMORE-automation/blob/81fb07a08a7666f1e852e52fb63164cc73251fcd/README.md#run-locally)

## Results by specimen

Each specimen has 16 runs. Scores are arithmetic means on a 100-point scale. The other statistics are medians, pooled across runs in the last row. Click a specimen name to open the simulated HRTEM image.

| Specimen | Score | Optical error (mrad) | Offset (% of field) | Orientation frames | Time (s) | Gallery seed |
|---|---:|---:|---:|---:|---:|---:|
| [Au_on_holey_carbon](images/Au_on_holey_carbon.png) | 92.19 | 0.0229 | 3.03 | 13.5 | 134.7 | 17350 |
| [MgO_cubes_on_lacey](images/MgO_cubes_on_lacey.png) | 92.45 | 0.0097 | 4.39 | 12 | 127.5 | 83511 |
| [MgO_small_cubes](images/MgO_small_cubes.png) | 92.34 | 0.0604 | 3.96 | 6 | 123.2 | 91422 |
| [FeOx_core_shell](images/FeOx_core_shell.png) | 90.81 | 0.0186 | 3.84 | 18 | 153.6 | 20303 |
| [nanotubes_on_lacey](images/nanotubes_on_lacey.png) | 88.59 | 0.0418 | 3.22 | 18 | 178.9 | 94454 |
| [needles_on_holey](images/needles_on_holey.png) | 89.50 | 0.0099 | 11.38 | 16 | 193.2 | 68625 |
| [Ag_nanoprisms](images/Ag_nanoprisms.png) | 92.19 | 0.0019 | 6.31 | 18 | 134.9 | 33596 |
| [MgO_Au_ZnO_powder](images/MgO_Au_ZnO_powder.png) | 91.91 | 0.0135 | 6.42 | 11 | 124.9 | 91427 |
| **All 128 runs** | **91.25** | **0.0119** | **4.64** | **18** | **136.2** | |

The median of 18 orientation frames hides substantial variation. The recorded range was 5–93 frames. The lowest score was 80.13 for a nanotube at seed 36164. The optical-axis error there was 1.2292 mrad. Weak reflections and competing fits can still limit alignment.

## What the metrics mean

- **Optical error** is the evaluator's angle between the optical axis and the closest eligible low-index crystal direction. The scoring routine uses a normalized rotation and grants full angular credit at zero.
- **Offset** is the distance between the centre of the evaluator's fresh check frame and the nearest eligible crystal centre, divided by field width. The evaluator acquires this frame after the controller returns. Drift, a post-readout image-shift adjustment and the selected object can make the metric differ from an apparent offset in the saved image.
- **Orientation frames** counts the frames logged in `zones.json`. It excludes height, search, initial optical calibration, registration and HRTEM capture.
- **Time** is elapsed controller time measured by the harness. It includes simulator computation and camera readout. Hardware and concurrent jobs affect the score.
- **Defocus error** is signed relative to the scorer's Scherzer reference, in nm. The CSV also includes the selected magnification and camera flag counts.

## Image gallery

The eight [gallery frames](../README.md) come from the stored 1024 × 1024 HRTEM arrays. Each preview displays the full field, averaging 2 × 2 pixels per display pixel and mapping the 0.25th to 99.75th percentiles to grayscale independently. The 10 nm scale bars use the recorded pixel size. Brightness across panels is not quantitative.

For each specimen the example is the eighth observation in ascending score order, except for nanotubes, where the seventh (94454) gives a clearer view. The CSV marks each displayed row with `example=1`. The complete score table includes all runs, including those whose saved frames are harder to interpret.

## Evaluation design

The original primary benchmark used 16 starting seeds. In each block the harness evaluated the eight specimens in its standard order on the same Twin. The seed for specimen index *i* was the starting seed plus *i*. Up to six workers ran separate Twin processes. Each worker used the normal simulation mode, including high-resolution image formation.

```text
17350  20300  33590  34640  36160  43660  62530  63440
68620  79360  82640  83510  83760  87970  91420  94450
```

To repeat a block, use the [release01 revision](https://github.com/mrg9904/EDMORE-automation/tree/81fb07a08a7666f1e852e52fb63164cc73251fcd), start a fresh Twin and use the [all-specimen command](../README.md#3-evaluate-from-terminal-b) with the desired base seed and a new output directory. A single-specimen run can have different stage history. Randomized starts can select the same physical particle more than once. The 128 runs represent 128 starting conditions, with 85 distinct specimen/particle identifiers in the check frames. Performance on a new population may differ.

In separate local checks, 16 serial runs averaged 86.18 with one zero score, and 96 runs with additional grid translations averaged 88.69 with two zero scores. Those checks used different conditions and are excluded from the primary mean and CSV.

## Environment

- Windows x64, CPython 3.11.9, Titan 300 (3217) at 300 kV. [Tested Python packages](../requirements.txt) and the AutoScript client wheels supplied by EDMORE.
- [EDMORE snapshot](https://github.com/ben-mengz/EDMORE/tree/82263a15a1d7be477c970e7fa24680b154ec2aea). The local challenge installation started from [7043f1d](https://github.com/christophys/MLM3_Challenges/tree/7043f1dde98d5efa0c4d75bc4a541c51acc56750) and incorporated the upstream scoring update [61944f0](https://github.com/christophys/MLM3_Challenges/commit/61944f05ee840f854a03db4bc7a3e970e3019c5f). The [scorer](https://github.com/christophys/MLM3_Challenges/blob/61944f05ee840f854a03db4bc7a3e970e3019c5f/mlm3/zone_axis.py) matches Git blob `2988df2dcd3cf8014b8242b23bdedc4ff5ba5e5a`. The setup guide uses the updated upstream commit directly.
- [The release01 manifest](https://github.com/mrg9904/EDMORE-automation/blob/81fb07a08a7666f1e852e52fb63164cc73251fcd/SOURCES.sha256) lists the 18 controller files used by the primary benchmark. Each file was checked against the archived run manifest. Tests and documentation are outside the controller.

### Independent packaging check

A separate Python 3.11 environment ran the released controller with the local official harness on a fresh Twin. For `MgO_small_cubes` at seed 2026 the practice run saved one 830,000× image with 10 orientation frames, 0.00734 mrad optical error, 2.62% check-frame offset and +0.8 nm defocus error. It scored 95.15/100 for that specimen in 74.6 s. This check is excluded from the 128-run benchmark. Camera noise, drift and system load can change subsequent results.
