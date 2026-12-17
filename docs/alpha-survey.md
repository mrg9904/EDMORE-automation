# Fixed-beta diffraction survey

This earlier standalone experiment tested whether alpha tilts alone provide enough diffraction data to predict both stage angles for a low-index zone axis. The experiment stops after prediction. It does not move to the predicted pole, track a beta tilt, acquire HRTEM, or calculate a competition score.

## What changed

The [EDMORE update](https://github.com/ben-mengz/EDMORE/commit/aaf8d5f9cf0cb6f18fd68546ea89dbd1fcdcf0ae) adds an optional height difference B between the two tilt axes. With residual alpha height error z, the geometric terms in the **view origin** are (z − B) sin β in X and z sin α in Y. The additional defocus is B (1 − cos β). The apparent motion of image features has the opposite sign to a change in view origin, subject to the camera rotation. The [official harness](https://github.com/christophys/MLM3_Challenges/commit/22869598d4662abd09d95ef509d1f6e68bbcf054) sets B during preparation, including a reset to zero for default scoring.

The branch measures alpha height at fixed beta with a coarse pair, an optional recheck, a −5° to +5° pair and a reverse verification pair. The old crossed-axis control failed fine registration on Au seed 17350 with B = 10 µm. The two ends of that pair differ by 1.74 µm from the offset alone. With beta fixed, the first alpha-only run had a residual height error of +4.05 nm. Feature height and local topography can still bias the estimate. For example, the two ZnO needle tests had roughly 34 and 36 nm of residual error.

## Protocol

- The official harness sets a random starting pose. Keep its actual beta angle during height measurement, particle search and diffraction. Use the calibrated 150 µm and 50 µm C2 profiles and verify the target before the scan.
- Move alpha in steps of at most 1° during the diffraction survey. Record 25 Flucam patterns from −12° to +12° or from −24° to +24°. The latter exposes every other step. All runs use the Twin's fast two-beam mode. Frame counts exclude optical calibration and direct-beam checks.
- Fit spot positions against known lattices at the measured two-axis readbacks. Apply the existing sparse indexing, geometric refinement and withheld-view checks. The acceptance decision uses measured data. A rejected fit can still have a numerical prediction.
- After return, compare the proposed pair of angles with the reference crystal nearest the final probe centre using the official optical-axis misorientation function. This checks a candidate angle against any allowed low-index axis of that crystal. It cannot certify that the same particle stayed illuminated at every frame or that the closest possible stage move was selected.

## Eight specimens at B = +10 µm

Each column uses all 25 measured patterns. Numbers are the post-run prediction errors in mrad for accepted fits. A dash means the fit was rejected. Each sample has one seed per range. Only the first three rows had the same reference particle coordinates in both runs.

| Sample | Seed | ±12° | ±24° |
|---|---:|---:|---:|
| Au | 2026 | 1.425 | — |
| MgO cubes | 2027 | — | — |
| Small MgO cubes | 2028 | 0.182 | 0.279 |
| Fe oxide | 2029 | — | — |
| Nanotubes | 2030 | — | — |
| ZnO needles | 2031 | — | — |
| Ag prisms | 2032 | 0.128 | 0.131 |
| Mixed powder | 2033 | — | 0.505 |

Both ranges passed the existing checks on **3 of 8** specimens. Fe oxide and nanotubes had ill-conditioned projection fits in both runs. A failure here can reflect limitations of the estimator, the reflections excited along the scan or probe coverage. The trial does not establish which factor dominated.

### Fewer frames and repeatability

- In the same eight ±24° stacks, fitting the central 13 frames (±12°) passed on 2 of 8 specimens. Fitting every other frame (±24°) passed on 3 of 8. These are paired offline subsets of the same acquisitions.
- Four independent 13-frame acquisitions over ±12° passed on 0 of 4 runs. They used Au seeds 17350, 17351 and 2026, and small MgO seed 2028. Three had a candidate that failed confidence checks. The fourth had ambiguous coplanar support.
- On the first Au 17350 run, an offline 13-frame fit gave 0.105 mrad, and the full 25-frame fit gave 0.144 mrad. A fresh run with the same seed selected a different Au crystal and passed at 25 frames with 0.057 mrad. A fixed seed alone does not force particle identity.
- Across all 26 completed surveys, the recorded beta readbacks stayed constant and the camera log reported zero overexposure and damage flags. The 26 include repeated Au trials, one B = 0 control and the four 13-frame acquisitions. The separate crossed-axis height control stopped before diffraction.

The [measurement table](alpha-survey.csv) includes all 100 fits, including rejected candidates and offline subsets. Group by run, sample and seed for one acquisition. The number of frames used by a fit can differ from the number acquired.

## Reproduce a trial

Use the two official revisions linked above with the Python environment in the [setup instructions](../README.md). From the parent directory of the three repositories, start a dedicated simulated Titan in one PowerShell terminal.

```powershell
$python = "$PWD\.venv\Scripts\python.exe"
$env:TEM_TWIN_INSTRUMENT = "titan_3217"
$env:TEM_TWIN_FAST = "1"
$env:TEM_TWIN_LEAN = "1"
Set-Location .\EDMORE\vendor\talos-twin
& $python -m tem_twin3 --headless --no-workbench --host 127.0.0.1 --web-host 127.0.0.1 --port 7524
```

After the Twin reports ready, use a second terminal in the same parent directory.

```powershell
$env:EDMORE = "$PWD\EDMORE"
$env:PYTHONPATH = "$PWD\MLM3_Challenges"
& .\.venv\Scripts\python.exe .\EDMORE-automation\experiments\verify_alpha_survey.py --port 7524 --sample Au_on_holey_carbon --seed 17350 --beta-z 10 --span 12 --frames 25 --out .\runs\au-alpha-17350
```

Choose a fresh output directory each time. The verifier writes the measured angles to `survey.json`, decisions to `fits.json` and post-run checks to `audit.json`. Only the verifier receives the imposed beta-axis height. See [the full controller](tracked-tilt.md) for the subsequent end-to-end tests.
