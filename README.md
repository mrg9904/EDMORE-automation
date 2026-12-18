# ZoneLock — A Diffraction-Guided TEM Autopilot for Nanoparticle Imaging

*In view. On zone. In focus.*

**Hanyu Fu** · ML in Microscopy Hackathon 3 · [Challenge 3.11](https://github.com/christophys/MLM3_Challenges/tree/22869598d4662abd09d95ef509d1f6e68bbcf054/tem_zone_axis) · AutoZoneAxis v70r

ZoneLock finds a nanoparticle, aligns it to a zone axis and records a high-resolution TEM image on the EDMORE Titan 300 digital twin. It indexes nanobeam diffraction patterns to predict the required tilts. During tilt, it uses image shifts to estimate the height difference between the α and β axes and keep the particle centred.

**For judges** · Use [`solution.py`](solution.py) with all 26 Python files in the repository root. The entry point is `run(microscope, sample, out_dir)` for all eight specimens. See [setup and evaluation](#run-locally), [output files](#entry-point-and-artifacts), [algorithm](ZONES.md) and [per-run results](docs/v70r-validation.csv).

With the challenge environment already configured, run this from the `MLM3_Challenges` directory with the repository beside it and a dedicated twin running.

```powershell
python -m mlm3.zone_axis ../EDMORE-automation/solution.py --port 7524 --seed 2026 --out ../runs/zonelock-2026
```

The controller uses AutoScript measurements, the supplied specimen name and known lattice data. Only the independent evaluator has access to the seed, hidden offsets and ground truth. The controller requires no network access or model download during a run.

## v70r results

We ran the official evaluator locally with automatic rendering. Each row uses the same 24 starts across eight specimens, with base seeds 13260108, 42438946 and 57354859. The default places both axes at the same height.

| β height relative to α | Mean score / 100 | Positive scores | Runs needing a second field |
|---|---:|---:|---:|
| 0 µm (default) | **84.38** | 24/24 | 0 |
| −10 µm | 79.28 | 23/24 | 2 |
| +10 µm | 84.01 | 24/24 | 2 |
| All three settings | **82.56** | 71/72 | 4 |

All 72 runs saved an HRTEM image. **69 of 72** finished within 1 mrad of a zone axis and 10 nm of Scherzer focus. No BM-Ceta exposure exceeded the simulated limits. The one zero came from a ZnO needle at −10 µm with a defocus error of 123.9 nm. Scores include failures and elapsed time. The [CSV](docs/v70r-validation.csv) covers the nine completed eight-specimen batches. It excludes partial batches and the separate seed 2026 demonstration.

## How it works

```mermaid
flowchart TD
    P["Pre-align illumination and the diffraction origin"] --> A["Measure alpha eucentric height at fixed beta"]
    A --> B["Centre the 150 µm C2 aperture and select a target"]
    B --> C["Centre the 50 µm aperture and verify the probe on the target"]
    C --> D["Test the fit after seven fixed-beta Flucam views"]
    D --> E{"Is the orientation supported by the data?"}
    E -->|Yes| F["Step alpha, track the target through beta and verify diffraction"]
    E -->|More views needed| G["Extend alpha coverage, then try a tracked beta offset if needed"]
    G --> H["Check reciprocal geometry and reject unsupported fits"]
    H --> F
    F --> I["Measure focus on Flucam, register the target and estimate drift"]
    I --> J["Check illumination and record the BM-Ceta HRTEM image"]
```

See [the method and its assumptions](ZONES.md) for the geometry, the connection to Zones, the camera policy and the fallback paths.

## Run locally

This release targets the simulated Titan 300 (3217) at 300 kV. Use a dedicated local Twin. The procedure moves the stage and changes illumination and detector settings. It has no validation on physical microscopes.

### 1. Prepare the workspace

Use 64-bit Python 3.11, Git and three sibling directories. Start in their parent directory. If you downloaded the code as a ZIP, extract it as `EDMORE-automation` and skip the first clone. For the submitted v70r controller, the SHA-256 of [SOURCES.sha256](SOURCES.sha256) is `454bc54deef3f9411a0bc83eec1bf6c745eac8b2f885c946d542956d8713b62b`. The offline tests verify all 26 modules against this manifest.

```powershell
git clone --branch AutoZoneAxis_betatilt --single-branch https://github.com/mrg9904/EDMORE-automation.git
git clone https://github.com/christophys/MLM3_Challenges.git
git clone https://github.com/ben-mengz/EDMORE.git
git -C MLM3_Challenges checkout --detach 22869598d4662abd09d95ef509d1f6e68bbcf054
git -C EDMORE checkout --detach aaf8d5f9cf0cb6f18fd68546ea89dbd1fcdcf0ae

py -3.11 -m venv .venv
$python = "$PWD\.venv\Scripts\python.exe"
$wheels = (Get-ChildItem .\EDMORE\vendor\talos-twin\wheels\*.whl).FullName
& $python -m pip install -r .\EDMORE-automation\requirements.txt @wheels
& $python -m playwright install chromium --only-shell
& $python -m pip check
```

The [requirements](requirements.txt) cover this TEM workflow and its tests. The EDMORE checkout supplies the AutoScript wheels. Allow several GB of free memory for atomic-resolution frames.

### 2. Start the Twin in terminal A

Run from the parent directory. Leave this terminal open until the evaluation finishes.

```powershell
$python = "$PWD\.venv\Scripts\python.exe"
$env:TEM_TWIN_INSTRUMENT = "titan_3217"
$env:TEM_TWIN_FAST = "0"
$env:TEM_TWIN_LEAN = "1"
$env:TEM_TWIN_WAVE_CACHE = "1"
Set-Location .\EDMORE\vendor\talos-twin
& $python -m tem_twin3 --headless --no-workbench --host 127.0.0.1 --web-host 127.0.0.1 --port 7524
```

### 3. Evaluate from terminal B

Start in the same parent directory. Wait for `Twin ready` in terminal A. For a single practice run use the small MgO cubes.

```powershell
$python = "$PWD\.venv\Scripts\python.exe"
$env:EDMORE = "$PWD\EDMORE"
$solution = "$PWD\EDMORE-automation\solution.py"
Set-Location .\MLM3_Challenges
& $python -m mlm3.zone_axis $solution --port 7524 --samples MgO_small_cubes --seed 2026 --out ..\runs\practice
```

Append `--beta-z 10` for a 10 µm beta-axis height difference. The official default is zero. For all eight specimens, restart the Twin for a clean initial state and run the following command from the same terminal B.

```powershell
& $python -m mlm3.zone_axis $solution --port 7524 --seed 2026 --out ..\runs\all-2026
```

The harness reports fractions. Multiply a sample's `score` by 100 for points. **For practice, read `runs[0].score` in `result.json`.** The overall score always averages eight slots, with zero for each omitted specimen. Use a new output directory for each evaluation.

## Entry point and artifacts

The harness loads [`solution.py`](solution.py) and calls `run(microscope, sample, out_dir)` after preparing the specimen. The returned `images` list contains the path of the unmodified detector array. The controller leaves the column in TEM imaging mode. A repeated run in an occupied output directory uses a numbered subdirectory such as `run-002`.

[Version v70r](solution.py) can start one fresh survey if it loses the target, cannot verify the orientation or encounters the twin's crystal rendering limit. Both fields count towards elapsed time and exposure checks. It accepts a [rapid drift estimate](lens_drift.py) only when two measurements agree. A second unsuccessful field stops the run.

| File within the run directory | Contents |
|---|---|
| `hrtem.npy` | Unmodified 2D detector array, readable with `numpy.load` |
| `frame.json` | Pixel size in nm, magnification, camera settings and timing |
| `attempts.json` | Field history, including any reason for a second survey |
| `attempt-N/height.json` | Paired-tilt height measurements |
| `attempt-N/apertures.json`, `c2-150.npy`, `c2-50.npy` | C2 drive positions, measured beam walk and raw Flucam frames |
| `attempt-N/probe/checks.json` | Target registration, probe footprint and direct-spot verification |
| `attempt-N/tracking/` | Wide-field tracking images, stage readbacks, registration, XY moves and beta-height estimates |
| `attempt-N/focus_discs.npy`, `focus.json` | Flucam focus pair, fitted radii and acceptance decision |
| `attempt-N/series/`, `zones.json` | Diffraction frames, measured angles and indexing decisions |
| `attempt-N/orientation.json` | Stage target, registration and drift estimates |

Here `N` is 1 or 2. The evaluator writes `result.json` one level above the sample directories. The raw arrays and local run directories stay outside this repository.

## Earlier controller studies

These comparisons and the [ZnO and Au demos](demo_au/README.md) document development before v70r. The [fixed-β survey](docs/alpha-survey.md), [initial tracking tests](docs/tracked-tilt.md) and [tracking optimisations](docs/optimized-tilt.md) describe how the controller follows the target during tilt.

The [primary study](docs/generalization.md) compares the published baseline and v67 on matched starts, a sweep of beta height offsets and atomic imaging. The [v68 study](docs/pole-validation.md) adds 64 new pairs against the baseline and 32 against v67. The [v70 study](docs/harmonic-validation.md) separates paired starts, individual validation runs and targeted retries. To check the inputs, recompute the comparisons and build the offline report, run the following commands in the project checkout. No instrument is required.

```powershell
..\.venv\Scripts\python.exe experiments\compare_generalization.py
..\.venv\Scripts\python.exe experiments\review_generalization.py
```

Open `outputs/zone-axis-comparison.html` and select a specimen and seed to compare its initial target, score, image position, angle, time and exposure record. For the [v70 study](docs/harmonic-validation.md), **Paired** compares the baseline and v70 on 16 new starts. **Current** shows separate fresh starts in meso and auto modes without a paired baseline. Zero scores stay in the averages. The tables contain measurements from the local Twin.

To review a completed beta sweep, pass the sample's `tracking` directory from a local attempt. The rings show image-based estimates of the particle centre. Use the arrow keys to inspect the images before and after tilt and after any XY correction.

```powershell
..\.venv\Scripts\python.exe experiments\review_tracking.py ..\runs\all-2026\Au_on_holey_carbon\attempt-1\tracking outputs\tracking.html
```

## Tests

From the project checkout, with the virtual environment created above, run the offline suite without starting a Twin.

```powershell
..\.venv\Scripts\python.exe -m pytest -q tests
```

The tests cover image registration, height estimation, optical calibration, weak reflections, indexing, drift tracking and checks on the release files. The practice command above exercises the complete acquisition path.

<details>
<summary>Historical gallery from release01</summary>

**Historical benchmark** · [release01](https://github.com/mrg9904/EDMORE-automation/tree/81fb07a08a7666f1e852e52fb63164cc73251fcd) averaged 91.25/100 across 128 local evaluations. The gallery and [benchmark data](docs/benchmark.md) below refer to that version.

| Au nanoparticles | MgO cubes | Small MgO cubes | Fe oxide core–shell |
|:---:|:---:|:---:|:---:|
| ![Au on holey carbon](docs/images/Au_on_holey_carbon.png) | ![MgO on lacey carbon](docs/images/MgO_cubes_on_lacey.png) | ![Small MgO cube](docs/images/MgO_small_cubes.png) | ![Iron oxide particle](docs/images/FeOx_core_shell.png) |
| **Carbon nanotubes** | **ZnO needles** | **Ag nanoprisms** | **Mixed powder** |
| ![Nanotube specimen](docs/images/nanotubes_on_lacey.png) | ![ZnO needle](docs/images/needles_on_holey.png) | ![Ag nanoprism](docs/images/Ag_nanoprisms.png) | ![MgO, Au and ZnO powder](docs/images/MgO_Au_ZnO_powder.png) |

*Simulated HRTEM acquisitions, full field of view. Scale bars are 10 nm. [Image selection and display settings](docs/benchmark.md#image-gallery).*

</details>

## Acknowledgements

The [EDMORE team](https://github.com/ben-mengz/EDMORE) provides the digital twin. [MLM3 Challenges](https://github.com/christophys/MLM3_Challenges) provides the evaluation harness. The MgO alignment path draws on [Zhang et al., Ultramicroscopy 211 (2020), 112941](https://doi.org/10.1016/j.ultramic.2020.112941) and [Raven-Yan/Zones](https://github.com/Raven-Yan/Zones). See the [Zones MIT notice](third_party/Zones-LICENSE.txt) for the upstream terms.
