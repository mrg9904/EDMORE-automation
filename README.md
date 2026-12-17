# AutoZoneAxis

**AutoZoneAxis_betatilt experiment** · The controller estimates orientation at fixed beta, predicts particle motion from measured displacement and verifies each beta step in a wide field. At the final tilt a pair of Flucam images measures signed defocus independently of the height model. See [the optimization study](docs/optimized-tilt.md), [initial tracking tests](docs/tracked-tilt.md) and [fixed-beta survey](docs/alpha-survey.md).

**Autonomous nanoparticle search and zone-axis alignment on the EDMORE Titan 300 digital twin.**

ML in Microscopy Hackathon 3 · [Challenge 3.11](https://github.com/christophys/MLM3_Challenges/tree/22869598d4662abd09d95ef509d1f6e68bbcf054/tem_zone_axis) · Hanyu Fu

The controller finds an isolated particle, measures its orientation from nano-beam diffraction, tilts the stage to a low-index zone axis and records an HRTEM image. It uses one entry point for all eight specimens. Decisions use AutoScript readbacks, the specimen name, known lattice data and acquired images. The evaluator runs separately.

**Current controller** · Calibrates the 150 µm and 50 µm C2 apertures separately, keeps beam tilt and condenser stigmation across mode changes, and checks the original target if diffraction disappears. [Run the Au demo and inspect C2 alignment](demo_au/README.md).

**Historical benchmark** · [release01](https://github.com/mrg9904/EDMORE-automation/tree/81fb07a08a7666f1e852e52fb63164cc73251fcd) averaged 91.25/100 across 128 local evaluations. The gallery and [benchmark data](docs/benchmark.md) below refer to that version.

| Au nanoparticles | MgO cubes | Small MgO cubes | Fe oxide core–shell |
|:---:|:---:|:---:|:---:|
| ![Au on holey carbon](docs/images/Au_on_holey_carbon.png) | ![MgO on lacey carbon](docs/images/MgO_cubes_on_lacey.png) | ![Small MgO cube](docs/images/MgO_small_cubes.png) | ![Iron oxide particle](docs/images/FeOx_core_shell.png) |
| **Carbon nanotubes** | **ZnO needles** | **Ag nanoprisms** | **Mixed powder** |
| ![Nanotube specimen](docs/images/nanotubes_on_lacey.png) | ![ZnO needle](docs/images/needles_on_holey.png) | ![Ag nanoprism](docs/images/Ag_nanoprisms.png) | ![MgO, Au and ZnO powder](docs/images/MgO_Au_ZnO_powder.png) |

*Simulated HRTEM acquisitions, full field of view. Scale bars are 10 nm. [Image selection and display settings](docs/benchmark.md#image-gallery).*

## How it works

```mermaid
flowchart TD
    P["Pre-align illumination and the diffraction origin"] --> A["Measure eucentric height from paired tilt images"]
    A --> B["Centre the 150 µm C2 aperture and select a target"]
    B --> C["Centre the 50 µm aperture and verify the probe on the target"]
    C --> D["Test the fit after nine fixed-beta Flucam views"]
    D --> E{"Is the orientation supported by the data?"}
    E -->|Yes| F["Step alpha, track and recentre at each beta step, then verify diffraction"]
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

The following PowerShell commands use 64-bit Python 3.11, Git and three sibling checkouts. Start in their parent directory.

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
$solution = "$PWD\EDMORE-automation\zones_solution.py"
Set-Location .\MLM3_Challenges
& $python -m mlm3.zone_axis $solution --port 7524 --samples MgO_small_cubes --seed 2026 --out ..\runs\practice
```

Append `--beta-z 10` for a 10 µm beta-axis height difference. The official default is zero. For all eight specimens, restart the Twin for a clean initial state and run the following command from the same terminal B.

```powershell
& $python -m mlm3.zone_axis $solution --port 7524 --seed 2026 --out ..\runs\all-2026
```

The harness reports fractions. Multiply a sample's `score` by 100 for points. **For practice, read `runs[0].score` in `result.json`.** The overall score always averages eight slots, with zero for each omitted specimen. Use a new output directory for each evaluation.

## Entry point and artifacts

Submit [`zones_solution.py`](zones_solution.py) as the entry point and keep the other 23 modules listed in [SOURCES.sha256](SOURCES.sha256) beside it. The harness calls `run(microscope, sample, out_dir)` after loading the specimen. The function returns an `images` list and orientation metadata.

| File within the sample directory | Contents |
|---|---|
| `hrtem.npy` | Unmodified 2D detector array, readable with `numpy.load` |
| `frame.json` | Pixel size in nm, magnification, camera settings and timing |
| `height.json` | Paired-tilt height measurements |
| `apertures.json`, `c2-150.npy`, `c2-50.npy` | C2 drive positions, measured beam walk and raw Flucam frames |
| `probe/checks.json` | Target registration, probe footprint and direct-spot verification |
| `tracking/` | Wide-field tracking images, stage readbacks, registration, XY moves and beta-height estimates |
| `focus_discs.npy`, `focus.json` | Flucam focus pair, fitted radii and acceptance decision |
| `series/`, `zones.json` | Diffraction frames, measured angles and indexing decisions |
| `orientation.json` | Stage target, registration and drift estimates |

The evaluator writes `result.json` one level above the sample directories. The raw arrays and local run directories stay outside this repository.

## Tests

From the project checkout, with the virtual environment created above, run the offline suite without starting a Twin.

```powershell
..\.venv\Scripts\python.exe -m pytest -q tests
```

The tests cover image registration, height estimation, optical calibration, weak reflections, indexing, drift tracking and checks on the release files. The practice command above exercises the complete acquisition path.

## Acknowledgements

The [EDMORE team](https://github.com/ben-mengz/EDMORE) provides the digital twin. [MLM3 Challenges](https://github.com/christophys/MLM3_Challenges) provides the evaluation harness. The MgO alignment path draws on [Zhang et al., Ultramicroscopy 211 (2020), 112941](https://doi.org/10.1016/j.ultramic.2020.112941) and [Raven-Yan/Zones](https://github.com/Raven-Yan/Zones). See the [Zones MIT notice](third_party/Zones-LICENSE.txt) for the upstream terms.
