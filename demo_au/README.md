# ZnO needle and Au demos

Complete the [Windows setup](../README.md#1-prepare-the-workspace) first. Run the commands below from the repository root. Each experiment starts a dedicated local Titan 300 Twin. The demo uses a JEOL-style display and an English terminal guide.

## Watch a run

Double-click `Watch-ZnO.cmd` for a live ZnO needle run with Microsoft Edge and a separate terminal. It uses seed 911745 and places the beta axis 10 µm above the alpha axis. The controller estimates the height difference from BM-Ceta images. `Watch-Au.cmd` uses seed 17350 with coincident axes. Both use automatic resolution.

Each operation has a five-second viewing interval. Press **Space** to pause or resume, **D** to skip holds during the diffraction scan and **F** to skip all holds. The Twin and the scoring clock continue during the holds. Long pauses can change the drift, target selection and final score. The independent evaluator takes its own image after the controller saves the HRTEM frame.

For ZnO, look for two visible tips in **Search**. The orange circle marks the estimated centre. In **Zone axis**, compare the first small beta move with the later steps corrected by predictive stage motion. The terminal shows the estimated height and the remaining displacement.

Use the paired EDMORE and MLM3 versions from the [project setup](../README.md#1-prepare-the-workspace). If they are stored outside the usual workspace layout, set `AUTOZONE_TWIN_ROOT` to the parent of the two checkouts. The ZnO launcher also recognises the local `.runtime/beta-z` directory.

For a recording without viewing pauses, run the following in PowerShell. Replace `--specimen zno --beta-z 10` with `--specimen au` for gold. Add `--seed 451525` to try a different starting field on ZnO.

```powershell
$python = "..\.venv\Scripts\python.exe"
if (Test-Path ..\.runtime\beta-z\MLM3_Challenges\mlm3\zone_axis.py) {
    $env:AUTOZONE_TWIN_ROOT = (Resolve-Path ..\.runtime\beta-z).Path
}
& $python demo_au/launch.py --record --specimen zno --beta-z 10
$run = Get-Content demo_au/record-path.txt
& $python experiments/review_illumination.py $run
$sample = (Get-Content "$run/run.json" -Raw | ConvertFrom-Json).sample
& $python experiments/review_tracking.py "$run/$sample/tracking" "$run/beta-tracking.html"
```

Open `highlights.html` for selected actions or `index.html` for the complete replay. Both retain the original operation numbers in the terminal history. Click an image to enlarge it. Space and the arrow keys control playback. Each replay is self-contained.

The optional tracking review requires a completed wide-field beta step. It shows the field before the step, after beta tilt and after any XY correction. The target ring comes from registration. In `illumination.html`, toggle the two intensities or overlay the measured disc centres. The aperture adjustment minimises the separation of those centres. A separate beam shift places the illumination on target.

The demo saves the raw measurements under `outputs/`. The challenge evaluator runs after the controller returns. Only the [controller files](../SOURCES.sha256) are needed for submission.

## Check mode transitions

```powershell
& ..\.venv\Scripts\python.exe experiments/verify_illumination.py --seed 2026
```

This checks eight specimens on a single local Twin. Each run stops before HRTEM setup. Inspect `checks.json` and each specimen's `transitions.json` under the printed output directory. To include the checks in the comparison page, pass one or more such directories after the recording directory to `review_illumination.py`.

## Local observations

In one complete Au run at seed 17350, the fitted beam displacement fell from 173.80 to 0.82 nm with the 150 µm aperture and from 212.81 to 0.07 nm with the 50 µm aperture. The local evaluator reported 93.33/100 for that specimen with no camera flags. Subpixel residuals describe the fitted centres in this simulation.

In a separate check of eight specimens at seeds 2026–2033, four independent Twins each processed two consecutive specimens. All 16 aperture checks passed. Maximum residual beam displacement was 1.23 nm. These checks ended before high-resolution acquisition and supply no eight-specimen score.
