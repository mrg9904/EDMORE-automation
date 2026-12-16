# Au demo and illumination checks

Complete the [Windows setup](../README.md#1-prepare-the-workspace) first. Run the commands below from the repository root. Each experiment starts a dedicated local Titan 300 Twin. The demo uses a JEOL-style display and an English terminal guide.

## Watch a run

Double-click `Watch-Au.cmd` for a live run with Microsoft Edge. Each operation has a five-second viewing interval. Press **Space** to pause or resume, **D** to skip holds during the diffraction scan and **F** to skip all holds. Time and specimen drift continue during viewing pauses.

For a recording without viewing pauses, use the following commands in PowerShell.

```powershell
$python = "..\.venv\Scripts\python.exe"
& $python demo_au/launch.py --record --seed 17350
$run = Get-Content demo_au/record-path.txt
& $python experiments/review_illumination.py $run
```

Open `index.html` for the full replay and `illumination.html` for the C2 comparison in the printed run folder. The latter lets you switch between the two intensities and superimpose the measured disc centres. The physical aperture adjustment minimises the separation of those centres. A separate beam shift then places the illumination on the target.

The demo saves the raw measurements under `outputs/`. The challenge evaluator runs after the controller returns. Only the [controller files](../SOURCES.sha256) are needed for submission.

## Check mode transitions

```powershell
& ..\.venv\Scripts\python.exe experiments/verify_illumination.py --seed 2026
```

This checks eight specimens on a single local Twin. Each run stops before HRTEM setup. Inspect `checks.json` and each specimen's `transitions.json` under the printed output directory. To include the checks in the comparison page, pass one or more such directories after the recording directory to `review_illumination.py`.

## Local observations

In one complete Au run at seed 17350, the fitted beam displacement fell from 173.80 to 0.82 nm with the 150 µm aperture and from 212.81 to 0.07 nm with the 50 µm aperture. The local evaluator reported 93.33/100 for that specimen with no camera flags. Subpixel residuals describe the fitted centres in this simulation.

In a separate check of eight specimens at seeds 2026–2033, four independent Twins each processed two consecutive specimens. All 16 aperture checks passed. Maximum residual beam displacement was 1.23 nm. These checks ended before high-resolution acquisition and supply no eight-specimen score.
