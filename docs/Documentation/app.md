# The PhosKinTime app

The PhosKinTime app is a guided page in your browser for the network model, the second way to use PhosKinTime next
to the [command line](cli.md) and the [library](library.md). It runs the same code on the same files.

```bash
pixi run app                                   # = pixi run phoskintime app; workspace: the current folder
pixi run phoskintime app --workspace ~/phoskintime-projects --port 8765 [--no-browser]
python -m networkmodel.app --workspace DIR     # the same, without the command line
```

It prints a link with a session token and opens it in your browser. It serves `127.0.0.1` only and reads and writes
only inside the workspace. Closing it (Ctrl+C) stops a run it started.

## Video tutorial

A complete run on the synthetic example (`phoskintime example`), from creating the project to the bundle download
(1 min 45 s, no sound; the captions are part of the recording; the few minutes of the run's waiting are cut). The
example's values are invented curves, so the fit itself means nothing. Recorded with `tools/record_app_video.cjs`.

<video controls preload="metadata" width="100%">
  <source src="../assets/video/phoskintime-app.webm" type="video/webm">
  <source src="../assets/video/phoskintime-app.mp4" type="video/mp4">
  Your browser cannot play this video: <a href="../assets/video/phoskintime-app.mp4">download it (MP4)</a>.
</video>

## What it does

**Set up and validate.** A project is a folder `<workspace>/<project>/` with `config.toml`, `data/` and `runs/`.
Create it from the synthetic example (invented curves, for trying things out) or from your own files: upload the
kinase network, TF network, MS and RNA CSVs and the KinOpt and TFOpt workbooks into `data/`, or point at files inside
the workspace. Edit the main settings (model family, fit engine, starts, cores, seed, profiles, the data driving TFs without
sites, observation model) and the v0.7.0 [options](global/options_v0_7.md); the app checks that the config stays valid before it saves
it. **Validate** runs `networkmodel.api.validate_inputs`: everything a run would read, checked without fitting.

**Run and monitor.** **Run** starts `python -m networkmodel.runner` for the project's config into
`runs/<name or run-YYYYmmdd-HHMMSS>/`, shows its console log as it runs (`app_console.log`) and its state (running,
finished, failed, stopped) with the exit code. **Stop** ends the run. One run at a time.

**Results and bundle.** For a finished run: the objective, the multistart record (starts, converged, accepted), the
fitted parameters with their identifiability labels, and what the run does not have. **Bundle** writes and checks the
run bundle `<run>/<run name>.pkt.zip` (every run writes it unless run with `--no-bundle`) and downloads it. Plots
and interactive views are in [PhosKinTime-Vis](https://github.com/bibymaths/phoskintime-vis), which reads the bundle.

**Analyses.** The run-based analyses and exports of `phoskintime analyze` / `export` run in the background with their
own log and a stop button: `summary`, `profiles`, `design`, `insights`, `temporal`, `accumulators`, `sbml`, `petab`.
Their options are filled from the run; an analysis is offered only when the run has the files it needs. Outputs go
to `<run>/analysis/<name>/`; `profiles`, `insights` and `temporal` also write into the run folder (as on the command
line). Analyses use the project's current `config.toml`: if you change settings after a run, run the analyses
from the command line with the config.toml the run was started with instead. The workbook and network analyses (`counts`,
`similarity`, `kinopt-tables`, `kinopt-ensemble`, `subnetworks`) are on the command line only.

**Experiments.** On a finished run: inhibit or knock out a kinase, knock down a gene, withdraw the stimulus, a
dose-response or design D5, with bands over the posterior when the run has draws; each runs as
[`phoskintime simulate run`](experiments.md) and its experiment bundle can be downloaded.

## Security

A random token per session (in the link; every request needs it), loopback binding and a loopback-only Host header,
names restricted to letters, digits, `.`, `_` and `-`, every path resolved inside the workspace (no `..`, no absolute
paths, no symlinks out), uploads limited to the known input roles and file types and to `--max-upload-mb` (200),
commands only from fixed registries (the browser never sends a command line), and the response headers of KinOpt's
and TFOpt's apps (strict Content-Security-Policy, no referrer, no framing, no caching). No request log is written,
because the URLs carry the token.
