# GitHub Repo Scope

This lightweight GitHub repo is intended to make `HorizonForgeRepro` portable to another machine without pushing local datasets or large generated artifacts.

## Included

- `src/`
- `scripts/`
- `configs/`
- `docs/`
- `examples/`
- lightweight assets in `assets/`
- top-level planning and implementation markdown files

## Excluded

- `work_dirs/` training outputs, renders, checkpoints, and debug artifacts
- local virtual environments such as `.venv_trafficbots_base/`
- `third_party/` upstream external codebases and heavy vendor trees
- large binary artifacts such as checkpoints, h5 files, tfrecords, pickles, and tarballs

## Notes

- Some workflows in this repo depend on external projects that previously lived under `third_party/`.
- The lightweight GitHub repo is therefore meant to preserve **our code, scripts, configs, docs, and lightweight assets**, not to vendor every external dependency.
- If needed later, the next step is to add a bootstrap document or script that reclones the required third-party repos and reapplies any local patches.
