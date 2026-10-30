# Repository Guidelines

## Project Structure & Module Organization

This repository implements thermal UAV image localisation on an EO satellite map. The data-independent foundation (step 1 of the `plan.md` Section 15 sequence) exists; reference imagery, encoders, preprocessing and target hardware are not yet integrated. Read Section 15 / ADR-012 and Section 16 / ADR-013 of `plan.md` first; later ADRs supersede conflicting earlier instructions. Track progress, assumptions and checks in `WORK_LOG.md`.

The Python package is `geoloc/`: `config.py` (validated settings, level selection, radii, margins), `geometry.py` (metric grids, WGS84 output), `tiling.py`, `store.py` (per-cell shards and manifest), `retrieve.py` (exact cosine and coverage-aware NMS), `contracts.py` (nadir-view and encoder interfaces), `score.py`, `synthetic.py` and `demo.py`. Tests live in `tests/`; central settings in `config.yaml`. Map pyramids (COG), matching, the `localise()` result and the batch entry point are still pending. Thermal preprocessing, encoder training, and final accept/reject calibration are external interfaces. `ProblemStatement.pdf` is supplied locally and ignored by Git.

## Build, Test, and Development Commands

`pyproject.toml` declares dependencies (Python 3.10+). From the repository root:

- `python -m pip install -e ".[dev]"`: install the package and pytest.
- `python -m pytest`: run the test suite.
- `python -m geoloc.demo --config config.yaml --output artifacts/demo`: synthetic storage/retrieval smoke test (random descriptors; plumbing only, not accuracy).
- `make test` / `make demo`: wrappers for the two commands above; require GNU Make, which is not installed on every development machine.

`Dockerfile` is a scaffold: `docker build --build-arg JETSON_BASE_IMAGE=<organisers' image> -t geoloc .`; its default command runs the demo, not the competition `REF_DIR IN_DIR OUT_CSV` entry point, and it has not been built on the target base image. Target deployment is Jetson Orin NX 16 GB, 15 W, with a 30-second per-image limit.

## Coding Style & Naming Conventions

Use four-space Python indentation, `snake_case` for modules and functions, and `PascalCase` for classes. Use explicit coordinate and unit names such as `centre_E`, `centre_N`, and `gsd_m`. No formatter or linter is configured yet.

Keep levels, strides, margins, thresholds, and search budgets configurable. Preserve georeferenced transforms throughout; use metric coordinates internally and WGS84 at output. Version descriptor artifacts against encoder weights and preprocessing configuration.

## Testing Guidelines

Use pytest, naming files `test_*.py`. Prioritise synthetic geometry, shard ownership, radius filtering, map edges, NMS/window coverage, and exact scoring boundaries. No coverage percentage is established. Synthetic EO queries validate geometry and plumbing, not real thermal matching accuracy. Record target-hardware latency separately.

## Commit & Pull Request Guidelines

Existing subjects are `Initial commit` and `adds .gitignore`; no formal convention is established. Use concise, action-oriented subjects. PRs should describe behavior, relevant plan tasks, checks performed, and unresolved data or hardware dependencies. Include visual evidence when changing spatial alignment.

## Data & Evaluation Rules

Keep imagery, weights, indexes, secrets, and generated outputs out of Git using `.gitignore`. Declare public data and model licences. Evaluation must run offline and answer each image independently. Never infer location from filenames or ordering. Implement final-region preparation as a frozen, automatic pipeline.
