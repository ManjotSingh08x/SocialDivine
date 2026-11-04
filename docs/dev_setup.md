# Our development setup

How we develop and test on our own hardware. For the organizers' evaluation environment, see [evaluation_environment.md](evaluation_environment.md).

## Jetson

- **Board:** NVIDIA Jetson Orin NX 16 GB, JetPack 6 (L4T R36), Docker with the NVIDIA container runtime. This matches the evaluation hardware.
- **Access:** host `white`, user `box`, reachable over Tailscale as `box@white.goose-salary.ts.net`.
- **Power: always the 15 W mode.** Never use `jetson_clocks` or any other overclocking. Benchmark scripts check this and refuse to run otherwise.
- **Thermals:** the GPU idles at about 57 °C. Any "wait until cool" threshold must be at least about 60 °C, or it will never be reached.

## Workflow

1. Develop and test on the laptop, in the repo's single Python 3.10 venv (the evaluation stack's version). Set it up once from the repo root:
   ```bash
   uv venv --python 3.10 .venv
   uv pip install -r requirements.txt   # all tools' laptop-side requirements + pytest
   source .venv/bin/activate
   ```
   When a tool's `analysis/requirements.txt` changes, re-run the `uv pip install` line. `.venv/` is git-ignored.
2. Push to the private GitHub repo `ManjotSingh08x/SocialDivine`.
3. On the Jetson, run `git pull`. The clone uses a read-only SSH deploy key, so no token prompts.
4. Run the tool on the Jetson. Its `run.sh` / `run_eval.sh` can run in the background, and `--attach` reconnects after an SSH drop.
5. Copy results to the laptop with the tool's `analysis/pull_results.sh box@white.goose-salary.ts.net`, then analyse there.

## Repository map

| Path | What |
|---|---|
| `random-input-profile/` | Encoder benchmark: the candidate encoders at batch 1 on random input, run in Docker on the Jetson. Runbook: `random-input-profile/RUN_ON_JETSON.md` |
| `pipemon/` | Low-overhead pipeline monitor: a C daemon on the Jetson host plus a Python shim. Measures per-component memory, startup time, latency and disk |
| `tile-compression/` | Lossless compression of the satellite map vs tile size (1 km to 10 m): sizes and compression time on the laptop, cold disk read + decompression time on the Jetson. Runbook: `tile-compression/RUN_ON_JETSON.md` |
| `encoder_benchmark/` | The original encoder-latency example, kept unchanged |
| `geoloc/`, `plan.md` (branch `Blastoise`) | Geo-localisation pipeline: config, tiling, descriptor store, retrieval, contracts. Design decisions are the ADRs in `plan.md` |
| `docs/` | This documentation |

Each tool is self-contained in its own folder, with no imports or shared scripts across folders.
