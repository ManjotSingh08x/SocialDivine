# Running the tile-compression benchmark, step by step

These are the exact steps, from the GeoTIFF on the laptop to the report. The laptop compresses, scp copies the compressed tiles to the Jetson, and the Jetson only reads and decompresses them. Commands are meant to be copied as is. For what is measured, see [README.md](README.md).

Before you start, check you have:

- [ ] the repo venv on the laptop (`docs/dev_setup.md`) and the dev scene at `../jetorin/refdata/reference/dahiser/small_sat_area/PNEO3_acq20260114_dela3b31007.tif`
- [ ] the `tile-compression-bench` branch pushed to GitHub (step 2)
- [ ] SSH from the laptop to `box@white.goose-salary.ts.net`, the clone at `~/SocialDivine` on the Jetson, and about 4 GB free there. `ship_stores.sh` and `pull_results.sh` open several SSH connections, so with password login run `ssh-copy-id box@white.goose-salary.ts.net` once to avoid the prompts
- [ ] the Jetson's sudo password, needed once to set the 15 W power mode

---

## 1. Laptop: install, test, extract (once)

From the repo root (`SocialDivine/`):

```bash
uv pip install -r requirements.txt          # adds rasterio + the pinned codecs
source .venv/bin/activate
pytest tile-compression/tests
python -E -s tile-compression/bench/extract_bands.py \
    ../jetorin/refdata/reference/dahiser/small_sat_area/PNEO3_acq20260114_dela3b31007.tif tile-compression/data
```

The extraction writes `tile-compression/data/pneo_6band.npy` (3.67 GB) and `meta.json`, and takes about 2 min. Check that `meta.json` says `"valid_km2": 19.14…` and `"partial_zero_px": 0`, which means all bands share one nodata mask.

## 2. Laptop: push the branch

Commit `tile-compression/` and push it, so the Jetson gets `run.sh` and the Dockerfile:

```bash
git push -u origin tile-compression-bench
```

## 3. Laptop: smoke run (a few minutes)

```bash
cd tile-compression
SMOKE=1 bash run_laptop.sh       # 2000 x 2000 px window -> data/stores_smoke (~300 MB)
SMOKE=1 bash ship_stores.sh      # scp to the Jetson's ~/SocialDivine/tile-compression/data/stores_smoke
```

Every `result:` line should end in `lossless N/N`.

## 4. Jetson: get the code and run the smoke decode

```bash
ssh box@white.goose-salary.ts.net
cd ~/SocialDivine
git fetch origin tile-compression-bench
git switch tile-compression-bench     # first time: git switch -c tile-compression-bench --track origin/tile-compression-bench
git pull
cd tile-compression
SMOKE=1 bash run.sh
```

What happens:

1. **Checks.** It confirms JetPack 6, Docker and the stores, then switches to 15 W, so **type your sudo password if asked**. It refuses to run if `jetson_clocks` has locked the clocks. It prints the disk the stores are on.
2. It prints `Running in the background; safe to disconnect` and starts showing the log.
3. **`Step 1/2`**: Docker build. The first build pip-installs the three codecs from PyPI.
4. **`Step 2/2`**: one block per store (`[k/256] b1 100m jpegls: …`), then a line with cold random read and decode ms per tile, warm read ms, the whole-map estimate and `lossless N/N`.

Check: every store says `lossless N/N` (lossy codecs: `same as laptop N/N`), and `warm read` is clearly below the cold `read`. If the two are about equal, the page-cache eviction didn't work, and the read times aren't cold.

## 5. Full run

On the laptop, about 2.5–3.5 h with the default codecs (`CODECS_ALL6` without `deflate` saves ~30–40 min). `laptop_all.sh` adds to the latest run by default; `bash laptop_all.sh --clear` deletes old results, stores and smoke runs first (`clean.sh`):

```bash
cd tile-compression
bash laptop_all.sh               # adds the missing codecs/sizes to the latest run (--clear: start over), laptop report
bash ship_stores.sh              # sends only new or changed packs (--full: everything)
```

On the Jetson:

```bash
cd ~/SocialDivine/tile-compression
bash run.sh
```

There are 256 stores: b1 has 16 sizes × 11 codecs, all6 has 16 × 5. With the 2 s cooldown before each, expect about 20–40 min, depending on the disk. **You can disconnect.** To check on it later: `bash run.sh --attach`.

Variations:

```bash
VARIANTS=b1 bash run.sh                      # 1-band stores only
CODECS="zstd-3 lz4" TILE_M="100 50 10" bash run.sh
```

Don't run anything else heavy on the Jetson meanwhile. Other disk or CPU load skews the read and decode times.

## 6. Laptop: get the results and analyse

```bash
cd tile-compression/analysis
bash pull_results.sh box@white.goose-salary.ts.net     # Jetson runs -> analysis/data/
python analyze.py                                      # newest full laptop run + its Jetson run -> analysis/out/
```

`analyze.py` matches the Jetson run to the laptop run whose stores it decoded, using `compress_run` in its `bench_meta.json`. To pick runs by hand: `python analyze.py --laptop ../results/<run> --jetson data/<run>`. Open `analysis/out/report.md` and the plots.

---

## Troubleshooting

| Message | Fix |
|---|---|
| `no …/manifest.json; run ship_stores.sh on the laptop first` | Run step 3 or 5 on the laptop. With `SMOKE=1`, `run.sh` looks in `data/stores_smoke` |
| `…pack: missing or not N bytes (incomplete copy?)` | The scp was interrupted; run `ship_stores.sh` again |
| `power mode is '…', not 15W (the switch may need a reboot)` | `sudo reboot`, SSH back in, run again |
| `clocks are locked … run 'sudo jetson_clocks --restore'` | Run `sudo jetson_clocks --restore` (or reboot), then run again |
| `docker: permission denied` | `sudo usermod -aG docker $USER`, log out and in, or prefix `DOCKER="sudo docker"` |
| Build fails at `pip3 install` | The Jetson needs PyPI access for the first build. Check `pip3 download zstandard==0.25.0` on the host |
| `note: library versions differ from the compress run` | Fine if only numpy differs. A different codec version may decode at a different speed; the hash check still guarantees correctness |
| `WARNING: … tiles did not match the manifest hash` | A corrupted copy; run `ship_stores.sh` again. If it repeats, report it, because the codec isn't lossless there |
| `warm read` ≈ cold `read` | The eviction didn't take effect, e.g. on some network or overlay filesystems. Keep the stores on the Jetson's local disk |
