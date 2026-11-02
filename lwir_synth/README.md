# lwir_synth — NAIP → ThermalGen LWIR maps

Implements plan steps M1 (NAIP acquisition) and M3-B (learned translator) of
`LWIR_synthetic_data_plan.md`, in the "translate the map once, render views later" form of §1b.
Output per AOI and style: a georeferenced synthetic-LWIR GeoTIFF aligned with the NAIP mosaic,
so any (pose, altitude) view can later be rendered from both and is registered by construction.

| Script | Does | Memory |
|---|---|---|
| `fetch_naip.py` | STAC query (Planetary Computer), picks the latest NAIP year covering ≥99 % of the AOI, mosaics R,G,B,NIR to a 0.6 m WGS84-UTM GeoTIFF with overviews | ~16 MB per 2048² chunk + 256 MB GDAL cache |
| `translate_thermalgen.py` | 512 px crops at 1 m (→ 256 px model input, as in ThermalGen's STGL training), stride 256, Hann-blended into a uint16 GeoTIFF | ~40 MB host buffer + model on GPU |
| `view_pairs.py` | Side-by-side EO / LWIR-day / LWIR-night patches or whole-AOI overview | < 100 MB; reads ≤ 512 px per panel from overviews |

Outputs (all under `data/lwir_synth/`, gitignored):

```
naip/<aoi>/eo.tif, eo.json                              # NAIP mosaic + source items/year
translated/thermalgen_<model>/<style>/<aoi>/lwir.tif    # uint16, 0 = nodata, 1..65535 = ThermalGen [0,1]
translated/.../lwir.json, lwir_crops.csv                # run metadata (commit, sampler, timing), per-crop seeds
```

## Running on the remote GPU machine

The code is not in Git yet: commit and push `lwir_synth/` (and `tests/test_lwir_synth.py`)
first, or copy the folder over.

```bash
# 1. Code
git clone https://github.com/ManjotSingh08x/SocialDivine.git && cd SocialDivine
git checkout Blastoise
git clone https://github.com/arplaboratory/ThermalGen.git ../ThermalGen
git -C ../ThermalGen checkout 681f8f96be1bb55779b49e10af0a273ff8e74895   # commit this was tested against

# 2. Environment (ThermalGen's own: Python 3.10, PyTorch 2.4, CUDA 12.1) + our geo deps
conda env create -f ../ThermalGen/env.yml
conda activate ThermalGen
pip install -r lwir_synth/requirements-remote.txt

# 3. Sanity checks (seconds)
python -m pytest tests/test_lwir_synth.py -q
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 4. NAIP for the 4 AOIs (downloads ~1-4 GB per AOI temporarily; final eo.tif ~0.5-1 GB each)
python -m lwir_synth.fetch_naip --config lwir_synth/configs/naip_thermalgen.yaml

# 5. Benchmark ThermalGen on a few crops; prints s/crop and projected hours per AOI
python -m lwir_synth.translate_thermalgen --config lwir_synth/configs/naip_thermalgen.yaml \
    --aoi ca_temecula --style day --max-crops 16
python -m lwir_synth.view_pairs --config lwir_synth/configs/naip_thermalgen.yaml \
    --aoi ca_temecula --overview --save data/lwir_synth/check_bench.png

# 6. Full run (4 AOIs x day/night = 8 maps, 1444 crops each), detached from the SSH session
nohup python -m lwir_synth.translate_thermalgen --config lwir_synth/configs/naip_thermalgen.yaml \
    > data/lwir_synth/translate.log 2>&1 &
tail -f data/lwir_synth/translate.log
```

Every step skips work that is already complete, so re-running after an interruption resumes at
the next unfinished AOI/style (an interrupted map restarts from its beginning). Use
`--overwrite` to redo, `--aoi`/`--style` to select, `--device cuda:1` for another GPU.

First model load downloads the checkpoint (XL-2 4.2 GB, L-2 3.1 GB, B-2 1.3 GB) plus
`stabilityai/sd-vae-ft-ema` into the Hugging Face cache; set `HF_HOME` to put it elsewhere.

## Viewing on the laptop

Copy only the finished rasters (about 1 GB per AOI), then view:

```bash
rsync -av --include='*/' --include='eo.tif' --include='eo.json' --include='lwir.tif' --include='lwir.json' \
    --exclude='*' user@remote:SocialDivine/data/lwir_synth/ data/lwir_synth/
python -m lwir_synth.view_pairs --config lwir_synth/configs/naip_thermalgen.yaml --aoi ca_temecula --n 6
python -m lwir_synth.view_pairs --config ... --aoi ca_temecula --centre 485570 3711741 --size-m 300
```

Laptop needs only `numpy rasterio pyproj pyyaml matplotlib` (no torch).

## Knobs and caveats

- **Throughput.** Defaults are the authors' sampler (adaptive `dopri5`, `cfg_scale` 1). If step 5
  projects too many hours, try `sampler.method: euler` with `num_steps: 25-50`, `autocast: bf16`,
  a larger `batch_size`, or `hf_model: xjh19972/ThermalGen-L-2`; compare outputs before
  switching, and record which setting produced which map (it is in `lwir.json`).
- **Effective resolution is ~2 m.** 512 px of 1 m map is shrunk to 256 px for the model, matching
  its training scale. The map is stored at 1 m but carries ~2 m detail: adequate for views from
  ≥ ~400 m altitude (GSD = h / 200 m), blurrier than real frames at 100-350 m. Changing
  `map_gsd_m` to 0.5 gives 1 m detail but feeds the model out-of-distribution scale; ablate,
  don't assume.
- **Seams / tone drift.** Crops are Hann-blended and, with `noise: shared`, overlapping crops
  start from the same latent noise. Whether that removes tone drift is untested; inspect
  overviews, and probe for seams in gate G3.
- **Style.** `day` = ThermalGen dataset index 1 (BosonPlus day), `night` = 2 (BosonPlus night);
  other indices are in `ThermalGen/configs/datasets/*.yml` (1000 = unconditional).
- **Domain.** NAIP is US summer leaf-on imagery; ThermalGen was trained on other regions and
  sensors. Validate against real dev frames (plan G1/G2) before using these maps for training.
- **Licences.** NAIP: public domain. ThermalGen code: MIT; Hugging Face model cards for
  ThermalGen-B/L/XL-2 state `license: mit`. Record both in `LICENSES.md` and declare them.

Smoke-tested on 2026-11-02 (Windows laptop, CPU): NAIP fetch on two 1.2-1.5 km AOIs; the full
translate → blend → GeoTIFF → viewer path with a stub translator; and ThermalGen-B-2 loaded from
Hugging Face and run on 4 crops per style with a 4-step Euler sampler (wiring check only, not
output quality). Not yet run: a GPU run, the XL model, `dopri5`, `cfg_scale > 1`, a full 10 km AOI.
