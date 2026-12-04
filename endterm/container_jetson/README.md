# Jetson container (timed run): NVIDIA Jetson Orin NX 16 GB, 15 W

Everything is inside the image: `code/` (entry point `code/run`, default `FINE_SCHEDULE = "t11"` with `CAEVL`
retrieval + DISK `"epipolar"` + retrained LightGlue `p100` + satellite-on-DEM MAP-PnP), `models/` (CAEVL; DISK
`"epipolar"` + LightGlue `p100`; fallback dev DEM tile), and the Python packages
(including `scipy==1.13.1`). Nothing is downloaded at run time. Models, data and licences: `DECLARATIONS.md`.

## Build (on the Jetson)
```
docker load -i uav-geoloc-base_jp6-arm64.tar.gz     # the specified Jetson base image, if not loaded yet
sudo nvpmodel -m 2                                  # 15 W mode (the timed configuration)
docker build -t team4389:endterm-jetson .           # needs BuildKit (docker buildx); network only during the build
```

## Run
```
docker run --rm --runtime nvidia --network none \
  -v <preprocessed_reference_dir>:/ref:ro -v <input_dir>:/input:ro -v <output_dir>:/output \
  team4389:endterm-jetson /ref /input /output/results.csv
```
- `<preprocessed_reference_dir>`: the artefacts folder written by `preprocessing/run_preprocessing.sh`. It holds
  index, tile descriptors, pyramid and a lossless copy of the map, so nothing else is needed.
- `<input_dir>`: the UAV images and their metadata CSV. The CSV is `metadata.csv`, or the only `*.csv` in the folder.
  Its columns are as in the dev set: `filename, lat_sc, lon_sc, alt, …, cam_fx, cam_fy, cam_cx, cam_cy, …`. The images
  are in `<input_dir>/images/`, or in `<input_dir>` itself.
- Output: `results.csv`, one row per image, in the listed order:
  `filename,status,lat,lon,confidence`. `status` is `match` or `no_match`; a `no_match` row leaves lat, lon and
  confidence empty. Rows are written as they are produced.

Behaviour:
- Images are processed one at a time, in order. Each is answered within 30 s: the pipeline answers by 29.5 s, and its
  supervisor by 29.8 s whatever happens.
- A crashed or hung worker costs only its own image. It is replaced, and the next image is served.
- Each image is answered on its own: no information is carried between images, and file names, order and timing are
  not used.

Latency and memory on the Orin NX at 15 W with the default `T11` pipeline (`CAEVL`, `K=24`, `PYRAMID_IN_RAM = False`,
`MMAP_PAGECACHE_DROP_AVAIL_MB = 5120`, full compressed map):
100 real dev tuning frames (`rand42_tune100`, solo 15 W): mean 7.66 s, max 20.28 s (0 over 30 s, 0 wrong), peak whole-machine
RSS ~7.7 GiB (`~7.6 GiB` minimum free RAM, 0 OOM/NvMap retries/swap). On 4-seed `test400` (1,600 frames): 3,326.2 / 4,000
mean total points (91.3% availability, 0 wrong); on `syn800`: 7,735 / 8,000 (0 wrong).

The mid-term harness protocol is still available: `docker run -i ... --entrypoint /opt/sd/code/run IMAGE serve`.
