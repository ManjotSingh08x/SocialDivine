# Latency and memory breakdown (Orin)

Stage-by-stage latency and memory of CAEVL -> DSMAC -> CFOG/RIFT rerank of 128 -> SP+LG on the top 64. The rerank runs
with no time budget, so all 128 are scored. SP+LG runs on every one of the 64, with no deadline, no early stop and no
XoFTR pass. Each candidate is timed as satellite crop render / SP+LG match / geometry check.

    # on the Orin (15 W), code dir = submission/code with its vendored XoFTR/ and MINIMA/
    ./run_lat.sh 40 lat40.csv ~/xo_lat/code ~/xo/real400      # 40 frames spread over altitude -> ~/xo/lat/lat40.csv
    python3 lat_table.py ~/xo/lat/lat40.csv                   # tables: stage latency and memory by altitude band

`LAT_RERANK_N` and `LAT_TOP_K` (environment) change the 128 / 64.

Memory is sampled every 20 ms for each phase (query prepare, CAEVL + cosine, DSMAC, rerank, SP+LG):
- system memory in use (MemTotal - MemAvailable; the Orin's CPU and GPU share it);
- the process RSS;
- the peak torch CUDA allocation.

Some columns are CPU time summed over the rerank's worker threads, so they overlap the rerank wall time: CFOG features,
RIFT descriptors and RIFT matching.
