"""Summarise latency_breakdown.py output: stage latency (median / p90 s) and memory (MiB) by altitude band.

    python lat_table.py OUT.csv
"""
import csv, sys, statistics as st
rows = list(csv.DictReader(open(sys.argv[1])))
f = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else 0.0
STAGES = [("query_prepare", "Query prepare (load, north-up)"), ("caevl_encode", "CAEVL encode"),
          ("_cos", "Cosine + NMS over tiles"),
          ("render_dsmac", "DSMAC: disc render (CPU)"), ("dsmac_fft_corr", "DSMAC: FFT correlation (GPU)"),
          ("dsmac_peaks", "DSMAC: peak NMS"), ("dsmac_total", "**DSMAC total**"),
          ("render_rerank", "Rerank: 128 tile renders (CPU, serial)"), ("rr_phase_congruency_gpu", "Rerank: phase congruency (GPU)"),
          ("rr_cfog_features_cpu_sum", "Rerank: CFOG features (CPU, sum over 6 threads)"),
          ("rr_rift_desc_cpu_sum", "Rerank: RIFT descriptors (CPU, sum over threads)"),
          ("rr_rift_match_cpu_sum", "Rerank: RIFT matching (CPU, sum over threads)"),
          ("rr_cfog_ncc_gpu", "Rerank: CFOG NCC (GPU)"), ("rerank_total", "**Rerank total (wall)**"),
          ("coarse_total", "**Coarse total (CAEVL → DSMAC → rerank)**"),
          ("render_fine", "SP+LG: 64 satellite crop renders (CPU)"), ("splg_match", "SP+LG: 64 × match (GPU)"),
          ("splg_geometry", "SP+LG: 64 × geometry check"), ("fine_total_64", "**SP+LG total, 64 candidates**"),
          ("frame_total", "**Frame total**")]
for r in rows:
    r["_cos"] = str(f(r, "coarse_total") - f(r, "caevl_encode") - f(r, "dsmac_total") - f(r, "rerank_total"))
def band(a): return "0-300" if a < 300 else "300-1000" if a < 1000 else "1000-2000" if a < 2000 else ">=2000"
groups = {"all": rows}
for r in rows: groups.setdefault(band(float(r["alt"])), []).append(r)
order = [g for g in ["all", "0-300", "300-1000", "1000-2000", ">=2000"] if g in groups]
print("| stage | " + " | ".join(f"{g} (n={len(groups[g])}) median / p90 s" for g in order) + " |")
print("|---|" + "---|" * len(order))
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
for k, name in STAGES:
    cells = []
    for g in order:
        v = [f(r, k) for r in groups[g]]
        cells.append(f"{st.median(v):.2f} / {q(v, .9):.2f}")
    print(f"| {name} | " + " | ".join(cells) + " |")
per = [f(r, "render_fine") / max(1, int(r["n_cand"])) for r in rows]; pm = [f(r, "splg_match") / max(1, int(r["n_matched"])) for r in rows]
print(f"\nper candidate: crop render median {st.median(per)*1000:.0f} ms (p90 {q(per,.9)*1000:.0f}), SP+LG match median {st.median(pm)*1000:.0f} ms (p90 {q(pm,.9)*1000:.0f})")
crop = [f"{r['wc']}x{r['hc']}" for r in rows]; print("crop sizes (px):", ", ".join(sorted(set(crop))[:12]))
ok = [r for r in rows if r["first_ok_rank"] not in ("", "None")]
print(f"SP+LG accepted within the 64: {len(ok)}/{len(rows)}; first-accept rank median {st.median([int(r['first_ok_rank']) for r in ok]) if ok else '-'}, "
      f"ranks > 16: {sum(int(r['first_ok_rank']) >= 16 for r in ok)}, time to first accept median {st.median([float(r['t_first_ok']) for r in ok]) if ok else 0:.1f} s")
print("rerank pool scored (all 128?):", sorted(set(r["pool_scored"] for r in rows)))

print()
PH = [("prepare", "query prepare"), ("coarse_cos", "CAEVL + cosine"), ("dsmac", "DSMAC"), ("rerank", "rerank (128)"),
      ("fine", "SP+LG (64)")]
r0 = rows[0]
print(f"memory (MiB): Orin idle {r0['mem_sys_idle']}, after loading (map index, models, tile descriptors) "
      f"{r0['mem_sys_loaded']} system / {r0['mem_rss_loaded']} process RSS")
print("| phase | system in use, median / p90 / max | process RSS, median / max | torch GPU alloc, median / max |")
print("|---|---|---|---|")
for k, name in PH:
    s_ = [f(r, f"mem_sys_{k}") for r in rows]; r_ = [f(r, f"mem_rss_{k}") for r in rows]; t_ = [f(r, f"mem_torch_{k}") for r in rows]
    print(f"| {name} | {st.median(s_):.0f} / {q(s_, .9):.0f} / {max(s_):.0f} | {st.median(r_):.0f} / {max(r_):.0f} | "
          f"{st.median(t_):.0f} / {max(t_):.0f} |")
