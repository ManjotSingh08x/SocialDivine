"""Join the laptop compress run with the Jetson decode run; write a report table and plots (laptop).

Usage: python analyze.py [--laptop RUN] [--jetson RUN] [--out DIR]
  --laptop  a results/<host>_<stamp> folder from run_laptop.sh (default: newest non-smoke run in ../results)
  --jetson  a decode run copied by pull_results.sh (default: newest run in analysis/data made from the
            --laptop run's stores; without one, the report has the laptop columns only)
  --out     default: analysis/out

Writes report.md (one table per variant: tile size x codec), combined.csv (every column of both
runs, Jetson columns prefixed jetson_) and the plots.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
# Categorical slots 1-7 in the reference palette's fixed order (light mode); colour, marker and
# line style follow the codec, so a run with fewer codecs does not repaint the rest. More codecs
# than slots, so the JPEG-LS and JPEG-XL families each share one hue (composite encoding): solid =
# lossless, then dashed / dash-dot / dotted for increasing loss, each with its own marker. Slots
# 3-5 are below 3:1 against the surface: markers, legend and the report tables carry identity too.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                                                      "#008300", "#6250d6")
CODEC_STYLE = {
    "zstd-3": (BLUE, "o", "-"), "zstd-19": (ORANGE, "s", "-"), "blosc2": (AQUA, "D", "-"),
    "lz4": (YELLOW, "^", "-"), "deflate": (MAGENTA, "v", "-"),
    "jpegls": (GREEN, "o", "-"), "jpegls-near1": (GREEN, "s", "--"), "jpegls-near2": (GREEN, "D", "-."),
    "jpegls-near3": (GREEN, "^", ":"),
    "jxl": (VIOLET, "o", "-"), "jxl-d0.5": (VIOLET, "s", "--"), "jxl-d1": (VIOLET, "D", "-."), "jxl-d2": (VIOLET, "^", ":"),
}
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
VARIANT_TITLE = {"b1": "b1 (1 band, Cartosat-like)", "all6": "all6 (6 bands)"}


def latest(dirs):
    return sorted(dirs, key=lambda p: p.name)[-1] if dirs else None


def find_laptop(arg):
    if arg:
        return Path(arg)
    runs = [p for p in (HERE.parent / "results").glob("*_*") if (p / "compress_summary.csv").exists() and not p.is_symlink()]
    runs = [p for p in runs if not json.loads((p / "bench_meta.json").read_text()).get("crop")]
    return latest(runs) or sys.exit("no full (non-smoke) compress run in ../results; run run_laptop.sh or pass --laptop")


def find_jetson(arg, laptop_run):
    if arg:
        return Path(arg)
    runs = [p for p in (HERE / "data").glob("*_*") if (p / "decode_summary.csv").exists()]
    runs = [p for p in runs if json.loads((p / "bench_meta.json").read_text()).get("compress_run") == laptop_run]
    return latest(runs)


def pm(mean, std, fmt="{:.3g}"):
    return f"{fmt.format(mean)} ± {fmt.format(std)}"


def mb(b):
    return f"{b / 1e6:,.1f}"


def counts_table(counts, variant):
    """Possible vs kept tiles per size for one variant."""
    c = counts[counts["variant"] == variant].sort_values("tile_m", ascending=False)
    cols = ["tile", "possible (grid)", "edge tiles", "skipped", "of which padding > threshold", "kept (valid)",
            "kept fully valid", "kept area km²", "valid area covered"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in c.iterrows():
        out.append(f"| {r['tile_m']:g} m ({r['tile_px']:.0f} px) | {r['n_tiles']:.0f} | {r['n_edge']:.0f} | {r['n_skipped']:.0f} | "
                   f"{r['n_skipped_padding']:.0f} | **{r['n_kept']:.0f}** | {r['n_kept_full_valid']:.0f} | "
                   f"{r['kept_km2']:.2f} | {r['coverage_pct']:.1f} % of {r['scene_valid_km2']:.2f} km² |")
    return out


# per-area decode time: ms per tile / tile area (actual side^2), in us per m^2 (= s per km^2).
# Tiles of different sizes cover different ground, so this compares tile sizes for the same area.
PER_AREA = [  # (per-tile ms column prefix, per-area column prefix)
    ("tile_dec_ms", "dec_us_per_m2"),                                  # laptop, in memory
    ("jetson_cold_random_read_ms", "jetson_read_us_per_m2"),           # Jetson, cold disk read
    ("jetson_cold_random_dec_ms", "jetson_dec_us_per_m2"),             # Jetson, decode
    ("jetson_cold_random_total_ms", "jetson_total_us_per_m2"),         # Jetson, cold read + decode (lookup)
    ("jetson_cold_seq_total_ms", "jetson_seq_total_us_per_m2"),        # Jetson, sequential read + decode (streaming)
]


def add_per_area(df):
    """Add <per-area>_mean/_std columns (us per m^2) for every per-tile ms column present."""
    area = df["tile_m_actual"] ** 2
    for src, dst in PER_AREA:
        if f"{src}_mean" in df:
            df[f"{dst}_mean"] = df[f"{src}_mean"] * 1e3 / area
            df[f"{dst}_std"] = df[f"{src}_std"] * 1e3 / area
    return df


def per_area_tables(df, variant, has_j):
    """Tile size x codec tables of decode time per m^2, and the fastest tile size per codec."""
    out = []
    sub = df[df["variant"] == variant]
    codecs = [c for c in CODEC_STYLE if c in set(sub["codec"])]
    cols = [("dec_us_per_m2_mean", "laptop decode")]
    if has_j:
        cols += [("jetson_total_us_per_m2_mean", "Jetson cold read + decode"), ("jetson_dec_us_per_m2_mean", "Jetson decode only")]
    for col, label in cols:
        if col not in sub or sub[col].isna().all():
            continue
        t = sub.pivot(index="tile_m", columns="codec", values=col)[codecs].sort_index(ascending=False)
        out += [f"*{label}, µs per m² (= s per km²); lower is better*", "",
                "| tile | " + " | ".join(codecs) + " |", "|" + "---|" * (len(codecs) + 1)]
        for tm, r in t.iterrows():
            out.append(f"| {tm:g} m | " + " | ".join(f"{v:.3g}" if pd.notna(v) else "" for v in r) + " |")
        best = t.idxmin()
        out += ["", "Fastest tile size per area: " + ", ".join(
            f"{c} {best[c]:g} m ({t.loc[best[c], c]:.3g})" for c in codecs if pd.notna(best[c])), ""]
    return out


def report(df, counts, skip, lap_meta, jet_meta, jet_run_meta, path):
    has_j = "jetson_n_sample" in df
    lines = ["# Lossless tile compression vs tile size", ""]
    lines += [f"- **Compression (laptop):** run `{lap_meta['run']}` on {lap_meta['cpu']}, single-threaded. "
              f"Input `{Path(lap_meta['input']).name}` {lap_meta['shape']} at {lap_meta['gsd']} m/px, "
              f"sha256 `{lap_meta['input_sha256'][:12]}…`. Every kept tile is compressed, and every one is checked lossless."]
    if has_j:
        dev = (jet_run_meta or {}).get("store_device", "?")
        pmode = (jet_run_meta or {}).get("power_mode_after", jet_meta.get("power_mode", "?"))
        lines += [f"- **Decompression (Jetson):** run `{jet_meta['run']}` on {jet_meta['hostname']} ({jet_meta['cpu']}), "
                  f"power mode {pmode}, single-threaded, stores read from `{dev}`. Only a random sample of each "
                  "store's tiles was shipped (column *n sample*). Per-tile read and decode are from the cold random pass: "
                  "the file is evicted from the page cache before every tile and readahead is off. *Map read+dec* is the "
                  "cold sequential pass's per-tile mean × the map's kept tiles (extrapolated)."]
    else:
        lines += ["- **Decompression (Jetson):** no Jetson run found for these stores; the decode columns are the laptop's (in memory, warm)."]
    lines += [f"- **Skip rule:** a tile is left out of everything (not compressed, stored or counted) when more than "
              f"{skip * 100:g} % of its pixels are zero: zero padding past the scene border, or nodata. The tile-count table "
              "per variant shows possible vs kept tiles per size.",
              "- **Ratio (valid)** is the raw bytes of the valid pixels only over the compressed bytes, so the up to "
              f"{skip * 100:g} % of zeros left in kept tiles don't flatter it. **B / valid px** is compressed bytes per valid "
              "pixel (raw is 2 B per band).",
              "- **Quality** (lossy codecs only; lossless ones are exact): max error in DN, PSNR and SSIM over the valid "
              "pixels. PSNR and SSIM use as peak the 99.9th percentile of the valid values "
              f"({df['psnr_peak'].iloc[0]:.0f} for {df['variant'].iloc[0]}), not the max, which is far above typical values; "
              "*max err* also gives that error as % of the peak. **Judge lossy settings by max error and by whether matching "
              "still works, not by PSNR alone.** JPEG-LS NEAR guarantees max error ≤ NEAR; JPEG-XL has no bound.",
              "- **Decode time per m²** is the per-tile time divided by the tile's area (actual side², µs/m², which equals s/km²). "
              "A bigger tile takes longer to decode but covers more ground, so this is the column that says which tile size "
              "decodes a given area fastest. Per-tile time says how long one lookup takes.",
              "- **100 km:** scaled by the valid area of the kept tiles, assuming a fully valid 100 × 100 km map that compresses like this scene.",
              "- Single-tile columns are mean ± std over tiles. Raw tile size is fixed per row (std 0), and decompressed tiles equal it when lossless.", ""]
    for variant, sub in df.groupby("variant", sort=False):
        first = sub.iloc[0]
        lines += [f"## {VARIANT_TITLE.get(variant, variant)}", "",
                  f"Whole map raw: **{mb(first['map_raw_bytes'])} MB** ({first['bands']} band(s) × uint16). ", "",
                  "**Tiles possible vs kept**", ""] + counts_table(counts, variant) + ["", "**Compression and decompression**", ""]
        cols = ["tile", "codec", "tiles kept / total", "raw tile MB", "map comp MB", "ratio (valid)", "B / valid px", "comp tile KB",
                "enc ms / tile", "map enc s", "max err DN (% peak)", "PSNR dB map / tile", "SSIM map / tile"]
        if has_j:
            cols += ["n sample", "J read ms / tile", "J dec ms / tile", "J read+dec µs / m²", "J dec µs / m²",
                     "J map read+dec s", "J dec tile MB", "J decode check"]
        else:
            cols += ["dec ms / tile (laptop)", "dec µs / m² (laptop)", "map dec s (laptop)"]
        cols += ["100 km GB", "100 km tiles"]
        lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in sub.iterrows():
            cells = [f"{r['tile_m']:g} m ({r['tile_px']:.0f} px)", r["codec"], f"{r['n_kept']:.0f} / {r['n_tiles']:.0f}",
                     f"{r['tile_raw_bytes'] / 1e6:.3g}", mb(r["map_comp_bytes"]), f"{r['ratio_valid']:.3f}", f"{r['comp_B_per_valid_px']:.3f}",
                     pm(r["tile_comp_bytes_mean"] / 1e3, r["tile_comp_bytes_std"] / 1e3),
                     pm(r["tile_enc_ms_mean"], r["tile_enc_ms_std"]), f"{r['map_enc_s']:.3g}"]
            if r["lossy"]:
                cells += [f"{r['map_max_err']:.0f} ({r['map_max_err_pct']:.2f} %)",
                          f"{r['map_psnr_db']:.2f} / {pm(r['tile_psnr_db_mean'], r['tile_psnr_db_std'], '{:.2f}')}",
                          f"{r['map_ssim']:.5f} / {pm(r['tile_ssim_mean'], r['tile_ssim_std'], '{:.4f}')}"]
            else:
                cells += ["0 (exact)", "∞", "1"]
            if has_j:
                ok = (("same as laptop" if r["lossy"] else "yes") if r["jetson_lossless_ok"] == r["jetson_n_sample"]
                      else f"**{r['jetson_lossless_ok']:.0f}/{r['jetson_n_sample']:.0f}**")
                cells += [f"{r['jetson_n_sample']:.0f}",
                          pm(r["jetson_cold_random_read_ms_mean"], r["jetson_cold_random_read_ms_std"]),
                          pm(r["jetson_cold_random_dec_ms_mean"], r["jetson_cold_random_dec_ms_std"]),
                          pm(r["jetson_total_us_per_m2_mean"], r["jetson_total_us_per_m2_std"]),
                          pm(r["jetson_dec_us_per_m2_mean"], r["jetson_dec_us_per_m2_std"]),
                          f"{r['jetson_map_total_s_est']:.3g}",
                          pm(r["jetson_tile_dec_bytes_mean"] / 1e6, r["jetson_tile_dec_bytes_std"] / 1e6), ok]
            else:
                cells += [pm(r["tile_dec_ms_mean"], r["tile_dec_ms_std"]),
                          pm(r["dec_us_per_m2_mean"], r["dec_us_per_m2_std"]), f"{r['map_dec_s']:.3g}"]
            cells += [f"{r['ext100_comp_bytes'] / 1e9:,.0f}", f"{r['ext100_n_tiles']:.3g}"]
            lines.append("| " + " | ".join(str(c) for c in cells) + " |")
        lines += ["", "**Decode time per m² by tile size**", ""] + per_area_tables(df, variant, has_j)
        lines.append("")
    bad = df[((df["lossy"] == 0) & (df["lossless_ok"] != df["n_kept"]))
             | ((df["max_err_bound"].astype(str) != "") & df["max_err_bound"].notna() & (df["bound_ok"] != df["n_kept"]))]
    if not bad.empty:
        lines += ["**Lossless or max-error-bound check failed on the laptop for:** " + ", ".join(
            f"{r.variant} {r.tile_m:g} m {r.codec}" for r in bad.itertuples()), ""]
    path.write_text("\n".join(lines))


def style(ax, xlabel, ylabel, logy=True):
    ax.set_facecolor(SURFACE)
    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    axes = (ax.xaxis, ax.yaxis) if logy else (ax.xaxis,)
    for axis in axes:
        axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)


def lines_vs_size(df, value, err, ylabel, title, path, logy=True, scale=1.0, lossy_only=False):
    """Small multiples by variant (each its own y scale); one line per codec over tile size."""
    variants = list(dict.fromkeys(df[df["lossy"] == 1]["variant"] if lossy_only else df["variant"]))
    if not variants:
        return
    fig, axes = plt.subplots(1, len(variants), figsize=(6 * len(variants), 4.6), squeeze=False, facecolor=SURFACE)
    for ax, variant in zip(axes[0], variants):
        sub = df[df["variant"] == variant]
        if lossy_only:
            sub = sub[sub["lossy"] == 1]
        for codec, (color, marker, dash) in CODEC_STYLE.items():
            pts = sub[sub["codec"] == codec].sort_values("tile_m")
            if pts.empty or pts[value].isna().all():
                continue
            y = pts[value] * scale
            ax.plot(pts["tile_m"], y, color=color, linewidth=2, linestyle=dash, marker=marker, markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=codec, zorder=3)
            if err:
                e = pts[err] * scale
                ax.fill_between(pts["tile_m"], (y - e).clip(lower=y * 0.05 if logy else None), y + e,
                                color=color, alpha=0.12, linewidth=0, zorder=2)
        style(ax, "tile side (m, log)", ylabel, logy)
        ax.set_title(VARIANT_TITLE.get(variant, variant), color=TEXT, loc="left", fontsize=11)
    handles, labels = axes[0][0].get_legend_handles_labels()
    for ax in axes[0][1:]:  # codecs missing from the first panel (e.g. lossy ones only on b1)
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    # legend in its own band below the panels, so it never collides with the title
    ncol = min(len(labels), 3 * len(variants) + 1)
    rows = -(-len(labels) // ncol)
    fig.set_figheight(4.6 + 0.3 * rows)
    fig.legend(handles, labels, loc="lower center", frameon=False, ncol=ncol, labelcolor=TEXT, fontsize=9)
    fig.suptitle(title, color=TEXT, x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.075 * rows * 4.6 / (4.6 + 0.3 * rows), 1, 0.95))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--laptop")
    ap.add_argument("--jetson")
    ap.add_argument("--out", default=str(HERE / "out"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    lap = find_laptop(a.laptop)
    lap_meta = json.loads((lap / "bench_meta.json").read_text())
    df = pd.read_csv(lap / "compress_summary.csv")
    counts = pd.read_csv(lap / "tile_counts.csv")
    print(f"laptop compress run: {lap}")
    jet = find_jetson(a.jetson, lap_meta["run"])
    jet_meta = jet_run_meta = None
    if jet:
        jet_meta = json.loads((jet / "bench_meta.json").read_text())
        if jet_meta.get("compress_run") != lap_meta["run"]:
            print(f"WARNING: Jetson run decoded stores of {jet_meta.get('compress_run')}, not {lap_meta['run']}")
        if (jet / "run_meta.json").exists():
            jet_run_meta = json.loads((jet / "run_meta.json").read_text())
            if jet_run_meta.get("power_mode_after") != "15W":
                print(f"WARNING: Jetson power mode after the run was {jet_run_meta.get('power_mode_after')}")
        j = pd.read_csv(jet / "decode_summary.csv")
        keys = ["variant", "tile_m", "codec"]
        j = j.rename(columns={c: f"jetson_{c}" for c in j.columns if c not in keys})
        df = df.merge(j, on=keys, how="left")
        print(f"jetson decode run:   {jet}")
        bad = df[df["jetson_lossless_ok"] != df["jetson_n_sample"]]
        if not bad.empty:
            print(f"WARNING: {len(bad)} stores failed the Jetson hash check")
    else:
        print("no Jetson decode run for these stores in analysis/data (pull_results.sh); laptop columns only")
    df = add_per_area(df)
    df.to_csv(out / "combined.csv", index=False)
    report(df, counts, lap_meta["args"]["skip_zero_frac"], lap_meta, jet_meta, jet_run_meta, out / "report.md")
    counts.to_csv(out / "tile_counts.csv", index=False)

    lines_vs_size(df, "ratio_valid", None, "compression ratio (valid raw / compressed)",
                  "Compression ratio vs tile size (valid pixels of the kept tiles)", out / "ratio.png", logy=False)
    lines_vs_size(df, "comp_B_per_valid_px", None, "compressed bytes per valid pixel",
                  "Compressed size per valid (nonzero) pixel: content only, without padding and nodata",
                  out / "bytes_per_valid_px.png", logy=False)
    lines_vs_size(df, "tile_comp_bytes_mean", "tile_comp_bytes_std", "compressed tile (KB, log), mean ± std",
                  "Compressed size of one tile", out / "tile_size.png", scale=1e-3)
    lines_vs_size(df, "tile_enc_ms_mean", "tile_enc_ms_std", "encode ms per tile (log), mean ± std",
                  f"Compression time per tile, laptop ({lap_meta['cpu']})", out / "tile_encode_ms.png")
    lines_vs_size(df, "map_enc_s", None, "whole-map encode (s, log)",
                  "Compression time for the whole scene, laptop", out / "map_encode_s.png")
    lines_vs_size(df, "dec_us_per_m2_mean", "dec_us_per_m2_std", "decode µs per m² (log), mean ± std",
                  "Decode time per m² of ground, laptop (lower = that tile size decodes an area faster)",
                  out / "decode_us_per_m2.png")
    lines_vs_size(df, "map_psnr_db", None, "PSNR (dB, peak = 99.9th pct of valid values)",
                  "Lossy codecs: PSNR of the whole map vs tile size", out / "psnr.png", logy=False, lossy_only=True)
    lines_vs_size(df, "map_ssim", None, "SSIM (valid pixels)",
                  "Lossy codecs: SSIM of the whole map vs tile size", out / "ssim.png", logy=False, lossy_only=True)
    lines_vs_size(df, "map_max_err", None, "max abs error (DN, log)",
                  "Lossy codecs: worst pixel error in the whole map vs tile size", out / "max_err.png", lossy_only=True)
    lines_vs_size(df, "ext100_comp_bytes", None, "compressed store (GB, log)",
                  "Extrapolated 100 × 100 km store size", out / "ext100_size.png", scale=1e-9)
    if jet is not None:
        lines_vs_size(df, "jetson_cold_random_read_ms_mean", "jetson_cold_random_read_ms_std",
                      "cold disk read ms per tile (log), mean ± std",
                      "Jetson: reading one tile from disk (cold, random order)", out / "jetson_tile_read_ms.png")
        lines_vs_size(df, "jetson_cold_random_dec_ms_mean", "jetson_cold_random_dec_ms_std",
                      "decode ms per tile (log), mean ± std",
                      "Jetson: decompressing one tile", out / "jetson_tile_decode_ms.png")
        lines_vs_size(df, "jetson_dec_us_per_m2_mean", "jetson_dec_us_per_m2_std", "decode µs per m² (log), mean ± std",
                      "Jetson: decode time per m² of ground", out / "jetson_decode_us_per_m2.png")
        lines_vs_size(df, "jetson_total_us_per_m2_mean", "jetson_total_us_per_m2_std",
                      "cold read + decode µs per m² (log), mean ± std",
                      "Jetson: cold read + decode time per m² of ground (random-order lookups)",
                      out / "jetson_read_decode_us_per_m2.png")
        lines_vs_size(df, "jetson_map_total_s_est", None, "whole-map read + decode (s, log)",
                      "Jetson: reading + decompressing the whole scene (cold, sequential; extrapolated)",
                      out / "jetson_map_read_decode_s.png")
    print(f"report -> {out / 'report.md'}; plots and combined.csv -> {out}")


if __name__ == "__main__":
    main()
