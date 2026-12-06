#!/usr/bin/env python3
"""Generate the 8-grid candidate-level Gantt charts in the exact style of plot_jetson_worst_gantt.py:
  Pokhran: correct >=200m, correct <200m, wrong/missed >=200m, wrong/missed <200m
  Dahisar: correct >=200m, correct <200m, wrong/missed >=200m, wrong/missed <200m

Saves clean high-DPI PNGs + metadata JSON to T13/result/plots/gantt_8grid/.
"""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_jetson_worst_gantt as pj


def is_correct(f):
    return f.get("status") == "match" and f.get("err_m") is not None and float(f["err_m"]) <= 100.0


def pick_frame(frames, alt_pred, want_correct):
    pool = [f for f in frames if f.get("stage_latencies_s") and alt_pred(float(f["alt"])) and (is_correct(f) == want_correct)]
    if not pool:
        return None
    # Prefer frames that actually executed fine matching over transient I/O-stall budget skips
    if not want_correct:
        non_skip = [f for f in pool if f.get("gt_fate") != "SKIPPED_BUDGET_LATE"]
        if non_skip:
            pool = non_skip
    # Pick the slowest (worst-case) frame in this category for maximum diagnostic value
    return sorted(pool, key=lambda f: -float(f["total_s"]))[0]


def render_single_gantt(out_png: Path, f: dict, cands: list, title_prefix: str, hw_label: str, note_extra: str = ""):
    xmax = max(pj.SPEC_S + 1.0, float(f["total_s"]) + 5.5)
    fig = plt.figure(figsize=(16.5, 8.6))
    ax = fig.add_axes([0.14, 0.17, 0.84, 0.70])
    meta = pj.draw_frame(ax, f, cands, xmax, 16.5 * 0.84 / xmax)

    st = "MATCH" if f["status"] == "match" else "NO MATCH"
    err = f" err {f['err_m']:.1f} m," if f.get("err_m") is not None and f["status"] == "match" else ""
    path = "T13 low-alt path (< 200 m)" if f.get("b13_low") else "T12 path (≥ 200 m)"
    title = (f"{title_prefix}  |  {f['frame_id'][:10]}   alt {f['alt']:.0f} m   {path}   "
             f"total {f['total_s']:.2f} s   {st},{err} fate {f['gt_fate']}")
    fig.text(0.14, 0.955, title, fontsize=11.8, fontweight="bold", color=pj.INK)
    fig.text(0.14, 0.925, pj.gt_summary(f, cands), fontsize=8.4, color=pj.INK2)
    fig.text(
        0.14, 0.902,
        f"coarse {meta['t_coarse']:.2f} s  |  fine {f['total_s'] - meta['t_coarse']:.2f} s  |  "
        f"stage sum {meta['t_sum']:.3f} s vs measured total {f['total_s']:.3f} s "
        f"(untracked {f['total_s'] - meta['t_sum']:+.3f} s)  |  RSS {f.get('rss_mb', 0):.0f} MB, "
        f"GPU peak {f.get('gpu_peak_mb', 0):.0f} MB{('  |  ' + note_extra) if note_extra else ''}",
        fontsize=8.3, color=pj.INK2,
    )
    ax.set_xlabel(f"elapsed time in localise() on {hw_label} (s)", fontsize=9.5)
    ax.legend(handles=pj.legend_handles(), loc="upper center", bbox_to_anchor=(0.45, -0.10), ncol=6,
              fontsize=7.6, frameon=False, handlelength=1.6)
    fig.text(
        0.14, 0.018,
        f"{hw_label}. Stage bar lengths = measured per-stage totals (stage_latencies_s). "
        "Candidate boundaries split each stage's measured total equally among its tries (estimate). "
        "Order from localise.py / ttiers.py.",
        fontsize=7.0, color=pj.INK2, wrap=True,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main():
    out_dir = HERE / "plots/gantt_8grid"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load primary Jetson Orin NX 15W stagewise runs + GPU Pokhran fallback for any empty bucket
    jd_f, jd_c = pj.load(HERE / "jetson/dahisar/frames_dahisar_tune100_t13.jsonl",
                         HERE / "jetson/dahisar/candidates_dahisar_tune100_t13.jsonl")
    jp_f, jp_c = pj.load(HERE / "jetson/pokhran_stagewise/frames_pokhran_tune100_t13.jsonl",
                         HERE / "jetson/pokhran_stagewise/candidates_pokhran_tune100_t13.jsonl")
    gp11_f, gp11_c = pj.load(HERE / "gpu/frames_pokhran_tune100_t11.jsonl",
                             HERE / "gpu/candidates_pokhran_tune100_t11.jsonl")

    specs = [
        # (key, site, bucket_label, kind, frames, cands, alt_pred, want_correct, hw_label, fallback_t11)
        ("pokhran_correct_ge200", "Pokhran", "Pokhran — Correct Tile (≥ 200 m)", "correct",
         jp_f, jp_c, lambda a: a >= 200.0, True, "Jetson Orin NX 15 W (T13+)", False),
        ("pokhran_correct_lt200", "Pokhran", "Pokhran — Correct Tile (< 200 m)", "correct",
         jp_f, jp_c, lambda a: a < 200.0, True, "Jetson Orin NX 15 W (T13+)", False),
        ("pokhran_wrong_ge200", "Pokhran", "Pokhran — Wrong / Missed Tile (≥ 200 m)", "wrong",
         jp_f, jp_c, lambda a: a >= 200.0, False, "Jetson Orin NX 15 W (T13+)", False),
        ("pokhran_wrong_lt200", "Pokhran", "Pokhran — Wrong / Missed Tile (< 200 m)", "wrong",
         jp_f, jp_c, lambda a: a < 200.0, False, "Jetson Orin NX 15 W (T13+)", True),
        ("dahisar_correct_ge200", "Dahisar", "Dahisar — Correct Tile (≥ 200 m)", "correct",
         jd_f, jd_c, lambda a: a >= 200.0, True, "Jetson Orin NX 15 W (T13+)", False),
        ("dahisar_correct_lt200", "Dahisar", "Dahisar — Correct Tile (< 200 m)", "correct",
         jd_f, jd_c, lambda a: a < 200.0, True, "Jetson Orin NX 15 W (T13+)", False),
        ("dahisar_wrong_ge200", "Dahisar", "Dahisar — Wrong / Missed Tile (≥ 200 m)", "wrong",
         jd_f, jd_c, lambda a: a >= 200.0, False, "Jetson Orin NX 15 W (T13+)", False),
        ("dahisar_wrong_lt200", "Dahisar", "Dahisar — Wrong / Missed Tile (< 200 m)", "wrong",
         jd_f, jd_c, lambda a: a < 200.0, False, "Jetson Orin NX 15 W (T13+)", False),
    ]

    manifest = {}
    for key, site, label, kind, frs, cds, apred, want_c, hw, allow_t11_ref in specs:
        f = pick_frame(frs, apred, want_c)
        note = ""
        used_hw = hw
        used_cds = cds
        if f is None and allow_t11_ref:
            # T13+ has 0 wrong / 0 missed on Pokhran < 200 m (100% solved: 61/61 across tune+test)!
            # Show a T11+ missed Pokhran < 200 m frame as a reference comparison.
            f = pick_frame(gp11_f, apred, False)
            used_cds = gp11_c
            used_hw = "vitallab2 RTX A6000 (T11+ baseline reference — T13+ has 0 wrong / 0 missed on Pokhran < 200 m!)"
            note = "T13+ solved 100% (61/61) of Pokhran < 200 m; showing T11+ baseline miss for contrast"
        png = out_dir / f"{key}.png"
        if f is not None:
            render_single_gantt(png, f, used_cds[f["frame_id"]], label, used_hw, note_extra=note)
            manifest[key] = {
                "label": label,
                "site": site,
                "kind": kind,
                "frame_id": f["frame_id"],
                "alt": f["alt"],
                "total_s": f["total_s"],
                "status": f["status"],
                "err_m": f.get("err_m"),
                "gt_fate": f["gt_fate"],
                "hw": used_hw,
                "note": note,
                "png": str(png),
            }
            print(f"[OK] {key:24s} -> {f['frame_id'][:10]} alt={f['alt']:6.1f}m tot={f['total_s']:5.2f}s {f['status']} ({f['gt_fate']})")
        else:
            manifest[key] = {"label": label, "site": site, "kind": kind, "frame_id": None, "note": "No frame in bucket"}
            print(f"[EMPTY] {key}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
