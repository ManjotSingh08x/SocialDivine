"""Per-component summary of pipemon runs (run on the laptop).

Usage: python analyze.py [data_dir] [out_dir] [--all] [--e2e START:END ...]
  data_dir  a run folder, or a folder searched recursively for run folders containing events.csv
            (default: analysis/data/latest, the newest run copied by pull_results.sh)
  --all     analyse every run under analysis/data instead of only the latest
  out_dir   default: analysis/out
  --e2e     pairs of mark names timed per item for end-to-end latency
            (default: query_sent:result_received)

Writes summary.csv (one row per label x component), per_repeat.csv, per_item.csv, flags.csv,
and charts in out_dir/plots/ (see plots.py; --no-plots to skip). Encoder sweeps (components named
<model>.<precision>.<hw>) also get encoder_summary.csv and per-encoder charts.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
THROTTLE_DROP = 0.9  # flag runs whose min GPU clock during spans fell below 90% of their median

REPEAT_METRICS = [  # one value per (repeat, component)
    "startup_s", "cold_start_s", "first_result_s", "load_s", "load_rss_mb", "load_gpu_mb", "load_sum_mb",
    "ready_rss_mb", "ready_gpu_mb", "peak_run_rss_mb", "peak_run_gpu_mb", "peak_run_sum_mb",
]
ITEM_METRICS = ["latency_ms", "peak_delta_rss_mb", "gpu_util_pct", "power_in_mw", "energy_mj"]


def parse_extra(text):
    out = {}
    for part in str(text or "").split(";"):
        key, sep, value = part.partition("=")
        if sep:
            out.setdefault(key, value)
    return out


def read_meta(path):
    meta = {}
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep:
                meta[key] = value
    return meta


def load_run(run_dir):
    ev = pd.read_csv(run_dir / "events.csv", dtype={"component": str, "item": str, "extra": str})
    ev["extra"] = ev["extra"].fillna("")
    sys_s = pd.read_csv(run_dir / "samples_sys.csv")
    proc_s = pd.read_csv(run_dir / "samples_proc.csv")
    meta = read_meta(run_dir / "meta.txt")
    run_meta = {}
    if (run_dir / "run_meta.json").exists():
        run_meta = json.loads((run_dir / "run_meta.json").read_text())
    return ev, sys_s.sort_values("t_ns"), proc_s, meta, run_meta


def repeat_windows(ev):
    """(repeat, t_start, t_end, exit) from run_start/run_end marks; one window if there are none."""
    marks = ev[ev["kind"] == "mark"]
    starts = marks[marks["component"] == "run_start"].set_index("item")["t_ns"]
    ends = marks[marks["component"] == "run_end"].set_index("item")
    rows = []
    for rep, t0 in starts.items():
        t1 = ends["t_ns"].get(rep, ev["t_ns"].max())
        code = parse_extra(ends["extra"].get(rep, "")).get("exit", "")
        rows.append((str(rep), t0, t1, code))
    if not rows:
        rows.append(("1", ev["t_ns"].min(), ev["t_ns"].max(), ""))
    return pd.DataFrame(rows, columns=["repeat", "t_start", "t_end", "exit"])


def assign_repeat(df, windows, col="t_ns"):
    rep = pd.Series(pd.NA, index=df.index, dtype="object")
    for w in windows.itertuples():
        rep[(df[col] >= w.t_start) & (df[col] <= w.t_end)] = w.repeat
    return rep


def window_mean(samples, col, t0, t1):
    """Mean of a sample column within [t0, t1] (samples sorted by t_ns)."""
    t = samples["t_ns"].to_numpy()
    lo, hi = np.searchsorted(t, t0, "left"), np.searchsorted(t, t1, "right")
    vals = samples[col].to_numpy()[lo:hi]
    vals = vals[~np.isnan(vals)] if vals.dtype.kind == "f" else vals
    return float(np.mean(vals)) if len(vals) else np.nan


def analyse_run(run_dir, e2e_pairs):
    ev, sys_s, proc_s, meta, run_meta = load_run(run_dir)
    label = run_meta.get("label") or run_dir.name
    windows = repeat_windows(ev)
    ev["repeat"] = assign_repeat(ev, windows)
    flags = []

    def flag(issue, component="-"):
        flags.append({"run": run_dir.name, "label": label, "component": component, "issue": issue})

    proc_start = {}
    for r in ev[ev["kind"] == "proc_seen"].itertuples():
        start = int(parse_extra(r.extra).get("proc_start_ns", -1))
        if start > 0:
            proc_start[r.pid] = start
    run_start = windows.set_index("repeat")["t_start"].to_dict()

    # --- per item: spans --------------------------------------------------------------
    starts = ev[ev["kind"] == "span_start"]
    ends = ev[ev["kind"] == "span_end"].copy()
    ends["unmatched"] = ends["extra"].str.contains("unmatched=1")
    ends["failed"] = ends["extra"].str.contains("ok=0")
    if ends["unmatched"].any():
        flag(f"{int(ends['unmatched'].sum())} span_end without a matching span_start")
    start_rss = starts.drop_duplicates(["pid", "component", "item"], keep="last") \
        .set_index(["pid", "component", "item"])["rss_kb"]
    items = []
    for r in ends[~ends["unmatched"]].itertuples():
        t0 = r.t_ns - r.span_ns
        lat = r.span_ns / 1e6
        power = window_mean(sys_s, "power_in_mw", t0, r.t_ns)
        s_rss = start_rss.get((r.pid, r.component, r.item), np.nan)
        items.append({
            "run": run_dir.name, "label": label, "repeat": r.repeat, "component": r.component, "item": r.item,
            "pid": r.pid, "t_start_ns": t0, "t_end_ns": r.t_ns, "failed": r.failed, "latency_ms": lat,
            "peak_rss_mb": r.peak_rss_kb / 1024, "peak_gpu_mb": r.peak_nvmap_kb / 1024,
            "peak_delta_rss_mb": (r.peak_rss_kb - s_rss) / 1024,
            "gpu_util_pct": window_mean(sys_s, "gpu_load_pct", t0, r.t_ns),
            "gpu_freq_min_mhz": np.nan,
            "power_in_mw": power, "energy_mj": power * lat / 1000 if not np.isnan(power) else np.nan,
        })
    for a, b in e2e_pairs:
        marks = ev[ev["kind"] == "mark"]
        # keyed by pid too: separate processes (e.g. one per encoder configuration) reuse item numbers
        key_cols = ["repeat", "pid", "item"]
        sent = marks[marks["component"] == a].drop_duplicates(key_cols).set_index(key_cols)["t_ns"]
        got = marks[marks["component"] == b].drop_duplicates(key_cols).set_index(key_cols)["t_ns"]
        for key, t1 in got.items():
            if key in sent.index:
                t0 = sent[key]
                power = window_mean(sys_s, "power_in_mw", t0, t1)
                lat = (t1 - t0) / 1e6
                items.append({"run": run_dir.name, "label": label, "repeat": key[0],
                              "component": f"end_to_end:{a}->{b}", "item": key[2], "pid": np.nan,
                              "t_start_ns": t0, "t_end_ns": t1, "failed": False, "latency_ms": lat,
                              "gpu_util_pct": window_mean(sys_s, "gpu_load_pct", t0, t1), "power_in_mw": power,
                              "energy_mj": power * lat / 1000 if not np.isnan(power) else np.nan})
    per_item = pd.DataFrame(items)
    if not per_item.empty and per_item["failed"].any():
        for comp, n in per_item[per_item["failed"]].groupby("component").size().items():
            flag(f"{n} spans ended with an exception (ok=0); excluded from statistics", comp)

    # overlapping spans of different components in one process -> memory attribution caveat
    comp_items = per_item[per_item["pid"].notna()] if not per_item.empty else per_item
    for (rep, pid), grp in (comp_items.groupby(["repeat", "pid"]) if not comp_items.empty else []):
        grp = grp.sort_values("t_start_ns")
        latest_end, latest_comp = -1, None
        for r in grp.itertuples():
            if r.t_start_ns < latest_end and r.component != latest_comp:
                flag(f"spans of different components overlap in pid {int(pid)} (repeat {rep}); "
                     "their memory peaks include each other's allocations", r.component)
                break
            if r.t_end_ns > latest_end:
                latest_end, latest_comp = r.t_end_ns, r.component

    # Wrong device: components that reported a non-CUDA device (encoder_pipeline.py sends this mark),
    # and components whose GPU load stayed near zero while they worked.
    for r in ev[(ev["kind"] == "mark") & (ev["component"] == "device")].drop_duplicates("item").itertuples():
        if parse_extra(r.extra).get("device", "cuda") != "cuda":
            flag(f"ran on {parse_extra(r.extra).get('device')}, not the GPU", r.item)
    if not per_item.empty and sys_s["gpu_load_pct"].notna().any():
        comp_spans = per_item[per_item["pid"].notna() & ~per_item["failed"]]
        for comp, util in comp_spans.groupby("component")["gpu_util_pct"].median().items():
            if util < 5:
                flag(f"GPU load stayed at {util:.1f}% (median) during its spans: expected if it is CPU-only, "
                     "otherwise check it is not running on the CPU", comp)

    # throttling: GPU clock during this run's spans
    if not per_item.empty and sys_s["gpu_freq_mhz"].notna().any():
        mask = np.zeros(len(sys_s), dtype=bool)
        t = sys_s["t_ns"].to_numpy()
        for r in per_item.itertuples():
            mask |= (t >= r.t_start_ns) & (t <= r.t_end_ns)
        freq = sys_s.loc[mask, "gpu_freq_mhz"].dropna()
        if len(freq) and freq.min() < THROTTLE_DROP * freq.median():
            flag(f"GPU clock dipped to {freq.min():.0f} MHz during spans (median {freq.median():.0f}): throttling?")

    # --- per repeat: load, startup, peaks ---------------------------------------------
    reps = []
    loads = ev[ev["kind"].isin(["load_start", "ready"])]
    keys = loads[["repeat", "component", "pid"]].drop_duplicates().dropna()
    for k in keys.itertuples():
        sel = loads[(loads["repeat"] == k.repeat) & (loads["component"] == k.component) & (loads["pid"] == k.pid)]
        ls = sel[sel["kind"] == "load_start"].head(1)
        rd = sel[sel["kind"] == "ready"].head(1)
        row = {"run": run_dir.name, "label": label, "repeat": k.repeat, "component": k.component, "pid": k.pid}
        if not rd.empty:
            rd = rd.iloc[0]
            if k.pid in proc_start:
                row["startup_s"] = (rd.t_ns - proc_start[k.pid]) / 1e9
            if k.repeat in run_start:
                row["cold_start_s"] = (rd.t_ns - run_start[k.repeat]) / 1e9
            row["ready_rss_mb"] = rd.rss_kb / 1024
            row["ready_gpu_mb"] = rd.nvmap_kb / 1024
            if not ls.empty:
                ls = ls.iloc[0]
                row["load_s"] = (rd.t_ns - ls.t_ns) / 1e9
                row["load_rss_mb"] = (rd.rss_kb - ls.rss_kb) / 1024
                row["load_gpu_mb"] = (rd.nvmap_kb - ls.nvmap_kb) / 1024
                row["load_sum_mb"] = row["load_rss_mb"] + (0 if np.isnan(row["load_gpu_mb"]) else row["load_gpu_mb"])
        mine = per_item[(per_item["repeat"] == k.repeat) & (per_item["component"] == k.component)
                        & (per_item["pid"] == k.pid)] if not per_item.empty else per_item
        if not mine.empty:
            if k.pid in proc_start:
                row["first_result_s"] = (mine["t_end_ns"].min() - proc_start[k.pid]) / 1e9
            row["peak_run_rss_mb"] = mine["peak_rss_mb"].max()
            row["peak_run_gpu_mb"] = mine["peak_gpu_mb"].max()
            row["peak_run_sum_mb"] = (mine["peak_rss_mb"] + mine["peak_gpu_mb"].fillna(0)).max()
        reps.append(row)
    per_repeat = pd.DataFrame(reps)

    disk = ev[ev["kind"] == "disk"].copy()
    disk_rows = []
    for r in disk.itertuples():
        x = parse_extra(r.extra)
        disk_rows.append({"label": label, "component": r.component, "path": r.item,
                          "disk_mb": int(x["disk_kb"]) / 1024 if "disk_kb" in x else np.nan,
                          "files": int(x["files"]) if "files" in x else np.nan, "error": x.get("error", "")})
    disk = pd.DataFrame(disk_rows)
    if not disk.empty:
        for r in disk[disk["error"] != ""].drop_duplicates(["component", "path"]).itertuples():
            flag(f"disk size of {r.path} not measured: {r.error}", r.component)

    image = ev[(ev["kind"] == "mark") & (ev["component"] == "image_size")]
    image_mb = np.nan
    if not image.empty:
        b = parse_extra(image.iloc[-1]["extra"]).get("bytes", "")
        image_mb = int(b) / 2**20 if b.isdigit() else np.nan

    # --- run-level checks ---------------------------------------------------------------
    mode = run_meta.get("power_mode_before"), run_meta.get("power_mode_after")
    if "unchecked" in mode:
        flag("power mode not checked (laptop dry run with --no-checks)")
    elif run_meta and mode != ("15W", "15W"):
        flag(f"power mode was {mode[0]} -> {mode[1]}, not 15W")
    for key in ("msgs_malformed", "span_table_overflow", "proc_table_overflow"):
        if int(meta.get(key, 0) or 0) > 0:
            flag(f"daemon reported {key}={meta[key]}")
    bad = windows[(windows["exit"] != "") & (windows["exit"] != "0")]
    if len(bad):
        flag(f"repeats {', '.join(bad['repeat'])} exited non-zero")
    daemon = {"run": run_dir.name, "label": label,
              "daemon_cpu_s": float(meta.get("daemon_cpu_user_s", 0) or 0) + float(meta.get("daemon_cpu_sys_s", 0) or 0),
              "daemon_maxrss_mb": int(meta.get("daemon_maxrss_kb", 0) or 0) / 1024,
              "duration_s": (int(meta.get("end_mono_ns", 0) or 0) - int(meta.get("start_mono_ns", 0) or 0)) / 1e9}
    return per_item, per_repeat, disk, image_mb, pd.DataFrame(flags), daemon


def stats(values, prefix):
    v = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if v.empty:
        return {}
    return {f"{prefix}_median": v.median(), f"{prefix}_p99": float(np.percentile(v, 99)),
            f"{prefix}_mean": v.mean(), f"{prefix}_std": v.std(ddof=0), f"{prefix}_n": len(v)}


def summarise(per_item, per_repeat, disk, images):
    rows = []
    keys = set()
    for df in (per_item, per_repeat):
        if not df.empty:
            keys |= set(map(tuple, df[["label", "component"]].drop_duplicates().to_numpy()))
    for label, comp in sorted(keys):
        row = {"label": label, "component": comp}
        if not per_repeat.empty:
            rep = per_repeat[(per_repeat["label"] == label) & (per_repeat["component"] == comp)]
            for m in REPEAT_METRICS:
                if m in rep:
                    s = stats(rep[m], m)
                    row.update({k: v for k, v in s.items() if k.endswith(("_median", "_p99", "_n"))})
        if not per_item.empty:
            it = per_item[(per_item["label"] == label) & (per_item["component"] == comp) & ~per_item["failed"]]
            for m in ITEM_METRICS:
                if m in it:
                    row.update(stats(it[m], m))
        if not disk.empty:
            d = disk[(disk["label"] == label) & (disk["component"] == comp)].drop_duplicates("path")
            if not d.empty:
                row["disk_mb"] = d["disk_mb"].sum()
                row["disk_files"] = d["files"].sum()
        row["image_mb"] = images.get(label, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("data_dir", nargs="?", default=None)
    p.add_argument("out_dir", nargs="?", default=str(HERE / "out"))
    p.add_argument("--all", action="store_true", help="analyse every run under analysis/data")
    p.add_argument("--e2e", action="append", default=None, metavar="START:END")
    p.add_argument("--no-plots", action="store_true", help="skip the charts")
    args = p.parse_args()
    pairs = [tuple(x.split(":", 1)) for x in (args.e2e or ["query_sent:result_received"])]
    if args.data_dir is None:
        args.data_dir = str(HERE / "data" if args.all else HERE / "data" / "latest")

    # resolve() so the 'latest' link and the run it points to are not counted twice
    run_dirs = sorted({f.parent.resolve() for f in Path(args.data_dir).resolve().rglob("events.csv")})
    if not run_dirs:
        sys.exit(f"no run folders with events.csv under {args.data_dir}; run pull_results.sh first")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    items, repeats, disks, flags, daemons, images = [], [], [], [], [], {}
    for d in run_dirs:
        per_item, per_repeat, disk, image_mb, fl, daemon = analyse_run(d, pairs)
        items.append(per_item)
        repeats.append(per_repeat)
        disks.append(disk)
        flags.append(fl)
        daemons.append(daemon)
        if not np.isnan(image_mb):
            images[daemon["label"]] = image_mb
    per_item = pd.concat(items, ignore_index=True) if items else pd.DataFrame()
    per_repeat = pd.concat(repeats, ignore_index=True) if repeats else pd.DataFrame()
    disk = pd.concat(disks, ignore_index=True) if disks else pd.DataFrame()
    flags = pd.concat(flags, ignore_index=True) if flags else pd.DataFrame()
    summary = summarise(per_item, per_repeat, disk, images)

    summary.to_csv(out / "summary.csv", index=False)
    per_repeat.to_csv(out / "per_repeat.csv", index=False)
    per_item.to_csv(out / "per_item.csv", index=False)
    flags.to_csv(out / "flags.csv", index=False)
    pd.DataFrame(daemons).to_csv(out / "daemon.csv", index=False)

    show = [c for c in ["label", "component", "startup_s_median", "first_result_s_median", "load_sum_mb_median",
                        "peak_run_sum_mb_median", "peak_run_sum_mb_p99", "latency_ms_median", "latency_ms_p99",
                        "latency_ms_n", "gpu_util_pct_median", "energy_mj_median", "disk_mb"] if c in summary]
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.float_format", "{:.2f}".format):
        print(summary[show].to_string(index=False))
        if not flags.empty:
            print(f"\n{len(flags)} flags:")
            print(flags[["label", "component", "issue"]].to_string(index=False))
        print("\nmonitor footprint:")
        print(pd.DataFrame(daemons).to_string(index=False))
    print(f"\n-> {out}/summary.csv, per_repeat.csv, per_item.csv, flags.csv, daemon.csv")
    if not args.no_plots:
        import plots  # matplotlib only needed for charts
        names = plots.make_all(summary, run_dirs, out / "plots")
        print(f"-> {out}/plots/: {', '.join(names)}")


if __name__ == "__main__":
    main()
