#!/usr/bin/env python3
"""Fill design_note.html from the evidence and print report/4389_midterm_design_note.pdf.

    python3 render_note.py MIDTERM_DIR FREEZE_JSON [--chromium chromium]

MIDTERM_DIR holds evidence/ (score.json, summary.json, runtime_profile.csv, ablation_study.csv) and report/.
Every number in the note that comes from a run is filled here; nothing is typed in by hand.
"""
import argparse
import csv
import hashlib
import html
import json
import os
import re
import statistics
import subprocess
import tempfile


def pct(x):
    return f"{100 * x:.1f} %"


def mib(x):
    return f"{x / 1024:.2f} GB"


def gb(b):
    return f"{b / 1e9:.2f} GB" if b >= 1e8 else f"{b / 1e6:.1f} MB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("midterm")
    ap.add_argument("freeze_json")
    ap.add_argument("--chromium", default="chromium")
    a = ap.parse_args()
    ev = os.path.join(a.midterm, "evidence")
    rep = os.path.join(a.midterm, "report")
    score = json.load(open(os.path.join(ev, "score.json")))
    summ = json.load(open(os.path.join(ev, "summary.json")))
    prof = list(csv.DictReader(open(os.path.join(ev, "runtime_profile.csv"), newline="")))
    abl = list(csv.DictReader(open(os.path.join(ev, "ablation_study.csv"), newline="")))
    fz_raw = open(a.freeze_json, "rb").read()
    fz = json.loads(fz_raw)

    f = {}
    f["FREEZE_VALUE"] = hashlib.sha256(fz_raw).hexdigest()
    f["IMAGE_TAG"] = fz["image_tag"]
    f["IMAGE_DIGEST"] = fz["image_digest"][:19] + "…"
    st = fz["storage_bytes"]
    f["ST_MODELS"], f["ST_PRE"], f["ST_CODE"], f["ST_IMG"] = (gb(st["models"]), gb(st["preprocess"]),
                                                              gb(st["code"]), gb(st["image_above_base"]))
    per = score["per_image"]
    o = score["overall"]
    f["EV_N"] = str(score["images"])
    f["EV_POINTS"] = str(score["total_points"])
    f["EV_WRONG"] = str(sum(p["points"] == -20 for p in per))
    nw = int(f["EV_WRONG"])
    f["EV_WRONG_TXT"] = "no wrong answer" if nw == 0 else f"{nw} wrong answer" + ("s" if nw > 1 else "")
    f["EV_MED"] = f"{o['median_error_m']:.1f}"
    f["EV_MAXLAT"] = f"{summ['latency_max_s']:.1f}"

    def row(name, d, n=None):
        n = d.get("images", n)
        ans = round(d["availability"] * n)
        return (f"<tr><td>{name}</td><td class='n'>{n}</td><td class='n'>{ans} ({pct(d['availability'])})</td>"
                f"<td class='n'>{d['points']}</td><td class='n'>{d['points_per_answer']:.2f}</td>"
                f"<td class='n'>{d['median_error_m']:.1f}</td><td class='n'>{d['p90_error_m']:.1f}</td></tr>"
                if ans else
                f"<tr><td>{name}</td><td class='n'>{n}</td><td class='n'>0</td><td class='n'>{d['points']}</td>"
                f"<td class='n'>–</td><td class='n'>–</td><td class='n'>–</td></tr>")
    rows = [row("All", o, score["images"])]
    for band, d in score["by_altitude"].items():
        rows.append(row(band, d))
    lo, hi = score["accuracy_ci95"]
    f["RESULTS_TABLE"] = (
        "<table><tr><th>Altitude band</th><th class='n'>frames</th><th class='n'>answered</th><th class='n'>points</th>"
        "<th class='n'>points / answer</th><th class='n'>median error (m)</th><th class='n'>p90 error (m)</th></tr>"
        + "".join(rows) + "</table>"
        f"<p class='cap'>Accuracy {score['accuracy']:.4f} (95 % CI {lo:.4f}–{hi:.4f}), final score "
        f"{score['final_score_60']:.2f} / 60; wrong answers (−20): {f['EV_WRONG']}. Bands of the kit's score.py with no "
        "frames are omitted.</p>")

    lat = [float(r["seconds"]) for r in prof]
    mem = [float(r["mem_peak_mib"]) for r in prof]
    pm = [float(r["power_mean_w"]) for r in prof]
    pp = [float(r["power_peak_w"]) for r in prof]
    en = [float(r["energy_j"]) for r in prof]
    pr = summ["profile"]
    q = statistics.quantiles(lat, n=10)
    su = summ.get("startups_s") or []
    f["RUNTIME_TABLE"] = (
        "<table><tr><th>Measure</th><th class='n'>value</th><th>Note</th></tr>"
        f"<tr><td>Latency per frame: median / p90 / max</td><td class='n'>{statistics.median(lat):.1f} / {q[8]:.1f} / "
        f"{max(lat):.1f} s</td><td>limit 30 s; internal budget 24 s; {summ['late']} late, {summ['timeouts']} timeouts, "
        f"{summ['restarts']} restarts</td></tr>"
        f"<tr><td>Start-up to READY</td><td class='n'>{', '.join(f'{s:.1f}' for s in su)} s</td><td>models loaded and "
        "warmed; not timed per frame</td></tr>"
        f"<tr><td>Peak memory (system, unified)</td><td class='n'>{mib(max(mem))}</td><td>idle {mib(pr['idle_mem_mib'])}; "
        f"median per-frame peak {mib(statistics.median(mem))}; 16 GB board</td></tr>"
        f"<tr><td>Power (VDD_IN): mean / peak</td><td class='n'>{statistics.mean(pm):.2f} / {max(pp):.2f} W</td>"
        f"<td>idle {pr['idle_power_w']:.2f} W; 15 W mode</td></tr>"
        f"<tr><td>Energy per frame: median / mean</td><td class='n'>{statistics.median(en):.0f} / {statistics.mean(en):.0f} J"
        f"</td><td>total {pr['energy_total_j'] / 1000:.1f} kJ for {len(prof)} frames</td></tr>"
        f"<tr><td>Wall time per frame, matched vs refused</td><td class='n'>"
        f"{statistics.median([float(r['seconds']) for r in prof if r['status'] == 'match'] or [0]):.1f} / "
        f"{statistics.median([float(r['seconds']) for r in prof if r['status'] != 'match'] or [0]):.1f} s</td>"
        "<td>a strong fit stops early; a refusal tries all 16 candidates</td></tr></table>")

    B = {r["variant"]: r for r in abl if r["group"].startswith("B.")}
    C = {r["variant"]: r for r in abl if r["group"].startswith("C.")}

    def short(r):
        return f"{r['answered']} answered, {r['wrong_minus20']} wrong, {r['points']} points"
    for k, name in [("without_scale_check", "without_scale_check"), ("without_rot_check", "without_rot_check"),
                    ("without_inside_check", "without_inside_check"), ("without_prior_check", "without_prior_check"),
                    ("inliers_only30", "inliers_only>=30")]:
        r = B[name]
        same = r["points"] == B["inliers>=30"]["points"] and r["answered"] == B["inliers>=30"]["answered"]
        f[f"AB_{k}"] = short(r) + (" (no change on these frames)" if same else "")
    f["AB_ship"] = short(B["inliers>=30"])
    t_rows = []
    for t in (20, 24, 25, 28, 30, 35, 40, 60):
        r = B.get(f"inliers>={t}")
        if r:
            cls = " class='ship'" if t == 30 else ""
            t_rows.append(f"<tr{cls}><td class='n'>{t}{' (shipped)' if t == 30 else ''}</td><td class='n'>{r['answered']}</td>"
                          f"<td class='n'>{r['wrong_minus20']}</td><td class='n'>{r['points']}</td>"
                          f"<td class='n'>{r['within_1sigma']}</td><td class='n'>{r['median_err_m']}</td></tr>")
    f["T_ROWS"] = "\n".join(t_rows)

    comp = [("Shipped (T = 30)", B["inliers>=30"], "reference"),
            ("Retrieval only (top tile, no matching)", B["retrieval_only"], "the descriptor finds the area, not the position"),
            ("No reject step", B["no_reject"], "the reject step is what makes answering pay"),
            ("1 candidate to XoFTR", B["top1"], "retrieval rank 1 is right too rarely"),
            ("3 candidates to XoFTR", B["top3"], ""),
            ("Fine-tuned DINOv3 (T = 30)", C["finetuned_inliers>=30"], "a tie with the pretrained model (Section 2.1)")]
    f["AB_COMPONENT_ROWS"] = "\n".join(
        f"<tr{' class=\"ship\"' if i == 0 else ''}><td>{html.escape(n)}</td><td class='n'>{r['answered']}</td>"
        f"<td class='n'>{r['wrong_minus20']}</td><td class='n'>{r['points']}</td><td>{html.escape(note)}</td></tr>"
        for i, (n, r, note) in enumerate(comp))

    src = open(os.path.join(rep, "design_note.html"), encoding="utf-8").read()
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: f[m.group(1)], src)
    left = re.findall(r"\{\{\w+\}\}", out)
    if left:
        raise SystemExit(f"unfilled fields: {left}")
    with tempfile.TemporaryDirectory() as td:
        page = os.path.join(td, "note.html")
        open(page, "w", encoding="utf-8").write(out)
        pdf = os.path.join(rep, "4389_midterm_design_note.pdf")
        subprocess.run([a.chromium, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", "file://" + page], check=True, capture_output=True)
        open(os.path.join(rep, "design_note_filled.html"), "w", encoding="utf-8").write(out)
    print(f"-> {pdf}")


if __name__ == "__main__":
    main()
