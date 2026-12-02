import json
import os

import importlib.util as _ilu
import os as _os

# Load fine_sweep/report.py by path under a unique name: fusion_sweep/ also has a report.py, and a plain
# `import report` picks whichever was imported first when both test suites run in one pytest session.
_spec = _ilu.spec_from_file_location("fine_sweep_report", _os.path.join(_os.path.dirname(__file__), "..", "report.py"))
rp = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(rp)

COLS = ["coarse", "k", "matcher", "rule", "n_frames", "coarse_R@k", "accept_rate", "correct_tile_rate",
        "false_accept_rate", "err_sigma_p50", "err_sigma_p90", "frac_le_1sigma", "frac_le_2sigma", "frac_le_4sigma",
        "frac_le_8sigma", "unc_threshold_sigma", "unc_sigma_p50", "reject_rate", "err_m_p50", "mean_points",
        "matcher_ms_p50", "matcher_ms_p90", "feat_ms_p50", "match_ms_p50", "ransac_ms_p50", "render_ms_p50",
        "render_ms_p90", "per_frame_matcher_ms_p50", "per_frame_matcher_ms_p90", "per_frame_render_ms_p50",
        "latency_source", "machine"] + [f"correct_tile_rate_{b}" for b in rp.BANDS] + \
       [f"frac_le_1sigma_{b}" for b in rp.BANDS]


def mkrow(coarse, k, m, rule, pts, **kw):
    d = {c: "0.5" for c in COLS}
    d.update(coarse=coarse, k=str(k), matcher=m, rule=rule, mean_points=str(pts), unc_threshold_sigma="",
             reject_rate="", latency_source="matcher=main_run;render=timing_run", machine="H100 test")
    d.update(kw)
    return d


def write_csv(path, rows, cols=COLS):
    import csv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def synth(reject=False):
    rows = []
    for c in rp.COARSE_ORDER:
        for k in rp.KS:
            for i, m in enumerate(tuple(rp.NAMES)):
                rules = ["max_inliers", "first_accepted"] if m != "uasthn" else ["min_unc", "first_accepted"]
                if m == "uasthn" and reject:
                    rules += ["min_unc_reject", "first_accepted_reject"]
                for j, r in enumerate(rules):
                    kw = {}
                    if r.endswith("_reject"):
                        kw = dict(unc_threshold_sigma="2.5", reject_rate="0.25")
                    rows.append(mkrow(c, k, m, r, 1.2345 + i * 0.1 + j * 0.01 + k / 1000, **kw))
    return rows


def run(root, **kw):
    write_csv(os.path.join(root, "results", "fine_results.csv"), synth(**kw))
    rp.main(["--root", str(root)])
    return open(os.path.join(root, "RESULTS.md")).read()


def test_basic_tables_and_format(tmp_path):
    t = run(str(tmp_path))
    assert rp.MARKER in t and t.startswith("# Fine matching sweep results")
    main = t[:t.index("## Dropped matchers")]
    for m, n in rp.NAMES.items():
        assert (n in main) == (m not in rp.DROPPED)
    for h in ("## Definitions", "## Main table", "## Rule comparison", "## Coarse vs oracle", "## Altitude bands",
              "## Latency", "## Dropped matchers", "## Neighbour analysis"):
        assert h in t
    assert "| 1.266 |" in t or "| 1.267 |" in t    # 3 decimals (best xoftr, k=32: 1.2345+0.032)
    assert "1.26650" not in t
    assert "0.500" in t and "0.5000" not in t
    d = t[t.index("## Dropped matchers"):t.index("## Neighbour analysis")]
    assert "STHN (two-stage" in d and "UASTHN (CropTTA" in d and "6-9x slower" in d and "Frozen UASTHN" not in d
    assert "skipped" in t[t.index("## Neighbour analysis"):]


def test_marker_preserved(tmp_path):
    run(str(tmp_path))
    p = tmp_path / "RESULTS.md"
    txt = p.read_text()
    p.write_text("# My summary\n\nhand written\n\n" + txt[txt.index(rp.MARKER):])
    t = run(str(tmp_path))
    assert t.startswith("# My summary\n\nhand written")
    assert t.count(rp.MARKER) == 1


def test_reject_json_curve(tmp_path):
    write_csv(str(tmp_path / "results" / "tune" / "unc_curve.csv"), [
        dict(coarse="I_heldout", k="32", rule="min_unc_reject", s_c="2.5", mean_points="1.5", accept_rate="0.5",
             false_accept_rate="0.1"),
        dict(coarse="I_heldout", k="32", rule="min_unc_reject", s_c="inf", mean_points="1.1", accept_rate="0.8",
             false_accept_rate="0.3")],
        cols=["coarse", "k", "rule", "s_c", "mean_points", "accept_rate", "false_accept_rate"])
    os.makedirs(tmp_path / "frozen")
    (tmp_path / "frozen" / "uasthn_unc.json").write_text(json.dumps(
        {"min_unc": {"I_heldout": {"32": 2.5, "16": "inf"}}}))
    t = run(str(tmp_path), reject=True)
    assert "Frozen UASTHN unc_sigma thresholds" in t and "min_unc/I_heldout/k=32: 2.500" in t
    assert "k=16: inf" in t
    assert "min_unc_reject" not in t.split("## Dropped matchers")[0]


def test_empty_csv_does_not_crash(tmp_path):
    rp.main(["--root", str(tmp_path)])
    assert (tmp_path / "RESULTS.md").exists()


def test_best_rows_tie_prefers_first_accepted():
    rows = [mkrow("I_heldout", 32, "sthn", "max_inliers", 1.0), mkrow("I_heldout", 32, "sthn", "first_accepted", 1.0),
            mkrow("I_heldout", 32, "xoftr", "max_inliers", 1.0), mkrow("I_heldout", 32, "xoftr", "first_accepted", 0.9),
            mkrow("I_heldout", 32, "splg2048", "max_inliers", 0.8), mkrow("I_heldout", 32, "splg2048", "first_accepted", 1.1)]
    b = rp.best_rows(rows)
    assert b[("I_heldout", 32, "sthn")]["rule"] == "max_inliers = first_accepted"
    assert b[("I_heldout", 32, "xoftr")]["rule"] == "max_inliers"
    assert b[("I_heldout", 32, "splg2048")]["rule"] == "first_accepted"


def test_bands_one_k_per_config(tmp_path):
    t = run(str(tmp_path))
    sec = t[t.index("## Altitude bands"):t.index("## Latency")]
    sec = sec[sec.index("### I_heldout"):sec.index("### I_heldout") + 900].split("### oracle")[0]
    cfgs = [ln.split("|")[1].strip() for ln in sec.splitlines() if ln.startswith("| ") and "k=" in ln.split("|")[1]]
    cfgs = [c.rsplit(", k=", 1)[0] for c in cfgs]
    assert len(cfgs) == 3 and len(set(cfgs)) == 3


def test_marker_missing_backs_up(tmp_path, capsys):
    (tmp_path / "RESULTS.md").write_text("# hand written\nno marker\n")
    t = run(str(tmp_path))
    assert (tmp_path / "RESULTS.md.bak").read_text() == "# hand written\nno marker\n"
    assert "warning" in capsys.readouterr().out and rp.MARKER in t


def test_no_hostname_and_latency_row(tmp_path):
    rows = synth()
    for r in rows:
        r["machine"] = "secret-host / NVIDIA H100 NVL"
        if r["matcher"] == "xoftr":
            r["matcher_ms_p50"] = "99.0" if (r["coarse"], r["k"]) == ("I_heldout", "32") else "11.0"
    write_csv(os.path.join(str(tmp_path), "results", "fine_results.csv"), rows)
    rp.main(["--root", str(tmp_path)])
    t = (tmp_path / "RESULTS.md").read_text()
    assert "secret-host" not in t and "NVIDIA H100 NVL (shared, not the Orin)" in t
    lat = t[t.index("## Latency"):]
    assert "99.0" in lat and "I_heldout k=32" in lat


def test_neighbour_analysis(tmp_path):
    import numpy as np
    root = str(tmp_path)
    os.makedirs(tmp_path / "results" / "test" / "lists")
    np.savez(tmp_path / "results" / "test" / "lists" / "f1.npz", frame_id=np.array("f1"), true_e=np.array(0.0),
             true_n=np.array(0.0), tile_m=np.array(100.0))
    cols = ["frame_id", "matcher", "cand_idx", "e", "n", "hit", "in_H_heldout_rank", "in_I_heldout_rank",
            "in_oracle_rank", "accepted", "err_sigma"]
    def pr(m, e, hit, acc, i_rank, o_rank, es, idx=0):
        return dict(frame_id="f1", matcher=m, cand_idx=idx, e=e, n=0, hit=hit, in_H_heldout_rank="",
                    in_I_heldout_rank=i_rank, in_oracle_rank=o_rank, accepted=acc, err_sigma=es)
    rows = [pr("splg2048", 0, 1, 1, 1, 1, 0.5),            # hit
            pr("splg2048", 100, 0, 1, 2, "", 3.0),         # neighbour (retrieval only)
            pr("splg2048", 120, 0, 1, "", 2, 5.0),         # neighbour (oracle only)
            pr("splg2048", 400, 0, 1, 3, 3, 20.0),         # far (both)
            pr("splg2048", 100, 0, 0, 4, 4, 1.0),          # not accepted: ignored
            pr("sthn", 400, 0, 1, 1, 1, 20.0)]             # dropped matcher: ignored
    write_csv(str(tmp_path / "results" / "test" / "pairs.csv"), rows, cols=cols)
    t = run(root)
    sec = t[t.index("## Neighbour analysis"):]
    lines = {tuple(c.strip() for c in ln.split("|")[1:3]): [c.strip() for c in ln.split("|")[3:-1]]
             for ln in sec.splitlines() if ln.startswith("| SuperPoint + LightGlue (2048")}
    ret = lines[("SuperPoint + LightGlue (2048 kp)", "retrieval")]
    ora = lines[("SuperPoint + LightGlue (2048 kp)", "oracle")]
    assert ret == ["1", "1.000", "0.000", "1", "1.000", "0.000", "1", "0.000", "1.000"]
    assert ora == ["1", "1.000", "0.000", "1", "0.000", "0.000", "1", "0.000", "1.000"]
    assert "STHN" not in sec


def test_harden_section_absent_and_present(tmp_path):
    t = run(str(tmp_path))
    sec = t[t.index("## Hardening (consensus / learned acceptance)"):]
    assert "not run yet" in sec
    rows = []
    for rule, pts in (("first_accepted", 2.0), ("consensus", 3.5), ("consensus_best", 3.1), ("learned", 2.9)):
        rows.append(mkrow("I_heldout", 32, "splg2048", rule, pts, frac_gt_8sigma="0.01",
                          frozen_params="" if rule == "first_accepted" else "n_low=12;T=50;r=2;c_min=inf"))
    write_csv(os.path.join(str(tmp_path), "results", "harden_results.csv"), rows, cols=COLS + ["frac_gt_8sigma", "frozen_params"])
    t = run(str(tmp_path))
    sec = t[t.index("## Hardening (consensus / learned acceptance)"):]
    assert "not run yet" not in sec and "+1.500" in sec and "n_low=12;T=50;r=2;c_min=inf" in sec
    assert t.count(rp.MARKER) == 1
