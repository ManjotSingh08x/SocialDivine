"""kratos_run.sh must not demand CAEVL weights for steps that do not use them (fine sweep on a bare machine)."""
import os
import shutil
import subprocess

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "kratos_run.sh")

STUB = """#!/usr/bin/env bash
if [ "${1:-}" = "-c" ]; then
  case "$2" in
    *PROCESSED_DIR*) echo "$STUB_ROOT/processed" ;;
    *REPORTS_DIR*) echo "$STUB_ROOT/reports" ;;
    *) echo "unexpected -c: $2" >&2; exit 3 ;;
  esac
  exit 0
fi
echo "$*" >> "$STUB_ROOT/calls.log"
exit 0
"""


@pytest.fixture
def repo(tmp_path):
    cre = tmp_path / "coarse-retrieval-explore"
    cre.mkdir()
    shutil.copy(SRC, cre / "kratos_run.sh")
    py = tmp_path / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(STUB)
    py.chmod(0o755)
    return tmp_path


def run(repo, *steps, **env):
    e = {k: v for k, v in os.environ.items() if k not in ("PY", "CAEVL_DIR", "CRE_DINO_DIR", "FINE_MATCHERS", "FINE_KP_MATCHERS", "RENDER_IMPL", "RENDER_THREADS")}
    e.update(STUB_ROOT=str(repo), **env)
    return subprocess.run(["bash", str(repo / "coarse-retrieval-explore" / "kratos_run.sh"), *steps],
                          env=e, capture_output=True, text=True, timeout=60)


def calls(repo):
    p = repo / "calls.log"
    return p.read_text().splitlines() if p.exists() else []


def test_fine_score_needs_no_caevl_weights(repo):
    assert not (repo / "weights").exists()
    r = run(repo, "fine_score")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "missing" not in r.stderr
    c = calls(repo)
    assert len(c) == 1 and c[0].startswith("fine_sweep/score.py --split test")


def test_fine_test_needs_no_caevl_weights(repo):
    r = run(repo, "fine_test", FINE_MATCHERS="splg2048", RENDER_IMPL="s4_512")
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls(repo) == ["fine_sweep/run.py --split test --fine splg2048 --render-impl s4_512 --render-threads 0"]


def test_fine_test_s0_render_threads(repo):
    r = run(repo, "fine_test", FINE_MATCHERS="splg2048", RENDER_IMPL="s0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls(repo) == ["fine_sweep/run.py --split test --fine splg2048 --render-impl s0 --render-threads 4"]


@pytest.mark.parametrize("step", ["caevl", "report"])
def test_caevl_steps_still_require_weights(repo, step):
    r = run(repo, step)
    assert r.returncode == 1
    assert "missing" in r.stderr and "caevl_all_scenes_vicregl.pt (set CAEVL_DIR)" in r.stderr
    assert calls(repo) == []


def test_fine_tune_kp_step(repo):
    r = run(repo, "fine_tune_kp", RENDER_IMPL="s4_512")
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls(repo) == [f"fine_sweep/run.py --split tune --fine {m} --render-impl s4_512 --render-threads 0"
                           for m in ("minimalg2048", "splg2048")]


def test_fine_cluster_step(repo):
    r = run(repo, "fine_cluster", RENDER_IMPL="s4_512", FINE_KP_MATCHERS="minimalg2048 splg2048")
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls(repo) == [f"fine_sweep/run.py --split {sp} --fine {m} --crops cluster --render-impl s4_512 "
                           "--render-threads 0" for sp in ("tune", "test") for m in ("minimalg2048", "splg2048")]


def test_fine_cluster_skips_done(repo):
    d = repo / "coarse-retrieval-explore" / "fine_sweep" / "results" / "tune" / "logs"
    d.mkdir(parents=True)
    (d / "run_minimalg2048_cl.done").write_text("x")
    r = run(repo, "fine_cluster", FINE_KP_MATCHERS="minimalg2048")
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls(repo) == ["fine_sweep/run.py --split test --fine minimalg2048 --crops cluster --render-impl s4_512 "
                           "--render-threads 0"]


def test_fine_harden_step_runs_once(repo):
    r = run(repo, "fine_harden", FINE_KP_MATCHERS="minimalg2048 splg2048")
    assert r.returncode == 0, r.stdout + r.stderr
    hm = "minimalg2048,minimalg2048_cl,splg2048,splg2048_cl"
    assert calls(repo) == [f"fine_sweep/harden.py --split tune --select --matchers {hm}",
                           f"fine_sweep/harden.py --split test --frozen --matchers {hm}"]
    res = repo / "coarse-retrieval-explore" / "fine_sweep" / "results"
    res.mkdir(parents=True)
    (res / "harden_results.csv").write_text("x\n")
    (repo / "calls.log").unlink()
    r = run(repo, "fine_harden")
    assert r.returncode == 0 and calls(repo) == [] and "not reselecting" in r.stdout


def test_default_steps_exclude_fine_and_scripts_parse():
    here = os.path.dirname(SRC)
    for rel in ("kratos_run.sh", "fine_sweep/job.sh", "fine_sweep/watchdog.sh", "fine_sweep/relaunch.sh"):
        assert subprocess.run(["bash", "-n", os.path.join(here, rel)]).returncode == 0, rel
    wd = open(os.path.join(here, "fine_sweep", "watchdog.sh")).read()
    assert "[harden]=fine_harden" in wd and 'JOB_NAMES="lg mlg harden"' in wd
    job = open(os.path.join(here, "fine_sweep", "job.sh")).read()
    assert "harden)" in job and "fine_tune_kp fine_cluster fine_harden fine_score" in job
