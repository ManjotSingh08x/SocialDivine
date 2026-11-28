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
    e = {k: v for k, v in os.environ.items() if k not in ("PY", "CAEVL_DIR", "CRE_DINO_DIR", "FINE_MATCHERS", "RENDER_IMPL", "RENDER_THREADS")}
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
