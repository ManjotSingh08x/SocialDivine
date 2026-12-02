"""Offline checks for the Colab takeover scripts: bash -n, checkpoint-fraction parser, dry-run (no `colab new`)."""
import json
import os
import stat
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

COLAB = Path(__file__).resolve().parents[1] / "colab"
CRE = COLAB.parents[1]
sys.path.insert(0, str(COLAB))
import takeover_lib as tl  # noqa: E402

LOG = [
    {"event": "start", "seen": 0},
    {"event": "checkpoint", "seen": 30000, "fraction": 0.05},
    {"event": "step", "loss": 1.0, "fraction": 0.9},          # not a checkpoint event: ignored
    {"event": "checkpoint", "seen": 60000, "fraction": 0.1},
]


def test_bash_syntax():
    for p in (COLAB / "colab_takeover.sh", COLAB / "colab_train.sh", COLAB / "takeover_watch.sh",
              CRE / "fine_retrieval_exp" / "train_chain.sh"):
        assert subprocess.run(["bash", "-n", str(p)]).returncode == 0, p


def test_max_fraction():
    lines = [json.dumps(d) for d in LOG] + ["{broken json"]
    assert tl.max_fraction(lines) == 0.1
    assert tl.max_fraction([json.dumps(LOG[0])]) == 0.0
    assert tl.max_fraction([]) == 0.0


def test_release_and_quiet():
    now = datetime.now(timezone.utc)
    f = lambda t: t.strftime("%Y-%m-%dT%H:%M:%S.123456789Z")  # noqa: E731
    e = [{"Path": "TAKEOVER", "ModTime": f(now - timedelta(minutes=5))},
         {"Path": "RELEASED_h100", "ModTime": f(now - timedelta(minutes=1))},
         {"Path": "run_a/last.pt", "ModTime": f(now - timedelta(minutes=20))}]
    assert tl.released_after_takeover(e)
    assert not tl.released_after_takeover([e[0], {"Path": "RELEASED_h100", "ModTime": f(now - timedelta(minutes=9))}])
    assert tl.quiet_for(e, 600)
    e[2]["ModTime"] = f(now - timedelta(minutes=2))
    assert not tl.quiet_for(e, 600)


def test_dry_run_never_calls_colab_new(tmp_path):
    bindir = tmp_path / "bin"; bindir.mkdir()
    calls = tmp_path / "calls.txt"
    for name in ("colab", "rclone", "ssh"):
        p = bindir / name
        p.write_text(f'#!/bin/sh\necho "{name} $*" >> {calls}\nexit 1\n')
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", HOME=str(tmp_path), TAKEOVER_DRY_RUN="1")
    r = subprocess.run(["bash", str(COLAB / "colab_takeover.sh")], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "DRY-RUN would run: colab new -s fre-colab-gpu --gpu H100 --high-mem" in r.stdout
    assert "--gpu A100" in r.stdout and "selfstop_install.sh" in r.stdout and "TAKEOVER" in r.stdout
    assert not calls.exists() or "colab new" not in calls.read_text()
