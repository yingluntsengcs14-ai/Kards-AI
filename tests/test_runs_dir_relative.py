"""A relative KARDS_RUNS_DIR (start_training.py --runs runs\\selfplay_v3) must
resolve to one folder for every subprocess (2026-12-14 regression)."""
import os
from pathlib import Path

from ai import runtime


def test_relative_runs_dir_is_not_nested(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KARDS_RUNS_DIR", os.path.join("runs", "selfplay_v3"))
    runs = runtime.runs_dir()
    assert runs == (tmp_path / "runs" / "selfplay_v3").resolve()
    # auto_train passes RUNS/<file> to train.py, which resolves it again:
    assert runtime.runtime_path(str(runs / "candidate.pt"), "x.pt") == runs / "candidate.pt"
    assert runtime.runtime_path(os.path.join("runs", "candidate.pt"), "x.pt") == runs / "candidate.pt"
