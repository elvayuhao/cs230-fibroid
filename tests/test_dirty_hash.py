"""dirty_diff_hash must include untracked file BYTES, not just names."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fibroid.experiment import dirty_diff_hash


def test_dirty_hash_changes_when_untracked_bytes_change(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.check_call(["git", "init"], cwd=repo)
    subprocess.check_call(["git", "config", "user.email", "test@example.com"], cwd=repo)
    subprocess.check_call(["git", "config", "user.name", "test"], cwd=repo)
    tracked = repo / "tracked.txt"
    tracked.write_text("base\n")
    subprocess.check_call(["git", "add", "tracked.txt"], cwd=repo)
    subprocess.check_call(["git", "commit", "-m", "init"], cwd=repo)

    untracked = repo / "fibroid_ext.py"
    untracked.write_text("version = 1\n")
    h1 = dirty_diff_hash(repo)

    # Same filename, different bytes must change the digest.
    untracked.write_text("version = 2\n")
    h2 = dirty_diff_hash(repo)
    assert h1 != h2

    # Restoring bytes restores digest.
    untracked.write_text("version = 1\n")
    h3 = dirty_diff_hash(repo)
    assert h3 == h1
