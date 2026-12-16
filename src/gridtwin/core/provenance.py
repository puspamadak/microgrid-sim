"""Reproducibility metadata helpers shared by experiment runners."""

from __future__ import annotations

import subprocess
from pathlib import Path


def git_commit_sha(repository_root: str | Path | None = None) -> str | None:
    """Return the checked-out Git SHA, or ``None`` when Git metadata is unavailable."""
    root = (
        Path(repository_root)
        if repository_root is not None
        else Path(__file__).resolve().parents[3]
    )
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None
