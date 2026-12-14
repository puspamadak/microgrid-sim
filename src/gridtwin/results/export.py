"""Portable machine-readable result export."""

import json
from dataclasses import asdict
from pathlib import Path

from gridtwin.experiments.runner import ExperimentRecord


def export_json(record: ExperimentRecord, path: str | Path) -> None:
    """Write a deterministic JSON representation of an experiment record."""

    Path(path).write_text(json.dumps(asdict(record), indent=2, sort_keys=True) + "\n", encoding="utf-8")
