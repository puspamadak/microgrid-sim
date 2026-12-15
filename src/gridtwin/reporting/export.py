"""Portable machine-readable experiment result export."""

import json
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

from gridtwin.experiments.runner import ExperimentRecord


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Enum):
        return _jsonable(value.value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump(mode="json"))
    if hasattr(value, "item") and callable(value.item):
        return _jsonable(value.item())
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"cannot serialize result value of type {type(value).__name__}")


def _record_payload(records: ExperimentRecord | Sequence[ExperimentRecord]) -> Any:
    if isinstance(records, ExperimentRecord):
        return _jsonable(records)
    return [_jsonable(record) for record in records]


def export_json(
    record: ExperimentRecord | Sequence[ExperimentRecord], path: str | Path
) -> None:
    """Write deterministic JSON for one record or a batch of records."""

    Path(path).write_text(
        json.dumps(_record_payload(record), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _table_rows(records: Sequence[ExperimentRecord]) -> list[dict[str, Any]]:
    if not records:
        raise ValueError("at least one experiment record is required")
    rows = _record_payload(records)
    return [
        {
            key: value if value is None or isinstance(value, (str, int, float, bool)) else json.dumps(
                value, sort_keys=True, allow_nan=False
            )
            for key, value in row.items()
        }
        for row in rows
    ]


def export_csv(records: Sequence[ExperimentRecord], path: str | Path) -> None:
    """Write one flat CSV row per run; nested records are JSON-valued columns."""

    import pandas as pd

    pd.DataFrame(_table_rows(records)).to_csv(path, index=False)


def export_parquet(records: Sequence[ExperimentRecord], path: str | Path) -> None:
    """Write a typed tabular Parquet file; nested records are JSON-valued columns."""

    import pandas as pd

    try:
        pd.DataFrame(_table_rows(records)).to_parquet(path, index=False)
    except ImportError as error:
        raise RuntimeError(
            "Parquet export requires a pandas Parquet engine; install pyarrow or fastparquet"
        ) from error


def export_batch(records: Sequence[ExperimentRecord], directory: str | Path) -> dict[str, Path]:
    """Write a batch in all supported formats and return output paths."""

    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": output / "experiments.json",
        "csv": output / "experiments.csv",
        "parquet": output / "experiments.parquet",
    }
    export_json(records, paths["json"])
    export_csv(records, paths["csv"])
    export_parquet(records, paths["parquet"])
    return paths
