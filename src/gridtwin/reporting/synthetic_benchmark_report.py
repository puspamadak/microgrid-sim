"""Generate an offline HTML report for synthetic benchmark data."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _table(headers: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    head = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    body = "".join(
        "<tr>" + "".join(
            f"<td>{html.escape(str(row.get(header, '')))}</td>" for header in headers
        ) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def generate_synthetic_benchmark_report(directory: str | Path) -> Path:
    root = Path(directory)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    configuration = json.loads((root / "configuration.json").read_text(encoding="utf-8"))
    summaries = _read_csv(root / "summary.csv")
    plots = sorted((root / "plots").glob("*.png"))
    image_tags = "".join(
        f"<figure><img src='{plot.name}' alt='{html.escape(plot.stem)}'>"
        f"<figcaption>{html.escape(plot.stem.replace('_', ' ').title())}</figcaption></figure>"
        for plot in plots
    )
    headers = (
        "scenario", "controller", "algorithm", "statcom",
        "total_load_demand_kwh", "total_unserved_energy_kwh",
        "weighted_unserved_energy_kwh", "grid_import_kwh",
        "renewable_utilization", "active_loss_kwh",
        "synthetic_operating_cost",
    )
    report = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Synthetic IEEE-33 EMS Benchmark</title>
<style>
body {{font-family: Arial, sans-serif; margin: 2rem; color: #1f2937}}
.warning {{background:#fff3cd; border:1px solid #d97706; padding:1rem}}
table {{border-collapse:collapse; width:100%; font-size:12px}}
th,td {{border:1px solid #d1d5db; padding:.35rem; text-align:right}}
th {{background:#f3f4f6}} td:first-child, th:first-child {{text-align:left}}
.table-wrap {{overflow-x:auto}} figure {{margin:1.5rem 0}} img {{max-width:100%}}
</style></head><body>
<h1>Synthetic IEEE-33 EMS Benchmark</h1>
<div class="warning"><strong>Data quality notice:</strong> this report uses fully synthetic data. No AC power flow or physical simulation was performed. Metrics and
comparative patterns are generated for plotting and format validation, not physical
research findings.</div>
<h2>Dataset metadata</h2>
<pre>{html.escape(json.dumps(metadata, indent=2, sort_keys=True))}</pre>
<h2>Network/device configuration</h2>
<pre>{html.escape(json.dumps(configuration, indent=2, sort_keys=True))}</pre>
<h2>Per-case summary</h2>
<div class="table-wrap">{_table(headers, summaries)}</div>
<h2>Plots</h2>{image_tags}
</body></html>
"""
    path = root / "report.html"
    path.write_text(report, encoding="utf-8")
    return path
