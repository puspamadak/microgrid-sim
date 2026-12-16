"""Generate a self-contained offline HTML report for an experiment suite."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _cell(value: Any) -> str:
    if value is None:
        return "not available"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, sort_keys=True)
    return html.escape(str(value))


def _table(headers: tuple[str, ...], rows: list[tuple[Any, ...]]) -> str:
    head = "".join(f"<th>{html.escape(item)}</th>" for item in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{_cell(value)}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _image(path: Path, title: str) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        "<figure><img alt='"
        + html.escape(title, quote=True)
        + "' src='data:image/png;base64,"
        + encoded
        + "'><figcaption>"
        + html.escape(title)
        + "</figcaption></figure>"
    )


def _scenario_description(identifier: str, config: dict[str, Any]) -> str:
    loads = [
        f"{item['id']} (bus {item['bus']}, {item['active_power_kw']:g} kW, "
        f"priority {item['priority_weight']:g})"
        for item in config.get("loads", [])
    ]
    generation = [
        f"{source} {item['capacity_kw']:g} kW at bus {item['bus']}"
        for source in ("pv", "wind")
        if (item := config.get(source)) is not None
    ]
    battery = config.get("battery")
    battery_text = (
        f"{battery['capacity_kwh']:g} kWh at bus {battery['bus']}, "
        f"SOC {battery['initial_soc']:g} initially "
        f"({battery['min_soc']:g}–{battery['max_soc']:g})"
        if battery
        else "none configured"
    )
    limit_text = (
        "explicit line ratings configured"
        if config.get("line_ratings_ka")
        else "thermal limits not assessed (benchmark ratings are placeholders)"
    )
    return (
        f"{identifier}: {config['duration_hours']:g} h at "
        f"{config['timestep_minutes']} min; load {config.get('load_base_kw')} kW. "
        f"Loads: {', '.join(loads) or 'IEEE-33 benchmark loads'}. "
        f"DER: {', '.join(generation) or 'none'}. Battery: {battery_text}. "
        f"Grid import/export limits: {config.get('grid_import_limit_kw')} / "
        f"{config.get('grid_export_limit_kw')} kW. {limit_text}."
    )


def generate_suite_report(suite_directory: str | Path) -> Path:
    """Write an offline report with embedded plots, configurations, metrics, and failures."""
    root = Path(suite_directory)
    configuration = _read_json(root / "configuration.json")
    metadata = _read_json(root / "metadata.json")
    summary = _read_json(root / "suite_summary.json")
    manifest = _read_json(root / "run_manifest.json")
    metrics = _read_json(root / "metrics.json")
    scenario_configs = configuration["scenario_configurations"]

    scenario_rows = [
        (
            identifier,
            _scenario_description(identifier, scenario_config),
            scenario_config.get("min_voltage_pu"),
            scenario_config.get("max_voltage_pu"),
            scenario_config.get("max_line_loading_pct"),
            scenario_config.get("line_ratings_ka") or "not configured",
        )
        for identifier, scenario_config in sorted(scenario_configs.items())
    ]
    run_rows = [
        (
            item.get("scenario"),
            item.get("controller"),
            item.get("strategy"),
            item.get("random_seed"),
            item.get("status"),
            item.get("execution_time_seconds"),
            item.get("run_directory"),
            item.get("error"),
        )
        for item in manifest
    ]
    group_rows: list[tuple[Any, ...]] = []
    for group_id, group in sorted(summary["results_by_scenario_controller"].items()):
        statistics = group["metrics"]
        group_rows.append(
            (
                group_id,
                group["attempted_run_count"],
                group["completed_run_count"],
                group["infeasible_run_count"],
                group["assessment_incomplete_run_count"],
                group["failed_run_count"],
                group["feasibility_rate"],
                statistics.get("total_cost_including_unserved_energy", {}).get("mean"),
                statistics.get("total_unserved_energy_kwh", {}).get("mean"),
                statistics.get("weighted_unserved_energy_kwh", {}).get("mean"),
                statistics.get("renewable_utilization", {}).get("mean"),
                statistics.get("battery_throughput_kwh", {}).get("mean"),
                statistics.get("execution_time_seconds", {}).get("mean"),
                statistics.get("selected_objective_mean", {}).get("mean"),
                statistics.get("optimizer_feasibility_rate", {}).get("mean"),
            )
        )

    failure_rows = [
        (
            item.get("scenario"),
            item.get("controller"),
            item.get("random_seed"),
            item.get("error_type"),
            item.get("error"),
            item.get("run_directory"),
        )
        for item in manifest
        if item.get("status") == "failed"
    ]
    if not failure_rows:
        failure_rows = [("none", "All attempted runs have persisted run records.", "", "", "", "")]

    comparison_images = [
        _image(path, path.stem.replace("_", " ").title())
        for path in sorted((root / "plots").glob("*.png"))
    ]
    run_images: list[str] = []
    for item in manifest:
        if item.get("status") not in {
            "completed", "infeasible", "assessment_incomplete"
        }:
            continue
        run_directory = Path(item.get("run_directory", ""))
        for path in sorted((run_directory / "plots").glob("*.png")):
            run_images.append(
                _image(
                    path,
                    f"{item['scenario']} / {item['controller']} / seed "
                    f"{item['random_seed']}: {path.stem.replace('_', ' ')}",
                )
            )

    frequency = summary.get("frequency_analysis", {"status": "not_configured"})
    frequency_summary = frequency.get("summary", {})
    frequency_rows = [
        (key.replace("_", " "), value)
        for key, value in sorted(frequency_summary.items())
        if isinstance(value, (str, int, float, bool)) or value is None
    ]
    frequency_plot = None
    if frequency.get("run_directory"):
        candidate = Path(frequency["run_directory"]) / "plots" / "frequency_response.png"
        if candidate.is_file():
            frequency_plot = _image(candidate, "Reduced-order dynamic frequency response")

    versions = metadata.get("software_versions", {})
    version_rows = [
        (name, value) for name, value in sorted(versions.items())
    ] + [
        ("Git commit SHA", metadata.get("git_commit_sha")),
        ("Suite fingerprint", summary.get("suite_fingerprint")),
        ("Random seeds", summary.get("seed_values")),
    ]

    body = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GridTwin Experiment Suite {html.escape(summary['suite_id'])}</title>
<style>
:root {{ color-scheme: light; font-family: system-ui, sans-serif; color: #17212b; background: #f3f6f8; }}
body {{ max-width: 1280px; margin: 0 auto; padding: 1.5rem; line-height: 1.5; }}
header, section {{ background: white; border: 1px solid #d5dee5; border-radius: 8px; padding: 1rem 1.25rem; margin: 1rem 0; }}
h1, h2 {{ color: #183b56; }} h1 {{ margin-bottom: .2rem; }}
.status {{ display: inline-block; padding: .2rem .6rem; border-radius: 1rem; background: #e2edf4; font-weight: 650; }}
.table-wrap {{ overflow-x: auto; }} table {{ border-collapse: collapse; width: 100%; font-size: .9rem; }}
th, td {{ border: 1px solid #d5dee5; padding: .45rem; text-align: left; vertical-align: top; }}
th {{ background: #eaf1f5; }} td {{ overflow-wrap: anywhere; }}
.gallery {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem; }}
figure {{ margin: 0; border: 1px solid #d5dee5; padding: .5rem; border-radius: 6px; background: #fff; }}
img {{ display: block; width: 100%; height: auto; }} figcaption {{ font-size: .85rem; padding-top: .4rem; }}
.note {{ border-left: 4px solid #a57615; padding: .6rem .8rem; background: #fff8e6; }}
code {{ overflow-wrap: anywhere; }} footer {{ color: #526371; font-size: .85rem; padding: 1rem 0; }}
</style>
</head>
<body>
<header>
<h1>GridTwin Simulation Experiment Suite</h1>
<p>Suite <code>{html.escape(summary['suite_id'])}</code> ·
<span class="status">{html.escape(summary['status'])}</span></p>
<p>Matched rule-based and optimization EMS runs across six IEEE-33 operating scenarios.
This report is self-contained and works offline.</p>
<p>Attempts: {summary['run_count']} · seeds: {_cell(summary['seed_values'])} ·
completed: {summary['status_counts']['completed']} ·
infeasible: {summary['status_counts']['infeasible']} ·
failed: {summary['status_counts']['failed']} ·
resumed/skipped: {summary.get('skipped_run_count', 0)}</p>
</header>

<section><h2>Reproducibility and software</h2>
{_table(("Item", "Value"), version_rows)}
<p>Configuration and per-run metadata retain profiles, equipment, EMS parameters,
solver settings, random seeds, and measured execution time.</p></section>

<section><h2>Scenario definitions and equipment</h2>
{_table(("Scenario", "Configuration and assumptions", "Vmin (pu)", "Vmax (pu)",
         "Line-loading limit (%)", "Explicit line ratings (kA)"), scenario_rows)}
</section>

<section><h2>Controller comparison</h2>
<p>Physical comparison metrics come from persisted simulation outcomes; optimizer objectives
are reported separately and are not used as a substitute for dispatch results. Mean and sample
standard deviation are available in <code>suite_summary.json</code> for each metric.</p>
{_table(("Scenario / controller", "Attempts", "Completed", "Infeasible",
 "Assessment incomplete", "Failed",
         "Feasibility rate", "Mean operating cost", "Mean unserved energy (kWh)",
         "Mean weighted unserved (kWh·weight)", "Mean renewable utilization",
         "Mean battery throughput (kWh)", "Mean runtime (s)",
         "Mean selected objective", "Optimizer feasibility rate"), group_rows)}
<div class="gallery">{''.join(comparison_images)}</div>
</section>

<section><h2>Run execution status</h2>
{_table(("Scenario", "Controller", "Algorithm", "Seed", "Status", "Runtime (s)",
         "Run directory", "Failure"), run_rows)}
<h3>Failures and infeasible runs</h3>
{_table(("Scenario", "Controller", "Seed", "Error type", "Reason", "Artifacts"),
        failure_rows)}
</section>

<section><h2>Per-run dispatch, load, and network results</h2>
<p>Each run directory contains configuration, metadata, summary, timeseries, source dispatch,
per-load results, network snapshots, power-flow snapshots, bus voltages, branch results,
constraint violations, and simulation log. Per-run plots below are generated from these saved
measurements; unavailable measurements remain explicit.</p>
<div class="gallery">{''.join(run_images)}</div>
</section>

<section><h2>Frequency-response analysis (separate model)</h2>
<p>Status: {_cell(frequency.get('status'))}. This is a reduced-order dynamic frequency study,
separate from steady-state IEEE-33 AC power flow. It does not establish network transient stability.</p>
{_table(("Metric", "Value"), frequency_rows)}
{f"<div class='gallery'>{frequency_plot}</div>" if frequency_plot else
 "<p>Frequency-response plot unavailable; see frequency status and run artifacts.</p>"}
</section>

<section><h2>Constraints, model assumptions, and limitations</h2>
<ul>
<li>Power balance, battery state of charge, dispatch interventions, AC convergence,
voltage constraints, and configured thermal constraints are evaluated separately.</li>
<li>The unmodified pandapower case33bw contains placeholder 99999 kA branch ratings.
Runs without explicit line ratings have no thermal-feasibility assessment; their loading
percentages are not physical ratings.</li>
<li>The network-constraints scenario uses explicit 0.15 kA screening limits as a study
assumption. These are not verified conductor ampacities or a validated benchmark case.</li>
<li>DER use unity-power-factor defaults except the islanding scenario's grid-forming
battery, which has a Volt-var inverter. No STATCOM is configured; load reactive demand
follows configured power factors.</li>
<li>The islanding case disables utility exchange in EMS dispatch but the IEEE-33 AC
solver does not model islanded slack-bus reconfiguration; AC results during the outage
are diagnostic only, not a validated islanded network solution.</li>
<li>AC power flow is steady-state at independent snapshots. It does not provide frequency
stability, electromagnetic transient, protection, synchronization, or dynamic voltage evidence.</li>
<li>Frequency response uses a separate reduced-order aggregate model; it is not coupled to
the IEEE-33 AC network.</li>
<li>Profiles are deterministic synthetic inputs. Optimizers are heuristic; no MILP,
global-optimality, statistical-significance, or hardware-performance claim is made.</li>
</ul>
</section>

<section><h2>Suite outputs</h2>
<p>Machine-readable summary: <code>suite_summary.json</code>.
Per-run metrics: <code>metrics.json</code>. Attempt history:
<code>run_manifest.json</code>. Configuration: <code>configuration.json</code>.
Execution log: <code>execution.log</code>. Comparison plots: <code>plots/</code>.
Dynamic frequency artifacts, when configured, are under <code>frequency/</code>.</p>
</section>
<footer>Generated by GridTwin {html.escape(str(versions.get('gridtwin', 'unknown')))}.
This report embeds all images and uses no external CSS, JavaScript, or image resources.</footer>
</body></html>
"""
    path = root / "report.html"
    path.write_text(body, encoding="utf-8")
    return path
