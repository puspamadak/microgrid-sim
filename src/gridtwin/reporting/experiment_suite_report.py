"""Generate a self-contained offline HTML report for an experiment suite."""

from __future__ import annotations

import base64
import csv
import html
import json
from math import isfinite
from pathlib import Path
from typing import Any

from gridtwin.network.branch_metrics import validate_branch_rating_ka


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


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def _line_rating_summary(config: dict[str, Any]) -> str:
    ratings = config.get("line_ratings_ka") or []
    if not ratings:
        return "not configured"
    parts = []
    for entry in ratings:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            parts.append("invalid rating entry")
            continue
        line_id, rating_ka = entry
        valid_rating, reason = validate_branch_rating_ka(rating_ka)
        if valid_rating is None:
            parts.append(f"line {line_id}: N/A ({reason})")
        else:
            parts.append(f"line {line_id}: {valid_rating:g} kA")
    return "; ".join(parts)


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
    generation = []
    for key in ("pv", "pvs", "wind", "winds"):
        devices = config.get(key, [])
        if not isinstance(devices, list):
            devices = [devices] if devices else []
        generation.extend(
            f"{key.rstrip('s')} {item['capacity_kw']:g} kW at bus {item['bus']}"
            for item in devices
        )
    batteries = config.get("batteries", [])
    if not isinstance(batteries, list):
        batteries = [batteries] if batteries else []
    battery = config.get("battery")
    if battery:
        batteries.append(battery)
    battery_text = ", ".join(
        f"{item['capacity_kwh']:g} kWh at bus {item['bus']}, "
        f"SOC {item['initial_soc']:g} initially "
        f"({item['min_soc']:g}–{item['max_soc']:g})"
        for item in batteries
    ) or "none configured"
    ratings = config.get("line_ratings_ka") or []
    valid_rating_count = sum(
        validate_branch_rating_ka(item[1])[0] is not None
        for item in ratings
        if isinstance(item, (list, tuple)) and len(item) == 2
    )
    limit_text = (
        f"thermal ratings configured for {valid_rating_count} branches; "
        "other branches remain unassessed"
        if valid_rating_count
        else "thermal limits not assessed (benchmark ratings are placeholders or unavailable)"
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
    input_data_scenarios = configuration.get("input_data_scenarios", {})
    input_dataset_directory = configuration.get("input_dataset_directory")

    scenario_rows = [
        (
            identifier,
            _scenario_description(identifier, scenario_config)
            + (
                f" Profiles imported from dataset scenario "
                f"{input_data_scenarios[identifier]!r}."
                if identifier in input_data_scenarios
                else ""
            ),
            scenario_config.get("min_voltage_pu"),
            scenario_config.get("max_voltage_pu"),
            scenario_config.get("max_line_loading_pct"),
            _line_rating_summary(scenario_config),
        )
        for identifier, scenario_config in sorted(scenario_configs.items())
    ]
    run_rows = [
        (
            item.get("scenario"),
            item.get("input_data_scenario"),
            item.get("controller"),
            item.get("strategy"),
            item.get("statcom_mode"),
            item.get("random_seed"),
            item.get("status"),
            item.get("execution_time_seconds"),
            item.get("run_directory"),
            item.get("error"),
        )
        for item in manifest
    ]
    group_rows: list[tuple[Any, ...]] = []
    comparison_groups = summary.get(
        "results_by_scenario_strategy_statcom",
        summary["results_by_scenario_controller"],
    )
    for group_id, group in sorted(comparison_groups.items()):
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
            item.get("strategy"),
            item.get("statcom_mode"),
            item.get("random_seed"),
            item.get("error_type"),
            item.get("error"),
            item.get("run_directory"),
        )
        for item in manifest
        if item.get("status") == "failed"
    ]
    if not failure_rows:
        failure_rows = [
            ("none", "All attempted runs have persisted run records.", "", "", "", "", "", "")
        ]

    comparison_images = [
        _image(path, path.stem.replace("_", " ").title())
        for path in sorted((root / "plots").glob("*.png"))
    ]
    profile_source_note = (
        f"<p>Physical simulations use profiles imported from "
        f"<code>{html.escape(str(input_dataset_directory))}</code>; the source "
        "profiles and branch ratings remain synthetic dataset assumptions.</p>"
        if input_dataset_directory
        else ""
    )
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
                    f"{item['scenario']} / {item.get('strategy', item['controller'])} / "
                    f"STATCOM {item.get('statcom_mode', 'configured')} / seed "
                    f"{item['random_seed']}: {path.stem.replace('_', ' ')}",
                )
            )

    network_summary_rows: list[tuple[Any, ...]] = []
    branch_details_rows: list[tuple[Any, ...]] = []
    for item in manifest:
        if item.get("status") not in {
            "completed", "infeasible", "assessment_incomplete"
        }:
            continue
        run_directory = Path(item.get("run_directory", ""))
        bus_rows = _read_csv(run_directory / "bus_voltages.csv")
        branch_rows = _read_csv(run_directory / "line_loadings.csv")
        flow_rows = _read_csv(run_directory / "power_flow.csv")
        if not bus_rows or not branch_rows:
            continue
        run_label = (
            item.get("scenario"),
            item.get("strategy", item.get("controller")),
            item.get("statcom_mode", "configured"),
            item.get("random_seed"),
        )
        bus_ids = {row.get("bus") for row in bus_rows if row.get("bus")}
        branch_ids = {
            row.get("branch_id") or row.get("line")
            for row in branch_rows
            if row.get("branch_id") or row.get("line")
        }
        voltages = [
            value for row in bus_rows
            if row.get("in_service", "").lower() == "true"
            and (value := _number(row.get("voltage_pu"))) is not None
        ]
        measured_currents = [
            (row, value)
            for row in branch_rows
            if (value := _number(row.get("current_a"))) is not None
        ]
        maximum_current = max(measured_currents, key=lambda pair: pair[1], default=None)
        rated_branches = {
            row.get("branch_id") or row.get("line")
            for row in branch_rows
            if (_number(row.get("rated_current_a")) or 0) > 0
        }
        config_for_run = _read_json(run_directory / "configuration.json")
        power_flow_summary = _read_json(run_directory / "summary.json").get(
            "power_flow", {}
        )
        loading_limit = _number(config_for_run.get("max_line_loading_pct"))
        overload_rows = [
            row for row in branch_rows
            if loading_limit is not None
            and (loading := _number(row.get("loading_percent"))) is not None
            and loading > loading_limit
        ]
        loss_rows = [
            row for row in flow_rows
            if row.get("converged", "").lower() == "true"
        ]
        active_losses_kw = [
            value for row in loss_rows
            if (value := _number(row.get("active_losses_kw"))) is not None
        ]
        reactive_losses_kvar = [
            value for row in loss_rows
            if (value := _number(row.get("reactive_losses_kvar"))) is not None
        ]
        network_summary_rows.append(
            (
                *run_label,
                len(bus_ids),
                len(branch_ids),
                min(voltages) if voltages else None,
                max(voltages) if voltages else None,
                sum(active_losses_kw) / len(active_losses_kw) if active_losses_kw else None,
                sum(reactive_losses_kvar) / len(reactive_losses_kvar) if reactive_losses_kvar else None,
                power_flow_summary.get("active_losses_kwh"),
                power_flow_summary.get("reactive_losses_kvarh"),
                maximum_current[1] if maximum_current else None,
                (
                    maximum_current[0].get("branch_id")
                    or maximum_current[0].get("line")
                    if maximum_current else None
                ),
                len(rated_branches),
                len(branch_ids - rated_branches),
                len(overload_rows) if rated_branches else "N/A",
            )
        )
        final_step = max(
            (_number(row.get("step")) for row in branch_rows if _number(row.get("step")) is not None),
            default=None,
        )
        for row in sorted(
            (
                branch for branch in branch_rows
                if final_step is not None and _number(branch.get("step")) == final_step
            ),
            key=lambda branch: int(branch.get("line") or 0),
        ):
            branch_details_rows.append(
                (
                    *run_label,
                    row.get("branch_id") or f"line_{int(row.get('line') or 0):02d}",
                    row.get("from_bus"),
                    row.get("to_bus"),
                    _number(row.get("active_power_from_kw")),
                    _number(row.get("reactive_power_from_kvar")),
                    _number(row.get("current_a")),
                    _number(row.get("rated_current_a")),
                    (
                        f"{_number(row.get('loading_percent')):.4g}"
                        if _number(row.get("loading_percent")) is not None
                        else "N/A"
                    ),
                    _number(row.get("relative_current_utilization_percent")),
                    _number(row.get("active_loss_kw")),
                    _number(row.get("reactive_loss_kvar")),
                    "In service" if row.get("in_service", "").lower() == "true" else "Out of service",
                    row.get("rating_unavailable_reason") or "",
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
    statcom_devices = {
        (device.get("bus"), device.get("rated_reactive_power_kvar"))
        for scenario_config in scenario_configs.values()
        for device in scenario_config.get("statcoms", [])
    }
    configured_statcom_modes = configuration.get("manifest", {}).get(
        "statcom_modes", ["configured"]
    )
    statcom_mode_note = (
        "The configured STATCOM mode is used."
        if "configured" in configured_statcom_modes
        else "Cases include STATCOM "
        + " and ".join(configured_statcom_modes)
        + "."
    )
    statcom_note = (
        "Configured STATCOM(s): "
        + ", ".join(
            f"bus {bus}, {rating:g} kvar rated"
            for bus, rating in sorted(statcom_devices)
        )
        + ". "
        + statcom_mode_note
        if statcom_devices
        else "No STATCOM is configured."
    )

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
<p>Matched EMS strategy and STATCOM-mode runs across
{summary['scenario_count']} IEEE-33 operating scenarios
({summary['strategy_count']} strategies; {summary['statcom_mode_count']} STATCOM modes).
This report is self-contained and works offline. All suite comparison plots and
available per-run simulation plots are embedded below.</p>
{profile_source_note}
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

<section><h2>Strategy and STATCOM comparison</h2>
<p>Physical comparison metrics come from persisted simulation outcomes; optimizer objectives
are reported separately and are not used as a substitute for dispatch results. Mean and sample
standard deviation are available in <code>suite_summary.json</code> for each metric.</p>
{_table(("Scenario / strategy / STATCOM", "Attempts", "Completed", "Infeasible",
 "Assessment incomplete", "Failed",
         "Feasibility rate", "Mean operating cost", "Mean unserved energy (kWh)",
         "Mean weighted unserved (kWh·weight)", "Mean renewable utilization",
         "Mean battery throughput (kWh)", "Mean runtime (s)",
         "Mean selected objective", "Optimizer feasibility rate"), group_rows)}
<div class="gallery">{''.join(comparison_images)}</div>
</section>

<section><h2>Run execution status</h2>
{_table(("Scenario", "Input dataset scenario", "Controller", "Strategy", "STATCOM",
         "Seed",
         "Status", "Runtime (s)", "Run directory", "Failure"), run_rows)}
<h3>Failures and infeasible runs</h3>
{_table(("Scenario", "Controller", "Strategy", "STATCOM", "Seed", "Error type",
         "Reason", "Artifacts"),
        failure_rows)}
</section>

<section><h2>Per-run dispatch, load, and network results</h2>
<p>Each run directory contains configuration, metadata, summary, timeseries, source dispatch,
per-load results, network snapshots, power-flow snapshots, bus voltages, branch results,
constraint violations, and simulation log. Per-run plots below are generated from these saved
measurements; unavailable measurements remain explicit.</p>
<h3>Network summary</h3>
{_table(("Scenario", "Strategy", "STATCOM", "Seed", "Buses", "Branches",
         "Minimum voltage (p.u.)",
         "Maximum voltage (p.u.)", "Mean active losses (kW)", "Mean reactive losses (kvar)",
         "Active loss energy (kWh)", "Reactive loss energy (kvarh)",
         "Maximum branch current (A)", "Branch with maximum current",
         "Branches with valid ratings", "Branches without valid ratings",
         "Genuine thermal overload events"), network_summary_rows)}
<h3>Branch details at each run's final converged snapshot</h3>
<p>Thermal loading percentages are reported only when valid branch current ratings are available.
Relative current utilization is a visualization metric normalized against the maximum observed
branch current in the selected snapshot or simulation and does not represent thermal capacity or
overload status.</p>
{_table(("Scenario", "Strategy", "STATCOM", "Seed", "Branch ID", "From bus", "To bus",
         "Active power (kW)", "Reactive power (kvar)", "Current (A)",
         "Rated current (A)", "Thermal loading (%)",
         "Relative Current Utilization (%)", "Active losses (kW)",
         "Reactive losses (kvar)", "Status",
         "Thermal rating note"), branch_details_rows)}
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
<li>Configured branch ratings are study assumptions and are not independently validated
conductor ampacities or a reference benchmark case.</li>
<li>Loads use configured power factors and DER reactive-control settings. {statcom_note}</li>
<li>The islanding case disables utility exchange in EMS dispatch but the IEEE-33 AC
solver does not model islanded slack-bus reconfiguration; AC results during the outage
are diagnostic only, not a validated islanded network solution.</li>
<li>The input dataset records grid availability transitions, not reconnection
synchronization measurements. Reconnection checks therefore use assumed differences
of 0.01 p.u. voltage, 1 degree phase angle, and 0.02 Hz frequency.</li>
<li>AC power flow is steady-state at independent snapshots. It does not provide frequency
stability, electromagnetic transient, protection, synchronization, or dynamic voltage evidence.</li>
<li>Frequency response uses a separate reduced-order aggregate model; it is not coupled to
the IEEE-33 AC network.</li>
<li>Optimizers are heuristic; no MILP,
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
