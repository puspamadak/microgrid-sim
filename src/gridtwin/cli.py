"""Command-line entry point for GridTwin simulation workflows."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import yaml
from pydantic import ValidationError

from gridtwin import __version__
from gridtwin.core.config import SimulationConfig, load_config, parse_duration, parse_timestep


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gridtwin", description="Microgrid research simulations")
    parser.add_argument("--version", action="version", version=f"GridTwin {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    network = commands.add_parser("network", help="inspect and validate network cases")
    network_commands = network.add_subparsers(dest="network_command", required=True)
    network_commands.add_parser("list", help="list available network models")
    validate_network = network_commands.add_parser("validate", help="run a network power-flow check")
    validate_network.add_argument("--case", required=True, help="network case name, for example ieee33")

    scenario = commands.add_parser("scenario", help="list bundled scenarios")
    scenario_commands = scenario.add_subparsers(dest="scenario_command", required=True)
    scenario_commands.add_parser("list", help="list bundled YAML scenarios")

    simulate = commands.add_parser("simulate", help="execute a configured simulation")
    simulate.add_argument("--config", required=True, help="path to the YAML run configuration")
    simulate.add_argument("--network", choices=("ieee33", "standalone"), help="override network/environment")
    simulate.add_argument("--duration", help="override duration, for example 30m, 1h, 6h, or 24h")
    simulate.add_argument("--timestep", help="override time step, for example 5m or 1h")
    simulate.add_argument("--ems", choices=("rule-based", "optimization"), help="override EMS policy")
    simulate.add_argument(
        "--algorithm", choices=("pso", "ga", "gwo", "fa", "smo-fa", "nsga2"),
        help="optimization algorithm (requires --ems optimization)",
    )
    simulate.add_argument(
        "--objective-mode", choices=("economic", "multi_objective"),
        help="optimization objective formulation (multi_objective requires nsga2)",
    )
    simulate.add_argument("--population-size", type=int, help="optimizer population size")
    simulate.add_argument("--iterations", type=int, help="optimizer generation/iteration limit")
    simulate.add_argument("--horizon-steps", type=int, help="receding-horizon lookahead length")
    simulate.add_argument("--seed", type=int, help="override the random seed")
    simulate.add_argument(
        "--convergence-patience", type=int,
        help="consecutive stagnant generations before PSO early stopping",
    )
    simulate.add_argument(
        "--convergence-tolerance", type=float,
        help="nonnegative PSO primary-objective improvement tolerance",
    )
    simulate.add_argument(
        "--convergence-min-generations", type=int,
        help="minimum generations before PSO early stopping is permitted",
    )
    simulate.add_argument(
        "--objective-direction", choices=("min", "max"),
        help="optimization objective direction",
    )
    simulate.add_argument(
        "--diversity-tolerance", type=float,
        help="normalized max-norm tolerance for candidate diversity counts",
    )
    simulate.add_argument("--output-dir", help="override the root directory for unique run outputs")

    benchmark = commands.add_parser(
        "benchmark", help="compare EMS strategies over independent seeded runs"
    )
    benchmark.add_argument("--config", required=True, help="path to a benchmark YAML configuration")
    benchmark.add_argument("--runs", type=int, help="override independent seed-run count")

    synthetic = commands.add_parser(
        "synthetic-benchmark",
        help="generate synthetic IEEE-33 EMS benchmark data and plots",
    )
    synthetic.add_argument(
        "--config",
        default="configs/experiments/synthetic-ieee33-benchmark.yaml",
        help="synthetic benchmark YAML configuration",
    )
    synthetic.add_argument("--seed", type=int, help="override the reproducible seed")
    synthetic.add_argument("--duration", help="duration override, for example 1h")
    synthetic.add_argument("--timestep", help="interval override, for example 5m")
    synthetic.add_argument("--output-dir", help="override the output directory")

    suite = commands.add_parser(
        "experiment-suite",
        help="run the matched six-scenario EMS research suite",
    )
    suite.add_argument("--config", required=True, help="path to the suite YAML manifest")
    suite.add_argument(
        "--scenario",
        action="append",
        help="run only this scenario ID (may be repeated)",
    )
    suite.add_argument(
        "--controller",
        action="append",
        choices=("rule-based", "optimization"),
        help="run only this controller (may be repeated)",
    )
    suite.add_argument(
        "--resume",
        help="resume an existing suite ID or directory without overwriting completed runs",
    )

    research = commands.add_parser(
        "research-run",
        help="collect raw simulation outputs without cross-run comparisons or plots",
    )
    research.add_argument(
        "--config", required=True, help="path to the research-study YAML manifest"
    )
    research.add_argument(
        "--scenario",
        action="append",
        help="run only this scenario ID (may be repeated; default: all configured scenarios)",
    )
    research.add_argument(
        "--controller",
        action="append",
        choices=("rule-based", "optimization"),
        help="controller to run (may be repeated; default: manifest selection)",
    )
    research.add_argument(
        "--algorithm",
        action="append",
        choices=("all", "pso", "ga", "gwo", "fa", "smo-fa", "nsga2"),
        help="optimization algorithm(s); repeat to select multiple, or use all",
    )
    research.add_argument("--runs", type=int, help="override independent seeded run count")
    research.add_argument("--seed-start", type=int, help="override the first random seed")
    research.add_argument("--duration", help="quasi-static duration override, for example 6h")
    research.add_argument("--timestep", help="quasi-static interval override, for example 15m")
    research.add_argument(
        "--statcom-mode",
        choices=("configured", "off", "on", "both"),
        help="override scenario STATCOM cases; both requires a configured IEEE-33 STATCOM",
    )
    research.add_argument(
        "--frequency-duration",
        help="dynamic-frequency duration override, for example 10s",
    )
    research.add_argument(
        "--frequency-timestep",
        help="dynamic-frequency output interval, for example 50ms",
    )
    research.add_argument(
        "--frequency-only",
        action="store_true",
        help="run only the configured dynamic-frequency scenario",
    )
    research.add_argument(
        "--skip-frequency",
        action="store_true",
        help="do not run the optional dynamic-frequency scenario",
    )
    research.add_argument("--output-dir", help="override the root directory for study outputs")

    randomized = commands.add_parser(
        "research-randomized",
        help="randomize and run matched multi-device IEEE-33 research cases",
    )
    randomized.add_argument(
        "--config",
        default="configs/experiments/randomized-six-scenario.yaml",
        help="randomized-study YAML configuration",
    )
    randomized.add_argument(
        "--scenario",
        action="append",
        help="run only this scenario ID (may be repeated; default: configured scenarios)",
    )
    randomized.add_argument(
        "--controller",
        action="append",
        choices=("rule-based", "optimization"),
        help="controller to run (may be repeated; default: configured controllers)",
    )
    randomized.add_argument(
        "--algorithm",
        action="append",
        choices=("all", "pso", "ga", "gwo", "fa", "smo-fa", "nsga2"),
        help="optimization algorithm(s); repeat to select multiple, or use all",
    )
    randomized.add_argument("--seed", type=int, help="override the reproducible random seed")
    randomized.add_argument("--duration", help="override duration, for example 30m or 1h")
    randomized.add_argument("--timestep", help="override interval, for example 5m or 15m")
    randomized.add_argument("--output-dir", help="override the root directory for study outputs")
    randomized.add_argument(
        "--skip-frequency",
        action="store_true",
        help="do not run the optional dynamic-frequency scenario",
    )

    statcom = commands.add_parser(
        "statcom-comparison",
        help="compare IEEE-33 AC results with configured STATCOMs off and on",
    )
    statcom.add_argument(
        "--scenario",
        default="ieee33-reactive-support",
        help="scenario ID under configs/experiments/scenarios or a YAML path",
    )
    statcom.add_argument("--duration", help="override duration, for example 1h or 24h")
    statcom.add_argument("--timestep", help="override time step, for example 15m or 1h")
    statcom.add_argument("--seed", type=int, help="override the shared random seed")
    statcom.add_argument(
        "--output-dir",
        default="results/statcom-comparison",
        help="root directory for unique comparison outputs",
    )

    dynamic = commands.add_parser(
        "dynamic-simulate", help="run a reduced-order dynamic frequency scenario"
    )
    dynamic.add_argument("--config", required=True, help="path to a dynamic-frequency YAML scenario")

    visualize = commands.add_parser("visualize", help="regenerate static plots for a saved run")
    visualize.add_argument("--run", required=True, help="run identifier, directory, or latest")
    visualize.add_argument("--results-dir", default="results", help="root directory containing runs")

    results = commands.add_parser("results", help="inspect saved simulation results")
    result_commands = results.add_subparsers(dest="results_command", required=True)
    summary = result_commands.add_parser("summary", help="print summary metrics for a saved run")
    summary.add_argument("--run", required=True, help="run identifier, directory, or latest")
    summary.add_argument("--results-dir", default="results", help="root directory containing runs")
    compare = result_commands.add_parser("compare", help="compare two saved run summaries")
    compare.add_argument("run_a", help="first run identifier or directory")
    compare.add_argument("run_b", help="second run identifier or directory")
    compare.add_argument("--results-dir", default="results", help="root directory containing runs")

    validate = commands.add_parser("validate-config", help="validate a YAML run configuration")
    validate.add_argument("path", help="path to the YAML configuration")
    return parser


def _project_path(*parts: str) -> Path:
    return Path(__file__).resolve().parents[2].joinpath(*parts)


def _validate_network(case: str) -> int:
    if case != "ieee33":
        raise ValueError(f"unknown network case '{case}'; available case: ieee33")
    from gridtwin.network.ieee33 import IEEE33Config, NetworkInput, PandapowerIEEE33Simulator

    result = PandapowerIEEE33Simulator().simulate(NetworkInput(), IEEE33Config())
    snapshot = result.snapshots[0]
    payload = {
        "case": case,
        "converged": result.converged,
        "constraints_feasible": snapshot.feasible,
        "buses": len(snapshot.buses),
        "lines": len(snapshot.lines),
        "active_losses_kw": snapshot.total_active_losses_kw,
        "reactive_losses_kvar": snapshot.total_reactive_losses_kvar,
        "constraint_violations": [
            {
                "kind": item.kind,
                "element": item.element,
                "measured": item.measured,
                "limit": item.limit,
                "excess": item.excess,
            }
            for item in snapshot.constraint_violations
        ],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _scenario_list() -> int:
    scenarios = _project_path("configs", "experiments", "scenarios")
    for path in sorted(scenarios.glob("*.yaml")):
        with path.open("r", encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        kind = (
            "dynamic-frequency"
            if isinstance(config, dict) and config.get("simulation_type") == "dynamic_frequency"
            else config.get("environment", "simulation")
            if isinstance(config, dict)
            else "invalid"
        )
        print(f"{path.stem}\t{kind}\t{path.relative_to(_project_path())}")
    return 0


def _simulate(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
        values = config.model_dump()
        if args.network is not None:
            values["environment"] = args.network
        if args.duration is not None:
            values["duration_hours"] = parse_duration(args.duration)
        if args.timestep is not None:
            values["timestep_minutes"] = parse_timestep(args.timestep)
        if args.ems is not None:
            values["ems"] = args.ems
        if args.algorithm is not None:
            values["optimization_algorithm"] = args.algorithm
        if args.objective_mode is not None:
            values["optimization_objective_mode"] = args.objective_mode
        if args.population_size is not None:
            values["optimization_population_size"] = args.population_size
        if args.iterations is not None:
            values["optimization_iterations"] = args.iterations
        if args.horizon_steps is not None:
            values["optimization_horizon_steps"] = args.horizon_steps
        if args.seed is not None:
            values["random_seed"] = args.seed
        if args.convergence_patience is not None:
            values["optimization_convergence_patience"] = args.convergence_patience
        if args.convergence_tolerance is not None:
            values["optimization_convergence_tolerance"] = args.convergence_tolerance
        if args.convergence_min_generations is not None:
            values["optimization_convergence_min_generations"] = (
                args.convergence_min_generations
            )
        if args.objective_direction is not None:
            values["optimization_objective_direction"] = args.objective_direction
        if args.diversity_tolerance is not None:
            values["optimization_diversity_tolerance"] = args.diversity_tolerance
        if args.output_dir is not None:
            values["output_directory"] = args.output_dir
        resolved = SimulationConfig.model_validate(values)
        from gridtwin.experiments.simulation import run_simulation

        run_directory = run_simulation(resolved, source_config=args.config)
    except (OSError, ValueError, ValidationError, yaml.YAMLError, RuntimeError) as error:
        print(f"Simulation failed: {error}")
        return 2
    print(f"Run {run_directory.name}: {run_directory}")
    return 0


def _visualize(args: argparse.Namespace) -> int:
    try:
        from gridtwin.experiments.simulation import resolve_run

        run_directory = resolve_run(args.run, args.results_dir)
        metadata = json.loads((run_directory / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("analysis_mode") == "dynamic_frequency_reduced_order":
            from gridtwin.reporting.dynamic_plots import generate_dynamic_frequency_plot

            paths = (generate_dynamic_frequency_plot(run_directory),)
        elif metadata.get("analysis_mode") == "quasi_static_ems_comparison":
            from gridtwin.reporting.benchmark_plots import generate_benchmark_plots

            paths = generate_benchmark_plots(run_directory)
        else:
            from gridtwin.reporting.simulation_plots import generate_simulation_plots

            paths = generate_simulation_plots(run_directory)
    except (OSError, ValueError, KeyError) as error:
        print(f"Visualization failed: {error}")
        return 2
    print(f"Generated {len(paths)} plots under {run_directory / 'plots'}")
    return 0


def _show_summary(args: argparse.Namespace) -> int:
    try:
        from gridtwin.experiments.simulation import load_summary, resolve_run

        run_directory = resolve_run(args.run, args.results_dir)
        summary = load_summary(args.run, args.results_dir)
    except (OSError, ValueError, KeyError) as error:
        print(f"Could not load run summary: {error}")
        return 2
    print(f"Run: {run_directory.name}")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    try:
        from gridtwin.experiments.benchmark import run_benchmark

        run_directory = run_benchmark(args.config, runs=args.runs)
    except (OSError, ValueError, ValidationError, yaml.YAMLError, RuntimeError) as error:
        print(f"Benchmark failed: {error}")
        return 2
    print(f"Benchmark {run_directory.name}: {run_directory}")
    return 0


def _synthetic_benchmark(args: argparse.Namespace) -> int:
    try:
        from gridtwin.experiments.synthetic_benchmark import generate_synthetic_benchmark
        from gridtwin.reporting.synthetic_benchmark_plots import (
            generate_synthetic_benchmark_plots,
        )
        from gridtwin.reporting.synthetic_benchmark_report import (
            generate_synthetic_benchmark_report,
        )

        directory = generate_synthetic_benchmark(
            args.config,
            seed=args.seed,
            duration_minutes=round(parse_duration(args.duration) * 60)
            if args.duration
            else None,
            timestep_minutes=parse_timestep(args.timestep) if args.timestep else None,
            output_directory=args.output_dir,
        )
        plot_paths = generate_synthetic_benchmark_plots(directory)
        report_path = generate_synthetic_benchmark_report(directory)
    except (OSError, TypeError, ValueError, ValidationError, yaml.YAMLError, RuntimeError) as error:
        print(f"Synthetic benchmark failed: {error}")
        return 2
    print(f"Synthetic benchmark: {directory}")
    print(f"HTML report: {report_path}")
    print(f"Plots: {len(plot_paths)}")
    return 0


def _experiment_suite(args: argparse.Namespace) -> int:
    try:
        from gridtwin.experiments.suite import run_experiment_suite

        suite_directory = run_experiment_suite(
            args.config,
            scenarios=tuple(args.scenario) if args.scenario else None,
            controllers=tuple(args.controller) if args.controller else None,
            resume=args.resume,
        )
        summary = json.loads(
            (suite_directory / "suite_summary.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError, ValidationError, yaml.YAMLError, RuntimeError) as error:
        print(f"Experiment suite failed: {error}")
        return 2
    print(
        f"Experiment suite {suite_directory.name}: {suite_directory}\n"
        f"Status: {summary['status']}; report: {suite_directory / 'report.html'}"
    )
    return 2 if summary["status"] == "completed_with_failures" else 0


def _research_run(args: argparse.Namespace) -> int:
    try:
        from gridtwin.experiments.research_study import (
            parse_frequency_seconds,
            run_research_study,
        )

        def report_progress(current: int, total: int, case_id: str, status: str) -> None:
            print(f"[{current}/{total}] {status.title()}: {case_id}", flush=True)

        if args.algorithm and "all" in args.algorithm:
            if len(args.algorithm) != 1:
                raise ValueError("--algorithm all cannot be combined with individual algorithms")
            algorithms = None
        else:
            algorithms = tuple(args.algorithm) if args.algorithm else None
        study_directory = run_research_study(
            args.config,
            scenarios=(
                ()
                if args.frequency_only
                else tuple(args.scenario) if args.scenario else None
            ),
            controllers=tuple(args.controller) if args.controller else None,
            algorithms=algorithms,
            runs=args.runs,
            seed_start=args.seed_start,
            duration_hours=(
                parse_duration(args.duration) if args.duration is not None else None
            ),
            timestep_minutes=(
                parse_timestep(args.timestep) if args.timestep is not None else None
            ),
            frequency_duration_seconds=(
                parse_frequency_seconds(args.frequency_duration)
                if args.frequency_duration is not None
                else None
            ),
            frequency_timestep_seconds=(
                parse_frequency_seconds(args.frequency_timestep)
                if args.frequency_timestep is not None
                else None
            ),
            statcom_mode=args.statcom_mode,
            output_directory=args.output_dir,
            include_frequency=not args.skip_frequency,
            progress_callback=report_progress,
        )
    except (
        OSError, TypeError, ValueError, ValidationError, yaml.YAMLError, RuntimeError
    ) as error:
        print(f"Research study failed: {error}")
        return 2
    attempts = json.loads(
        (study_directory / "run_manifest.json").read_text(encoding="utf-8")
    )
    failed_count = sum(item.get("status") == "failed" for item in attempts)
    skipped_count = sum(item.get("status") == "skipped" for item in attempts)
    print(
        f"Raw research outputs: {study_directory}\n"
        f"Run manifest: {study_directory / 'run_manifest.json'}\n"
        f"Cases: {len(attempts)}; skipped: {skipped_count}; failed: {failed_count}"
    )
    return 2 if failed_count else 0


def _research_randomized(args: argparse.Namespace) -> int:
    try:
        from gridtwin.experiments.randomized_study import run_randomized_study

        if args.algorithm and "all" in args.algorithm:
            if len(args.algorithm) != 1:
                raise ValueError("--algorithm all cannot be combined with individual algorithms")
            algorithms = None
        else:
            algorithms = tuple(args.algorithm) if args.algorithm else None

        def report_progress(current: int, total: int, case_id: str, status: str) -> None:
            print(f"[{current}/{total}] {status.title()}: {case_id}", flush=True)

        study_directory = run_randomized_study(
            args.config,
            scenarios=tuple(args.scenario) if args.scenario else None,
            controllers=tuple(args.controller) if args.controller else None,
            algorithms=algorithms,
            seed=args.seed,
            duration_minutes=round(parse_duration(args.duration) * 60)
            if args.duration is not None
            else None,
            timestep_minutes=parse_timestep(args.timestep)
            if args.timestep is not None
            else None,
            output_directory=args.output_dir,
            include_frequency=not args.skip_frequency,
            progress_callback=report_progress,
        )
    except (OSError, TypeError, ValueError, ValidationError, yaml.YAMLError, RuntimeError) as error:
        print(f"Randomized research study failed: {error}")
        return 2
    attempts = json.loads((study_directory / "run_manifest.json").read_text(encoding="utf-8"))
    failed_count = sum(item.get("status") == "failed" for item in attempts)
    skipped_count = sum(item.get("status") == "skipped" for item in attempts)
    print(
        f"Raw randomized-study outputs: {study_directory}\n"
        f"Run manifest: {study_directory / 'run_manifest.json'}\n"
        f"Cases: {len(attempts)}; skipped: {skipped_count}; failed: {failed_count}\n"
        f"Seeded inputs: {study_directory / 'study_inputs'}"
    )
    return 2 if failed_count else 0


def _statcom_comparison(args: argparse.Namespace) -> int:
    scenario = Path(args.scenario)
    if not scenario.is_file() and scenario.name == args.scenario:
        candidate = _project_path(
            "configs",
            "experiments",
            "scenarios",
            scenario.name if scenario.suffix else f"{scenario.name}.yaml",
        )
        scenario = candidate
    try:
        config = load_config(scenario)
        values = config.model_dump()
        if args.duration is not None:
            values["duration_hours"] = parse_duration(args.duration)
        if args.timestep is not None:
            values["timestep_minutes"] = parse_timestep(args.timestep)
        if args.seed is not None:
            values["random_seed"] = args.seed
        resolved = SimulationConfig.model_validate(values)
        from gridtwin.experiments.statcom_comparison import run_statcom_comparison

        output = run_statcom_comparison(
            resolved,
            output_directory=args.output_dir,
            source_config=scenario,
        )
        metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError, yaml.YAMLError, RuntimeError) as error:
        print(f"STATCOM comparison failed: {error}")
        return 2
    print(f"STATCOM comparison {output.name}: {output}")
    if (output / "comparison_summary.json").is_file():
        summary = json.loads(
            (output / "comparison_summary.json").read_text(encoding="utf-8")
        )
        for case in ("statcom_off", "statcom_on"):
            metrics = summary["metrics"][case]
            print(
                f"{case}: min V={metrics['minimum_bus_voltage_pu']}, "
                f"max |V-1|={metrics['maximum_voltage_deviation_from_1pu']}, "
                f"reactive losses={metrics['total_reactive_losses_kvarh']} kvarh, "
                f"power-flow failures={metrics['power_flow_convergence_failures']}"
            )
    print(f"Status: {metadata['status']}; plots: {output / 'comparison_plots'}")
    return 2 if metadata["status"] != "completed" else 0


def _flatten_numeric(value: object, prefix: str = "") -> dict[str, float]:
    flattened: dict[str, float] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten_numeric(item, path))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        flattened[prefix] = float(value)
    return flattened


def _compare_results(args: argparse.Namespace) -> int:
    try:
        from gridtwin.experiments.simulation import resolve_run

        first = resolve_run(args.run_a, args.results_dir)
        second = resolve_run(args.run_b, args.results_dir)
        first_summary = json.loads((first / "summary.json").read_text(encoding="utf-8"))
        second_summary = json.loads((second / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError) as error:
        print(f"Could not compare runs: {error}")
        return 2
    first_values = _flatten_numeric(first_summary)
    second_values = _flatten_numeric(second_summary)
    shared = sorted(first_values.keys() & second_values.keys())
    payload = {
        "run_a": first.name,
        "run_b": second.name,
        "numeric_metrics": {
            key: {
                "run_a": first_values[key],
                "run_b": second_values[key],
                "difference_b_minus_a": second_values[key] - first_values[key],
            }
            for key in shared
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _dynamic_simulate(args: argparse.Namespace) -> int:
    try:
        from gridtwin.experiments.dynamic import run_dynamic_simulation
        from gridtwin.simulation.dynamic_config import load_dynamic_config

        config = load_dynamic_config(args.config)
        run_directory = run_dynamic_simulation(config, source_config=args.config)
    except (OSError, ValueError, ValidationError, yaml.YAMLError, RuntimeError) as error:
        print(f"Dynamic simulation failed: {error}")
        return 2
    print(f"Dynamic run {run_directory.name}: {run_directory}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "validate-config":
            config = load_config(args.path)
            print(json.dumps(config.model_dump(mode="json"), indent=2, sort_keys=True))
            return 0
        if args.command == "network":
            if args.network_command == "list":
                print("ieee33\tpandapower case33bw (steady-state AC power flow)")
                return 0
            return _validate_network(args.case)
        if args.command == "scenario":
            return _scenario_list()
        if args.command == "simulate":
            return _simulate(args)
        if args.command == "benchmark":
            return _benchmark(args)
        if args.command == "synthetic-benchmark":
            return _synthetic_benchmark(args)
        if args.command == "experiment-suite":
            return _experiment_suite(args)
        if args.command == "research-run":
            return _research_run(args)
        if args.command == "research-randomized":
            return _research_randomized(args)
        if args.command == "statcom-comparison":
            return _statcom_comparison(args)
        if args.command == "dynamic-simulate":
            return _dynamic_simulate(args)
        if args.command == "visualize":
            return _visualize(args)
        if args.command == "results" and args.results_command == "summary":
            return _show_summary(args)
        if args.command == "results" and args.results_command == "compare":
            return _compare_results(args)
    except (OSError, ValueError, ValidationError, yaml.YAMLError, RuntimeError) as error:
        print(f"Command failed: {error}")
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
