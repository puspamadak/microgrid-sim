"""Command-line entry point for GridTwin simulation workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError
import yaml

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
    simulate.add_argument("--output-dir", help="override the root directory for unique run outputs")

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
    examples = _project_path("examples")
    for path in sorted(examples.glob("*.yaml")):
        print(f"{path.stem}\t{path}")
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
        from gridtwin.reporting.simulation_plots import generate_simulation_plots

        run_directory = resolve_run(args.run, args.results_dir)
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
        if args.command == "dynamic-simulate":
            return _dynamic_simulate(args)
        if args.command == "visualize":
            return _visualize(args)
        if args.command == "results" and args.results_command == "summary":
            return _show_summary(args)
    except (OSError, ValueError, ValidationError, yaml.YAMLError, RuntimeError) as error:
        print(f"Command failed: {error}")
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
