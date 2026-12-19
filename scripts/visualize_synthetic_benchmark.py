"""Plot and compare an existing synthetic benchmark without rerunning it."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import sysconfig
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VERSION = f"python{sys.version_info.major}.{sys.version_info.minor}"
for import_path in (
    REPOSITORY_ROOT,
    REPOSITORY_ROOT / "src",
    REPOSITORY_ROOT / ".venv" / "lib" / VERSION / "site-packages",
    Path(sysconfig.get_paths()["purelib"]),
):
    if import_path.is_dir() and str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

PLOTTER_PATH = (
    REPOSITORY_ROOT / "src" / "gridtwin" / "reporting" / "synthetic_benchmark_plots.py"
)
PLOTTER_SPEC = importlib.util.spec_from_file_location(
    "gridtwin_synthetic_benchmark_plots", PLOTTER_PATH
)
if PLOTTER_SPEC is None or PLOTTER_SPEC.loader is None:
    raise RuntimeError(f"Cannot load plotting module at {PLOTTER_PATH}")
PLOTTER = importlib.util.module_from_spec(PLOTTER_SPEC)
PLOTTER_SPEC.loader.exec_module(PLOTTER)
generate_synthetic_benchmark_plots = PLOTTER.generate_synthetic_benchmark_plots


def _render_case(
    run_directory: str,
    plot_names: set[str] | None = None,
) -> tuple[str, ...]:
    from gridtwin.reporting.simulation_plots import generate_simulation_plots

    plots = generate_simulation_plots(run_directory, plot_names=plot_names)
    if (
        plot_names is None or "network_branch_loading_map" in plot_names
    ) and not any(path.name == "network_branch_loading_map.png" for path in plots):
        raise RuntimeError(f"Network loading diagram missing for {run_directory}")
    return tuple(path.stem for path in plots)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Create aggregate and per-case plots, comparison tables, and an HTML "
            "report from an existing benchmark. This does not run simulations."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "synthetic-benchmark",
        help="dataset directory containing the run manifest and saved benchmark results",
    )
    parser.add_argument(
        "--case-id",
        help="render only the matching run_manifest case ID; by default all cases are rendered",
    )
    parser.add_argument(
        "--plots",
        nargs="+",
        metavar="PLOT",
        help=(
            "generate only these plot names (PNG filename stems or filenames), "
            "for example optimizer_convergence network_branch_loading_map; "
            "by default all plots are generated"
        ),
    )
    args = parser.parse_args(argv)
    selected_plot_names = (
        {Path(name).stem for name in args.plots}
        if args.plots is not None
        else None
    )
    dataset_dir = args.dataset_dir.expanduser()
    if not dataset_dir.is_absolute():
        dataset_dir = Path.cwd() / dataset_dir

    try:
        from gridtwin.reporting.synthetic_benchmark_report import (
            generate_synthetic_benchmark_report,
        )

        plots = generate_synthetic_benchmark_plots(
            dataset_dir,
            selected_plot_names=selected_plot_names,
        )
        manifest_path = dataset_dir / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        selected_cases = (
            [case for case in manifest if case["case_id"] == args.case_id]
            if args.case_id
            else manifest
        )
        if args.case_id and not selected_cases:
            raise ValueError(f"No run_manifest case matches {args.case_id!r}")
        case_plot_count = 0
        skipped_cases = 0
        pending_cases: list[tuple[str, str]] = []
        generated_plot_names = {path.stem for path in plots}
        for case in selected_cases:
            run_directory = Path(case["run_directory"])
            if not run_directory.is_absolute():
                run_directory = dataset_dir / run_directory
            if not run_directory.is_dir():
                parts = run_directory.parts
                if "runs" in parts:
                    run_directory = dataset_dir.joinpath(*parts[parts.index("runs"):])
            if not run_directory.is_dir():
                raise FileNotFoundError(
                    f"Run directory missing for {case['case_id']}: {run_directory}"
                )
            plot_directory = run_directory / "plots"
            expected_count = 27 + (2 if (run_directory / "optimization.json").is_file() else 0)
            existing = tuple(plot_directory.glob("*.png"))
            if (
                selected_plot_names is None
                and len(existing) >= expected_count
                and (plot_directory / "network_branch_loading_map.png").is_file()
            ):
                skipped_cases += 1
                case_plot_count += len(existing)
                continue
            pending_cases.append((case["case_id"], str(run_directory)))
        worker_count = min(4, os.cpu_count() or 1, len(pending_cases))
        if pending_cases:
            with ProcessPoolExecutor(max_workers=worker_count) as executor:
                futures = {
                    executor.submit(
                        _render_case, run_directory, selected_plot_names
                    ): case_id
                    for case_id, run_directory in pending_cases
                }
                for future in as_completed(futures):
                    generated = future.result()
                    case_plot_count += len(generated)
                    generated_plot_names.update(generated)
        if selected_plot_names is not None:
            missing = selected_plot_names - generated_plot_names
            if missing:
                raise ValueError(
                    "No plots were generated for: " + ", ".join(sorted(missing))
                )
        report_path = generate_synthetic_benchmark_report(dataset_dir)
        if not args.case_id:
            metadata_path = dataset_dir / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if selected_plot_names is None:
                metadata["plots_stale_after_output_rebuild"] = False
            metadata["report_stale_after_output_rebuild"] = False
            metadata_path.write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            report_path = generate_synthetic_benchmark_report(dataset_dir)
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Could not visualize synthetic benchmark: {error}", file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(f"Could not visualize synthetic benchmark: {error}", file=sys.stderr)
        return 2

    print(f"Dataset: {dataset_dir.resolve()}")
    print(f"Plots: {dataset_dir / 'plots'} ({len(plots)} files)")
    if selected_plot_names is not None:
        print(f"Selected plot types: {', '.join(sorted(selected_plot_names))}")
    case_plot_note = (
        "includes network loading diagrams"
        if selected_plot_names is None
        or "network_branch_loading_map" in selected_plot_names
        else "selected graph types only"
    )
    print(
        f"Per-case plots: {len(selected_cases)} selected of {len(manifest)} cases, "
        f"{case_plot_count} files "
        f"({skipped_cases} complete cases reused; {case_plot_note})"
    )
    print(f"Report: {report_path}")
    print("Comparison tables:")
    for name in (
        "algorithm_comparison.csv",
        "statcom_comparison.csv",
        "scenario_comparison.csv",
        "branch_loading_comparison.csv",
        "comparisons.json",
    ):
        print(f"  {dataset_dir / name}")
    metadata = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
