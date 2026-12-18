"""Generate separate synthetic Pareto metrics and plots from a saved benchmark."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import sysconfig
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

ANALYSIS_PATH = (
    REPOSITORY_ROOT / "src" / "gridtwin" / "reporting" / "pareto_analysis.py"
)
ANALYSIS_SPEC = importlib.util.spec_from_file_location(
    "gridtwin_standalone_pareto_analysis", ANALYSIS_PATH
)
if ANALYSIS_SPEC is None or ANALYSIS_SPEC.loader is None:
    raise RuntimeError(f"Cannot load Pareto analysis module at {ANALYSIS_PATH}")
ANALYSIS_MODULE = importlib.util.module_from_spec(ANALYSIS_SPEC)
sys.modules[ANALYSIS_SPEC.name] = ANALYSIS_MODULE
ANALYSIS_SPEC.loader.exec_module(ANALYSIS_MODULE)
generate_pareto_analysis = ANALYSIS_MODULE.generate_pareto_analysis


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate explicitly synthetic Pareto front-size and hypervolume "
            "data separately from the benchmark report."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "synthetic-benchmark",
        help="saved benchmark directory containing metadata.json and summary.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="separate output directory (default: <dataset-dir>/pareto-analysis)",
    )
    args = parser.parse_args(argv)
    try:
        artifacts = generate_pareto_analysis(args.dataset_dir, args.output_dir)
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Could not generate Pareto metrics: {error}", file=sys.stderr)
        return 2

    print(f"Output directory: {artifacts.output_directory}")
    print(f"Metrics: {artifacts.metrics_csv}")
    print(f"Proxy candidates: {artifacts.candidates_csv}")
    print(f"Assumptions: {artifacts.assumptions_json}")
    print(f"Front-size plot: {artifacts.front_size_plot}")
    print(f"Hypervolume plot: {artifacts.hypervolume_plot}")
    print("All reported candidates and metrics are synthetic; the optimizer was not executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
