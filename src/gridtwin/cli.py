"""Command-line entry point for GridTwin."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from pydantic import ValidationError
import yaml

from gridtwin import __version__
from gridtwin.config import load_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gridtwin", description="Microgrid research simulations")
    parser.add_argument("--version", action="version", version=f"GridTwin {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate-config", help="validate a YAML run configuration")
    validate.add_argument("path", help="path to the YAML configuration")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "validate-config":
        try:
            config = load_config(args.path)
        except (OSError, ValueError, ValidationError, yaml.YAMLError) as error:
            print(f"Invalid configuration: {error}")
            return 2
        print(json.dumps(config.model_dump(mode="json"), indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
