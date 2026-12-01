#!/usr/bin/env python3
"""Run or verify the no-inference Phase 10B.2 v2 artifact repair workflow."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import final_strategy_b_dataset as final_dataset
import phase10b2_artifact_repair as repair


LOGGER = logging.getLogger("neuroscope.phase10b2_artifact_repair_v2")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a new Phase 10B.2 v2 figure-repair and native-CAM stability bundle from an immutable "
            "completed v1 B.2 artifact bundle, without loading models or raw images."
        )
    )
    parser.add_argument("--run-repair", action="store_true")
    parser.add_argument("--verify-output", type=Path)
    parser.add_argument("--source-bundle-dir", type=Path, default=repair.DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=repair.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def validate_arguments(args: argparse.Namespace) -> None:
    if bool(args.run_repair) == bool(args.verify_output):
        raise repair.B2ArtifactRepairError("Specify exactly one of --run-repair or --verify-output.")
    if args.verify_output is not None and args.output_dir != repair.DEFAULT_OUTPUT_DIR:
        raise repair.B2ArtifactRepairError("--output-dir is not used with --verify-output.")


def _resolve_source(path: Path) -> Path:
    try:
        return final_dataset.resolve_reports_artifact_path(path, must_exist=True, directory=True)
    except final_dataset.FinalDatasetError as exception:
        raise repair.B2ArtifactRepairError(str(exception)) from exception


def _resolve_output(path: Path) -> Path:
    try:
        resolved = final_dataset.resolve_reports_artifact_path(path, must_exist=False, directory=True)
    except final_dataset.FinalDatasetError as exception:
        raise repair.B2ArtifactRepairError(str(exception)) from exception
    if resolved.parent != repair.EXPLAINABILITY_DIR.resolve():
        raise repair.B2ArtifactRepairError(
            "Phase 10B.2 v2 output must be a direct create-only child of reports/explainability/."
        )
    if resolved.exists():
        raise repair.B2ArtifactRepairError(f"Refusing to overwrite existing v2 output: {resolved}")
    return resolved


def run(args: argparse.Namespace) -> int:
    validate_arguments(args)
    if args.verify_output is not None:
        print(json.dumps(repair.verify_v2_bundle(args.verify_output), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    source = _resolve_source(args.source_bundle_dir)
    output = _resolve_output(args.output_dir)
    result = repair.run_v2_repair(source, output)
    LOGGER.info("Phase 10B.2 v2 artifact repair completed without model inference: %s", result)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        return run(args)
    except (
        repair.B2ArtifactRepairError,
        final_dataset.FinalDatasetError,
        OSError,
        ValueError,
        RuntimeError,
        json.JSONDecodeError,
    ) as exception:
        LOGGER.error("Phase 10B.2 v2 artifact repair did not complete: %s", exception)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
