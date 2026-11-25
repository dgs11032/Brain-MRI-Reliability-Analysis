#!/usr/bin/env python3
"""Run or verify the isolated Phase 10B.1 precision diagnostic in SageMaker."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import final_strategy_b_dataset as final_dataset
import phase10_precision_diagnostic as diagnostic


LOGGER = logging.getLogger("neuroscope.phase10b1_precision_diagnostic")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse explicit focused/full execution or offline output verification."""
    parser = argparse.ArgumentParser(
        description=(
            "Run a SageMaker-only Validation numerical precision and batch-sensitivity diagnostic "
            "or verify a completed diagnostic bundle."
        )
    )
    parser.add_argument("--scope", choices=("focused", "full"))
    parser.add_argument("--approve-full", action="store_true")
    parser.add_argument("--verify-output", type=Path)
    parser.add_argument("--approval-dir", type=Path, default=diagnostic.DEFAULT_APPROVAL_DIR)
    parser.add_argument("--data-root", type=Path, default=diagnostic.DEFAULT_DATA_ROOT)
    parser.add_argument("--preflight-dir", type=Path, default=diagnostic.DEFAULT_PREFLIGHT_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-image-pixels", type=int, default=diagnostic.MAX_IMAGE_PIXELS)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def validate_arguments(args: argparse.Namespace) -> None:
    """Prevent ambiguous or accidentally full diagnostic execution."""
    if bool(args.scope) == bool(args.verify_output):
        raise diagnostic.PrecisionDiagnosticError("Specify exactly one of --scope or --verify-output.")
    if args.max_image_pixels < 1:
        raise diagnostic.PrecisionDiagnosticError("--max-image-pixels must be positive.")
    if args.verify_output is not None:
        if args.output_dir is not None or args.approve_full:
            raise diagnostic.PrecisionDiagnosticError("--output-dir and --approve-full are not used with --verify-output.")
        return
    if args.scope == "full" and not args.approve_full:
        raise diagnostic.PrecisionDiagnosticError(
            "Full Phase 10B.1 execution is blocked until --approve-full is explicitly supplied."
        )
    if args.scope == "focused" and args.approve_full:
        raise diagnostic.PrecisionDiagnosticError("--approve-full is valid only with --scope full.")


def _resolve_output(path: Path) -> Path:
    try:
        resolved = final_dataset.resolve_reports_artifact_path(path, must_exist=False, directory=True)
    except final_dataset.FinalDatasetError as exception:
        raise diagnostic.PrecisionDiagnosticError(str(exception)) from exception
    if resolved.parent != diagnostic.EXPLAINABILITY_DIR.resolve():
        raise diagnostic.PrecisionDiagnosticError(
            "Phase 10B.1 output must be a direct create-only child of reports/explainability/."
        )
    if resolved.exists():
        raise diagnostic.PrecisionDiagnosticError(f"Refusing to overwrite existing diagnostic output: {resolved}")
    return resolved


def resolve_paths(args: argparse.Namespace) -> dict[str, Path]:
    """Resolve only project-contained approved inputs and create-only output paths."""
    try:
        approval_dir = final_dataset.resolve_reports_artifact_path(args.approval_dir, must_exist=True, directory=True)
        data_root = final_dataset.resolve_project_path(args.data_root, must_exist=True, directory=True)
        preflight_dir = final_dataset.resolve_reports_artifact_path(args.preflight_dir, must_exist=True, directory=True)
    except final_dataset.FinalDatasetError as exception:
        raise diagnostic.PrecisionDiagnosticError(str(exception)) from exception
    default_output = diagnostic.DEFAULT_FOCUSED_OUTPUT_DIR if args.scope == "focused" else diagnostic.DEFAULT_FULL_OUTPUT_DIR
    return {
        "approval_dir": approval_dir,
        "data_root": data_root,
        "preflight_dir": preflight_dir,
        "output_dir": _resolve_output(args.output_dir or default_output),
    }


def run(args: argparse.Namespace) -> int:
    """Execute the requested guarded SageMaker diagnostic or offline verification."""
    validate_arguments(args)
    if args.verify_output is not None:
        report = diagnostic.verify_diagnostic_bundle(args.verify_output)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0

    final_dataset.ensure_sagemaker_runtime()
    if not diagnostic.torch.cuda.is_available():
        raise diagnostic.PrecisionDiagnosticError("Phase 10B.1 real diagnostics require CUDA.")
    paths = resolve_paths(args)
    device = diagnostic.torch.device("cuda")
    inputs = diagnostic.prepare_diagnostic_inputs(
        args.scope,
        paths["approval_dir"],
        paths["data_root"],
        paths["preflight_dir"],
    )
    execution = diagnostic.execute_diagnostic(
        inputs,
        paths["data_root"],
        device,
        maximum_pixels=args.max_image_pixels,
        full_execution_approved=args.approve_full,
    )
    output = diagnostic.write_diagnostic_bundle(execution, paths["output_dir"])
    LOGGER.info("Phase 10B.1 %s diagnostic completed: %s", args.scope, output)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        return run(args)
    except (
        diagnostic.PrecisionDiagnosticError,
        final_dataset.FinalDatasetError,
        OSError,
        ValueError,
        RuntimeError,
        json.JSONDecodeError,
    ) as exception:
        LOGGER.error("Phase 10B.1 precision diagnostic did not complete: %s", exception)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
