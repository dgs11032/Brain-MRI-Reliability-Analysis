#!/usr/bin/env python3
"""Run or verify the separate SageMaker-only Phase 10B.2 precision-aware CAM pilot."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import final_strategy_b_dataset as final_dataset
import phase10b2_precision_gradcam as b2


LOGGER = logging.getLogger("neuroscope.phase10b2_precision_gradcam")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a SageMaker-only Validation precision-aware Grad-CAM pilot bound to completed "
            "Phase 10B and 10B.1 evidence, or verify a completed B.2 bundle."
        )
    )
    parser.add_argument("--run-pilot", action="store_true")
    parser.add_argument("--verify-output", type=Path)
    parser.add_argument("--approval-dir", type=Path, default=b2.DEFAULT_APPROVAL_DIR)
    parser.add_argument("--data-root", type=Path, default=b2.DEFAULT_DATA_ROOT)
    parser.add_argument("--preflight-dir", type=Path, default=b2.DEFAULT_PREFLIGHT_DIR)
    parser.add_argument("--diagnostic-dir", type=Path, default=b2.DEFAULT_DIAGNOSTIC_DIR)
    parser.add_argument("--output-dir", type=Path, default=b2.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-image-pixels", type=int, default=b2.MAX_IMAGE_PIXELS)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def validate_arguments(args: argparse.Namespace) -> None:
    if bool(args.run_pilot) == bool(args.verify_output):
        raise b2.PrecisionAwareGradCamError("Specify exactly one of --run-pilot or --verify-output.")
    if args.max_image_pixels < 1:
        raise b2.PrecisionAwareGradCamError("--max-image-pixels must be positive.")
    if args.verify_output is not None and args.output_dir != b2.DEFAULT_OUTPUT_DIR:
        raise b2.PrecisionAwareGradCamError("--output-dir is not used with --verify-output.")


def _resolve_new_output(path: Path) -> Path:
    try:
        resolved = final_dataset.resolve_reports_artifact_path(path, must_exist=False, directory=True)
    except final_dataset.FinalDatasetError as exception:
        raise b2.PrecisionAwareGradCamError(str(exception)) from exception
    if resolved.parent != b2.EXPLAINABILITY_DIR.resolve():
        raise b2.PrecisionAwareGradCamError(
            "Phase 10B.2 output must be a direct create-only child of reports/explainability/."
        )
    if resolved.exists():
        raise b2.PrecisionAwareGradCamError(f"Refusing to overwrite existing B.2 output: {resolved}")
    return resolved


def resolve_paths(args: argparse.Namespace) -> dict[str, Path]:
    try:
        approval = final_dataset.resolve_reports_artifact_path(args.approval_dir, must_exist=True, directory=True)
        data = final_dataset.resolve_project_path(args.data_root, must_exist=True, directory=True)
        preflight = final_dataset.resolve_reports_artifact_path(args.preflight_dir, must_exist=True, directory=True)
        diagnostic = final_dataset.resolve_reports_artifact_path(args.diagnostic_dir, must_exist=True, directory=True)
    except final_dataset.FinalDatasetError as exception:
        raise b2.PrecisionAwareGradCamError(str(exception)) from exception
    return {
        "approval_dir": approval,
        "data_root": data,
        "preflight_dir": preflight,
        "diagnostic_dir": diagnostic,
        "output_dir": _resolve_new_output(args.output_dir),
    }


def run(args: argparse.Namespace) -> int:
    validate_arguments(args)
    if args.verify_output is not None:
        report = b2.verify_b2_bundle(args.verify_output)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    final_dataset.ensure_sagemaker_runtime()
    if not b2.torch.cuda.is_available():
        raise b2.PrecisionAwareGradCamError("Phase 10B.2 real precision-aware Grad-CAM requires CUDA.")
    paths = resolve_paths(args)
    device = b2.torch.device("cuda")
    inputs = b2.load_b2_inputs(
        paths["approval_dir"], paths["data_root"], paths["preflight_dir"], paths["diagnostic_dir"]
    )
    selection = b2.select_precision_aware_pilot(inputs)
    execution = b2.execute_precision_aware_pilot(
        inputs,
        selection,
        paths["data_root"],
        device,
        maximum_pixels=args.max_image_pixels,
    )
    output = b2.write_b2_bundle(execution, paths["output_dir"])
    if execution.has_failures:
        LOGGER.error("Phase 10B.2 retained physical CAM failures in incomplete diagnostic output: %s", output)
        return 2
    LOGGER.info("Phase 10B.2 precision-aware Grad-CAM pilot completed: %s", output)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        return run(args)
    except (
        b2.PrecisionAwareGradCamError,
        final_dataset.FinalDatasetError,
        OSError,
        ValueError,
        RuntimeError,
        json.JSONDecodeError,
    ) as exception:
        LOGGER.error("Phase 10B.2 precision-aware Grad-CAM pilot did not complete: %s", exception)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
