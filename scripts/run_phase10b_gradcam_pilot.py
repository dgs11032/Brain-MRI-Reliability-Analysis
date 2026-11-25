#!/usr/bin/env python3
"""Run or verify the approved NeuroScope-AI Phase 10B Grad-CAM pilot.

The execution path is SageMaker-only and Validation-only.  It always uses the
fixed Phase 09B E00–E04 registry and never accepts a Test prediction path,
legacy E00 directory, last_model.pt, or an existing output bundle.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import final_strategy_b_dataset as final_dataset
import phase10_gradcam as phase10


LOGGER = logging.getLogger("neuroscope.phase10b_gradcam")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse explicit run or verification commands without opening artifacts."""
    parser = argparse.ArgumentParser(
        description=(
            "Run a SageMaker-only, Validation-only Phase 10B Grad-CAM preflight or 16-case pilot, "
            "or verify an existing completed Phase 10B pilot bundle."
        )
    )
    parser.add_argument("--mode", choices=("preflight", "pilot"))
    parser.add_argument("--verify-output", type=Path)
    parser.add_argument("--approval-dir", type=Path, default=phase10.DEFAULT_APPROVAL_DIR)
    parser.add_argument("--data-root", type=Path, default=phase10.DATA_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-image-pixels", type=int, default=phase10.DEFAULT_MAX_IMAGE_PIXELS)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    """Use concise terminal logs; durable provenance is written only to new bundles."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def _resolve_output(path: Path) -> Path:
    """Require a new direct child below reports/explainability/."""
    try:
        resolved = final_dataset.resolve_reports_artifact_path(path, must_exist=False, directory=True)
    except final_dataset.FinalDatasetError as exception:
        raise phase10.Phase10BError(str(exception)) from exception
    root = phase10.EXPLAINABILITY_DIR.resolve()
    if resolved.parent != root:
        raise phase10.Phase10BError(
            "Phase 10B output must be a direct create-only child of reports/explainability/."
        )
    if resolved.exists():
        raise phase10.Phase10BError(f"Refusing to overwrite an existing output directory: {resolved}")
    return resolved


def resolve_execution_paths(args: argparse.Namespace) -> dict[str, Path]:
    """Resolve only project-contained approved artifacts and output paths."""
    try:
        approval_dir = final_dataset.resolve_reports_artifact_path(args.approval_dir, must_exist=True, directory=True)
        data_root = final_dataset.resolve_project_path(args.data_root, must_exist=True, directory=True)
    except final_dataset.FinalDatasetError as exception:
        raise phase10.Phase10BError(str(exception)) from exception
    if args.output_dir is None:
        requested = phase10.DEFAULT_PREFLIGHT_OUTPUT_DIR if args.mode == "preflight" else phase10.DEFAULT_PILOT_OUTPUT_DIR
    else:
        requested = args.output_dir
    return {
        "approval_dir": approval_dir,
        "data_root": data_root,
        "output_dir": _resolve_output(requested),
    }


def validate_arguments(args: argparse.Namespace) -> None:
    """Reject accidental execution modes and unsafe image bounds before any read."""
    if bool(args.mode) == bool(args.verify_output):
        raise phase10.Phase10BError("Specify exactly one of --mode or --verify-output.")
    if args.max_image_pixels < 1:
        raise phase10.Phase10BError("--max-image-pixels must be positive.")
    if args.verify_output is not None and args.output_dir is not None:
        raise phase10.Phase10BError("--output-dir is not used with --verify-output.")


def run(args: argparse.Namespace) -> int:
    """Execute one explicitly requested Phase 10B action."""
    validate_arguments(args)
    if args.verify_output is not None:
        report = phase10.verify_phase10b_bundle(args.verify_output)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0

    # Real model/checkpoint operations remain restricted to the established
    # SageMaker clone.  The core module remains testable with synthetic fixtures.
    final_dataset.ensure_sagemaker_runtime()
    paths = resolve_execution_paths(args)
    if not torch_cuda_available():
        raise phase10.Phase10BError("Phase 10B real parity and Grad-CAM execution require CUDA.")
    device = phase10.torch.device("cuda")
    preflight = phase10.run_preflight(
        paths["approval_dir"],
        paths["data_root"],
        device,
        maximum_pixels=args.max_image_pixels,
    )
    if args.mode == "preflight":
        output = phase10.write_preflight_bundle(preflight, paths["output_dir"])
        if not preflight.parity_accepted:
            LOGGER.error("Phase 10B preflight diagnostics published but prediction parity failed: %s", output)
            return 2
        LOGGER.info("Phase 10B Validation-only preflight completed: %s", output)
        return 0

    if not preflight.parity_accepted:
        output = phase10.write_preflight_bundle(preflight, paths["output_dir"])
        LOGGER.error("Phase 10B pilot is blocked; parity diagnostics published: %s", output)
        return 2
    output = phase10.run_pilot(
        preflight,
        paths["data_root"],
        device,
        paths["output_dir"],
        maximum_pixels=args.max_image_pixels,
    )
    LOGGER.info("Phase 10B Validation-only 16-case Grad-CAM pilot completed: %s", output)
    return 0


def torch_cuda_available() -> bool:
    """Keep the runtime guard explicit and easy to test independently."""
    return bool(phase10.torch.cuda.is_available())


def main(argv: list[str] | None = None) -> int:
    """Configure logging and translate expected Phase 10B failures into exit code 2."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        return run(args)
    except (
        phase10.Phase10BError,
        final_dataset.FinalDatasetError,
        OSError,
        ValueError,
        RuntimeError,
        json.JSONDecodeError,
    ) as exception:
        LOGGER.error("Phase 10B Grad-CAM action did not complete: %s", exception)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
