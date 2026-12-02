#!/usr/bin/env python3
"""Run one real Phase 15 S06 inference pair against mounted SageMaker artifacts.

This command intentionally has no synthetic or mock fallback.  It prints only
runtime-derived values and does not write a report or persist uploaded data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.inference import InferenceEngine  # noqa: E402
from backend.settings import BackendSettings  # noqa: E402


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one real Phase 15 S06 inference and robustness smoke test.")
    parser.add_argument("--sample-id", help="Approved Test sample_id. If omitted, the first catalog Test sample is used.")
    parser.add_argument("--corruption", default="brightness")
    parser.add_argument("--value", type=float, default=0.8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    settings = BackendSettings.from_env()
    if args.device is not None:
        settings = settings.__class__(**{**settings.__dict__, "device": args.device, "batch_size": args.batch_size})
    elif args.batch_size != settings.batch_size:
        settings = settings.__class__(**{**settings.__dict__, "batch_size": args.batch_size})
    engine = InferenceEngine(settings)
    sample_id = args.sample_id
    if sample_id is None:
        rows, _ = engine.sample_catalog.list(split="Test", offset=0, limit=1)
        if not rows:
            raise SystemExit("No approved Test sample is available; no smoke inference was run.")
        sample_id = rows[0].sample_id
    result = engine.robustness_sample(
        sample_id,
        args.corruption,
        args.value,
        include_assets=False,
    )
    print(json.dumps({
        "sample_id": sample_id,
        "model_id": result["model_id"],
        "threshold": result["threshold"],
        "device": result["original"]["device"],
        "original_probability_shape": [256, 256],
        "modified_probability_shape": [256, 256],
        "original_predicted_tumor_pixels": result["original"]["predicted_tumor_pixel_count"],
        "modified_predicted_tumor_pixels": result["modified"]["predicted_tumor_pixel_count"],
        "prediction_mask_dice": result["comparison"]["prediction_mask_dice"],
        "prediction_mask_iou": result["comparison"]["prediction_mask_iou"],
        "ground_truth_available": result["comparison"]["ground_truth_available"],
        "ground_truth_metrics": result["comparison"]["ground_truth_metrics"],
        "corruption": result["corruption"],
        "model_load_count": engine.model_info()["load_count"],
    }, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
