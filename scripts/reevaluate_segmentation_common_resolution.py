#!/usr/bin/env python3
"""Re-evaluate one Phase 11.6 segmentation checkpoint without touching its artifacts.

The corrected common-resolution protocol keeps model input at the training
resolution, resizes native logits to 256x256, then applies sigmoid and the
existing 0.5 threshold. Only Train/Validation manifest context is read and
only Validation image/mask pairs are opened.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.utils.data import DataLoader

import generate_segmentation_eda as segmentation_eda
import train_segmentation_experiment as experiment
import train_segmentation_unet_baseline as baseline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "reports" / "segmentation" / "training"
DEFAULT_EXPERIMENT_DIR = TRAINING_DIR / "s05_unet_512_v1"
DEFAULT_OUTPUT_DIR = TRAINING_DIR / "s05_unet_512_v1_common_resolution_recheck_v1"
COMMON_RESOLUTION = 256
METRIC_FIELDS = (
    "mean_dice",
    "mean_iou",
    "mean_precision",
    "mean_recall",
    "mean_specificity",
    "mean_pixel_accuracy",
    "empty_prediction_rate",
    "sample_count",
)
RECORD_FIELDS = (
    "dice",
    "iou",
    "precision",
    "recall",
    "specificity",
    "pixel_accuracy",
    "ground_truth_foreground_pixels",
    "predicted_foreground_pixels",
    "ground_truth_foreground_fraction",
    "predicted_foreground_fraction",
)
RESOLUTION_COMPARISON_FIELDS = (
    "method",
    "model_input_resolution",
    "metric_output_resolution",
    "mean_dice",
    "mean_iou",
    "mean_precision",
    "mean_recall",
    "mean_specificity",
    "mean_pixel_accuracy",
    "empty_prediction_rate",
    "sample_count",
    "source",
    "matches_saved_artifact",
)
COMPARISON_TOLERANCE = 1e-4
LOGGER = logging.getLogger("neuroscope.reevaluate_segmentation_common_resolution")
JsonDict = dict[str, Any]


class ReevaluationError(RuntimeError):
    """Raised when a checkpoint re-evaluation cannot be proven safe."""


def _read_json(path: Path, label: str) -> JsonDict:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ReevaluationError(f"{label} is missing or unsafe: {candidate}")
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exception:
        raise ReevaluationError(f"Could not read {label}: {exception}") from exception
    if not isinstance(value, Mapping):
        raise ReevaluationError(f"{label} must contain a JSON object.")
    return dict(value)


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ReevaluationError(f"{label} must be a mapping.")
    return value


def _resolve_path(value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ReevaluationError(f"{label} must be a non-empty path string.")
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def _square_resolution(value: Any, label: str) -> int:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ReevaluationError(f"{label} must be a two-element resolution.")
    try:
        height, width = int(value[0]), int(value[1])
    except (TypeError, ValueError) as exception:
        raise ReevaluationError(f"{label} must contain integer dimensions.") from exception
    if height != width or height not in {256, 512}:
        raise ReevaluationError(f"{label} must be a square 256 or 512 resolution.")
    return height


def _config_context(config: Mapping[str, Any]) -> JsonDict:
    model_config = _mapping(config.get("model"), "training_config.model")
    data_config = _mapping(config.get("data"), "training_config.data")
    training_config = _mapping(config.get("training"), "training_config.training")
    comparison_config = _mapping(config.get("comparison"), "training_config.comparison")
    input_size = _square_resolution(model_config.get("input_resolution"), "training_config.model.input_resolution")
    common_data_size = int(data_config.get("common_evaluation_resolution", COMMON_RESOLUTION))
    common_comparison_size = int(comparison_config.get("common_evaluation_resolution", common_data_size))
    if common_data_size != COMMON_RESOLUTION or common_comparison_size != COMMON_RESOLUTION:
        raise ReevaluationError("This re-evaluation requires the configured common resolution to be 256x256.")
    threshold = float(training_config.get("prediction_threshold", baseline.PREDICTION_THRESHOLD))
    if threshold != baseline.PREDICTION_THRESHOLD:
        raise ReevaluationError(f"Configured prediction threshold must remain {baseline.PREDICTION_THRESHOLD}.")
    loss_config = _mapping(training_config.get("loss"), "training_config.training.loss")
    focal_alpha = loss_config.get("focal_alpha")
    focal_gamma = loss_config.get("focal_gamma")
    return {
        "experiment_id": str(_mapping(config.get("experiment"), "training_config.experiment").get("id", "unknown")),
        "seed": int(config.get("seed", experiment.SEED)),
        "model_name": str(model_config.get("name")),
        "input_size": input_size,
        "common_size": COMMON_RESOLUTION,
        "pretrained_encoder": bool(model_config.get("pretrained_encoder", False)),
        "loss_name": str(loss_config.get("name")),
        "focal_alpha": float(focal_alpha) if focal_alpha is not None else experiment.FOCAL_ALPHA,
        "focal_gamma": float(focal_gamma) if focal_gamma is not None else experiment.FOCAL_GAMMA,
        "batch_size": int(training_config.get("batch_size", experiment.DEFAULT_BATCH_SIZE)),
        "num_workers": int(training_config.get("num_workers", 0)),
        "smoke_test": bool(training_config.get("smoke_test", False)),
        "loaded_validation_samples": int(data_config.get("loaded_validation_samples", 0)),
        "manifest_directory": data_config.get("manifest_directory"),
        "pairs_directory": data_config.get("pairs_directory"),
        "baseline_directory": comparison_config.get("baseline_reference_directory"),
        "manifest_fingerprints": data_config.get("manifest_fingerprints"),
        "parameter_counts": model_config.get("parameter_counts"),
    }


def _select_validation_samples(
    inputs: experiment.ExperimentInputs,
    context: Mapping[str, Any],
) -> tuple[segmentation_eda.ActiveSample, ...]:
    all_validation = inputs.baseline_inputs.samples_by_split["Validation"]
    if bool(context["smoke_test"]):
        count = int(context["loaded_validation_samples"])
        if count < 1:
            raise ReevaluationError("Smoke-test training_config has no loaded Validation sample count.")
        selected = baseline.select_smoke_subset(all_validation, count, int(context["seed"]) + 1)
    else:
        selected = tuple(all_validation)
    expected_count = int(context["loaded_validation_samples"])
    if expected_count and len(selected) != expected_count:
        raise ReevaluationError(
            f"Validation sample count differs from training_config: current={len(selected)}, configured={expected_count}."
        )
    if not selected:
        raise ReevaluationError("The approved Validation sample set is empty.")
    return selected


def _check_manifest_fingerprints(inputs: experiment.ExperimentInputs, context: Mapping[str, Any]) -> JsonDict:
    expected = context.get("manifest_fingerprints")
    actual = dict(inputs.baseline_inputs.manifest_fingerprints)
    if not isinstance(expected, Mapping):
        raise ReevaluationError("training_config.data.manifest_fingerprints is missing or invalid.")
    if dict(expected) != actual:
        raise ReevaluationError("Current manifest fingerprints do not match training_config.json.")
    return {"matches": True, "expected": dict(expected), "actual": actual}


def _build_validation_loader(
    inputs: experiment.ExperimentInputs,
    validation_samples: Sequence[segmentation_eda.ActiveSample],
    *,
    image_size: int,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> tuple[experiment.ExperimentSegmentationDataset, DataLoader[Any]]:
    dataset = experiment.ExperimentSegmentationDataset(
        validation_samples,
        inputs.baseline_inputs.pairs_dir,
        split="Validation",
        augment=False,
        seed=seed + 1,
        image_size=image_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        generator=torch.Generator().manual_seed(seed + 1),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=experiment.seed_worker,
    )
    return dataset, loader


def _evaluate_with_existing_run_epoch(
    model: nn.Module,
    inputs: experiment.ExperimentInputs,
    validation_samples: Sequence[segmentation_eda.ActiveSample],
    device: torch.device,
    context: Mapping[str, Any],
    *,
    image_size: int,
) -> tuple[JsonDict, list[baseline.PredictionRecord], list[JsonDict], list[JsonDict]]:
    _, loader = _build_validation_loader(
        inputs,
        validation_samples,
        image_size=image_size,
        batch_size=int(context["batch_size"]),
        num_workers=int(context["num_workers"]),
        seed=int(context["seed"]),
    )
    model.eval()
    metrics, records = experiment.run_epoch(
        model,
        loader,
        device,
        image_size=image_size,
        loss_name=str(context["loss_name"]),
        focal_alpha=float(context["focal_alpha"]),
        focal_gamma=float(context["focal_gamma"]),
        inputs=inputs,
        collect_predictions=True,
    )
    class_rows, advanced = experiment.summarize_class_metrics(records)
    metrics.update(advanced)
    size_rows = baseline.grouped_metrics(records, "size_bin", experiment.SIZE_BINS)
    return metrics, records, class_rows, size_rows


def _record_ids(records: Sequence[baseline.PredictionRecord]) -> tuple[str, ...]:
    return tuple(str(record.sample_id) for record in records)


def _verify_record_order(
    records: Sequence[baseline.PredictionRecord],
    expected_ids: Sequence[str],
    label: str,
) -> None:
    actual_ids = _record_ids(records)
    expected = tuple(str(value) for value in expected_ids)
    if actual_ids != expected:
        raise ReevaluationError(f"{label} does not preserve the approved Validation sample IDs and order.")


def _compare_metrics(observed: Mapping[str, Any], reference: Mapping[str, Any]) -> JsonDict:
    deltas: JsonDict = {}
    missing: list[str] = []
    matches = True
    max_delta = 0.0
    for field in METRIC_FIELDS:
        if field not in observed or field not in reference:
            missing.append(field)
            matches = False
            continue
        try:
            delta = abs(float(observed[field]) - float(reference[field]))
        except (TypeError, ValueError):
            missing.append(field)
            matches = False
            continue
        deltas[field] = delta
        max_delta = max(max_delta, delta)
        if delta > COMPARISON_TOLERANCE:
            matches = False
    return {
        "matches": matches and not missing,
        "tolerance": COMPARISON_TOLERANCE,
        "max_abs_delta": max_delta,
        "deltas": deltas,
        "missing_fields": missing,
    }


def _compare_class_rows(
    observed: Sequence[Mapping[str, Any]],
    reference: Sequence[Mapping[str, Any]],
) -> JsonDict:
    observed_by_class = {str(row.get("class_label")): row for row in observed}
    reference_by_class = {str(row.get("class_label")): row for row in reference}
    deltas: JsonDict = {}
    matches = True
    for class_name in experiment.CLASS_NAMES:
        current = observed_by_class.get(class_name)
        expected = reference_by_class.get(class_name)
        if current is None or expected is None:
            matches = False
            continue
        try:
            delta = abs(float(current["mean_dice"]) - float(expected["mean_dice"]))
        except (KeyError, TypeError, ValueError):
            matches = False
            continue
        deltas[class_name] = delta
        if delta > COMPARISON_TOLERANCE:
            matches = False
    return {"matches": matches and len(deltas) == len(experiment.CLASS_NAMES), "tolerance": COMPARISON_TOLERANCE, "mean_dice_deltas": deltas}


def _compare_records(
    first: Sequence[baseline.PredictionRecord],
    second: Sequence[baseline.PredictionRecord],
) -> JsonDict:
    if _record_ids(first) != _record_ids(second):
        return {"matches": False, "reason": "sample_id_or_order_mismatch", "max_abs_delta": None}
    max_delta = 0.0
    mismatched_fields = 0
    for left, right in zip(first, second):
        for field in RECORD_FIELDS:
            delta = abs(float(getattr(left, field)) - float(getattr(right, field)))
            max_delta = max(max_delta, delta)
            if delta > COMPARISON_TOLERANCE:
                mismatched_fields += 1
        if bool(left.empty_prediction) != bool(right.empty_prediction):
            mismatched_fields += 1
    return {
        "matches": mismatched_fields == 0,
        "tolerance": COMPARISON_TOLERANCE,
        "max_abs_delta": max_delta,
        "mismatched_fields": mismatched_fields,
    }


def _read_rows_csv(path: Path, expected_fields: Sequence[str], label: str) -> list[JsonDict]:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ReevaluationError(f"{label} is missing or unsafe: {candidate}")
    try:
        with candidate.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != list(expected_fields):
                raise ReevaluationError(f"{label} schema is incompatible.")
            return [dict(row) for row in reader]
    except (OSError, csv.Error) as exception:
        raise ReevaluationError(f"Could not read {label}: {exception}") from exception


def _load_existing_artifacts(experiment_dir: Path) -> JsonDict:
    training_summary = _read_json(experiment_dir / "training_summary.json", "existing training_summary.json")
    common_metrics = _read_json(
        experiment_dir / "common_resolution_validation_metrics.json",
        "existing common_resolution_validation_metrics.json",
    )
    native_class_rows = _read_rows_csv(
        experiment_dir / "classwise_metrics.csv",
        experiment.CLASSWISE_FIELDS,
        "existing classwise_metrics.csv",
    )
    legacy_class_rows = _read_rows_csv(
        experiment_dir / "common_resolution_classwise_metrics.csv",
        experiment.COMMON_CLASSWISE_FIELDS,
        "existing common_resolution_classwise_metrics.csv",
    )
    return {
        "training_summary": training_summary,
        "common_metrics": common_metrics,
        "native_class_rows": native_class_rows,
        "legacy_class_rows": legacy_class_rows,
    }


def _forward_single(model: nn.Module, image: Tensor, device: torch.device) -> Tensor:
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
        logits = model(image.unsqueeze(0).to(device))
    return logits.detach().float().cpu()[0, 0]


def _save_resolution_gallery(
    model: nn.Module,
    inputs: experiment.ExperimentInputs,
    validation_samples: Sequence[segmentation_eda.ActiveSample],
    device: torch.device,
    context: Mapping[str, Any],
    native_records: Sequence[baseline.PredictionRecord],
    legacy_records: Sequence[baseline.PredictionRecord],
    corrected_records: Sequence[baseline.PredictionRecord],
    figures_dir: Path,
) -> tuple[list[str], list[str]]:
    native_by_id = {record.sample_id: record for record in native_records}
    legacy_by_id = {record.sample_id: record for record in legacy_records}
    corrected_by_id = {record.sample_id: record for record in corrected_records}
    selected = sorted(
        corrected_records,
        key=lambda record: (-abs(legacy_by_id[record.sample_id].dice - record.dice), record.sample_id),
    )[: min(experiment.GALLERY_SIZE, len(corrected_records))]
    sample_by_id = {sample.sample_id: sample for sample in validation_samples}
    rows = max(1, len(selected))
    figure, axes = plt.subplots(rows, 5, figsize=(15.5, 3.0 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    model.eval()
    for row_index, corrected_record in enumerate(selected):
        sample = sample_by_id.get(corrected_record.sample_id)
        if sample is None:
            raise ReevaluationError("Gallery selection is outside the approved Validation sample set.")
        native_dataset = experiment.ExperimentSegmentationDataset(
            (sample,),
            inputs.baseline_inputs.pairs_dir,
            split="Validation",
            augment=False,
            seed=int(context["seed"]) + 1,
            image_size=inputs.image_size,
        )
        common_dataset = experiment.ExperimentSegmentationDataset(
            (sample,),
            inputs.baseline_inputs.pairs_dir,
            split="Validation",
            augment=False,
            seed=int(context["seed"]) + 1,
            image_size=inputs.common_evaluation_size,
        )
        native_image, _, native_id, _, _ = native_dataset[0]
        common_image, common_mask, common_id, _, _ = common_dataset[0]
        if native_id != common_id or native_id != sample.sample_id:
            raise ReevaluationError("Gallery datasets produced different sample IDs.")
        native_logits = _forward_single(model, native_image, device)
        legacy_logits = _forward_single(model, common_image, device)
        corrected_logits = experiment._resize_logits_to_common(
            native_logits.unsqueeze(0).unsqueeze(0),
            inputs.common_evaluation_size,
        )[0, 0]
        native_prediction = (torch.sigmoid(native_logits) >= baseline.PREDICTION_THRESHOLD).float().unsqueeze(0).unsqueeze(0)
        native_display = functional.interpolate(
            native_prediction,
            size=(inputs.common_evaluation_size, inputs.common_evaluation_size),
            mode="nearest",
        )[0, 0].bool().numpy()
        legacy_prediction = (torch.sigmoid(legacy_logits) >= baseline.PREDICTION_THRESHOLD).numpy().astype(bool)
        corrected_prediction = (torch.sigmoid(corrected_logits) >= baseline.PREDICTION_THRESHOLD).numpy().astype(bool)
        image_array = (common_image[0].numpy() * 255.0).clip(0, 255).astype(np.uint8)
        target_array = common_mask[0].numpy() >= 0.5
        panels = (
            (image_array, "MRI (256 display)", "gray"),
            (target_array, "Ground Truth (256)", "Greens"),
            (native_display, f"Native prediction ({inputs.image_size})\nDice {native_by_id[native_id].dice:.3f}", "Oranges"),
            (legacy_prediction, f"Existing Common direct input\nDice {legacy_by_id[native_id].dice:.3f}", "Oranges"),
            (corrected_prediction, f"Corrected Common output\nDice {corrected_by_id[native_id].dice:.3f}", "Oranges"),
        )
        for axis, (panel, title, cmap) in zip(axes[row_index], panels):
            axis.imshow(panel, cmap=cmap, vmin=0, vmax=255 if cmap == "gray" else 1)
            axis.set_title(title, fontsize=8)
            axis.axis("off")
        axes[row_index, 0].set_ylabel(f"{native_id}\n{sample.class_label.replace('_tumor', '')}", fontsize=8)
    figure.suptitle("Native vs Existing Common vs Corrected Common Resolution Predictions", fontsize=14, fontweight="semibold")
    paths = experiment.save_stat_figure(figure, figures_dir, "native_existing_corrected_common_gallery")
    return paths, [record.sample_id for record in selected]


def _save_comparison_figures(
    baseline_class_rows: Sequence[Mapping[str, Any]],
    legacy_class_rows: Sequence[Mapping[str, Any]],
    corrected_class_rows: Sequence[Mapping[str, Any]],
    resolution_rows: Sequence[Mapping[str, Any]],
    figures_dir: Path,
) -> list[str]:
    paths: list[str] = []
    labels = ["Native", "Existing Common", "Corrected Common"]
    mean_dice = [float(next(row["mean_dice"] for row in resolution_rows if row["method"] == method)) for method in ("native", "existing_common_direct_input", "corrected_common_output_resize")]
    figure, axis = plt.subplots(figsize=(8.5, 5.0))
    bars = axis.bar(labels, mean_dice, color=["#2563eb", "#ea580c", "#0f766e"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Mean per-image Dice")
    axis.set_title("Resolution Evaluation Mean Dice")
    axis.bar_label(bars, fmt="%.4f", padding=3)
    axis.grid(axis="y", alpha=0.3)
    paths.extend(experiment.save_stat_figure(figure, figures_dir, "resolution_mean_dice_comparison"))

    empty_rates = [float(next(row["empty_prediction_rate"] for row in resolution_rows if row["method"] == method)) for method in ("native", "existing_common_direct_input", "corrected_common_output_resize")]
    figure, axis = plt.subplots(figsize=(8.5, 5.0))
    bars = axis.bar(labels, empty_rates, color=["#2563eb", "#ea580c", "#0f766e"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Empty prediction rate")
    axis.set_title("Resolution Evaluation Empty Prediction Rate")
    axis.bar_label(bars, fmt="%.4f", padding=3)
    axis.grid(axis="y", alpha=0.3)
    paths.extend(experiment.save_stat_figure(figure, figures_dir, "resolution_empty_prediction_comparison"))

    class_labels = [str(row["class_label"]).replace("_tumor", "") for row in corrected_class_rows]
    baseline_by_class = {str(row["class_label"]): row for row in baseline_class_rows}
    legacy_by_class = {str(row["class_label"]): row for row in legacy_class_rows}
    corrected_by_class = {str(row["class_label"]): row for row in corrected_class_rows}
    positions = np.arange(len(class_labels))
    width = 0.25
    figure, axis = plt.subplots(figsize=(10.0, 5.2))
    axis.bar(positions - width, [float(baseline_by_class[name]["mean_dice"]) for name in [row["class_label"] for row in corrected_class_rows]], width=width, label="Baseline 256", color="#64748b")
    axis.bar(positions, [float(legacy_by_class[name]["mean_dice"]) for name in [row["class_label"] for row in corrected_class_rows]], width=width, label="Existing Common", color="#ea580c")
    axis.bar(positions + width, [float(corrected_by_class[name]["mean_dice"]) for name in [row["class_label"] for row in corrected_class_rows]], width=width, label="Corrected Common", color="#0f766e")
    axis.set_xticks(positions, class_labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Mean per-image Dice")
    axis.set_title("Class-wise Dice: Baseline, Existing Common, Corrected Common")
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    paths.extend(experiment.save_stat_figure(figure, figures_dir, "resolution_classwise_dice_comparison"))
    return paths


def _comparison_row(
    method: str,
    input_resolution: int,
    output_resolution: int,
    metrics: Mapping[str, Any],
    source: str,
    matches_saved_artifact: bool | None,
) -> JsonDict:
    return {
        "method": method,
        "model_input_resolution": input_resolution,
        "metric_output_resolution": output_resolution,
        **{field: metrics[field] for field in METRIC_FIELDS},
        "source": source,
        "matches_saved_artifact": "" if matches_saved_artifact is None else bool(matches_saved_artifact),
    }


def _render_report(summary: Mapping[str, Any], output_dir: Path, figure_paths: Sequence[str]) -> str:
    figure_html: list[str] = []
    for reference in figure_paths:
        if not reference.endswith(".png"):
            continue
        source = output_dir / reference
        figure_html.append(
            f'<figure><img src="{experiment.data_uri_png(source)}" alt="Resolution evaluation figure"><figcaption>{html.escape(Path(reference).stem.replace("_", " ").title())}</figcaption></figure>'
        )
    comparison_rows = []
    for row in summary["resolution_evaluation_comparison"]:
        comparison_rows.append(
            "<tr>" + "".join(
                f"<td>{html.escape(str(row.get(field, '')))}</td>"
                for field in ("method", "model_input_resolution", "metric_output_resolution", "mean_dice", "empty_prediction_rate", "source")
            ) + "</tr>"
        )
    checks_payload = json.dumps(summary["validation"], ensure_ascii=False, indent=2)
    full_payload = json.dumps(summary, ensure_ascii=False, indent=2).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Segmentation Common Resolution Re-evaluation</title>
<style>
body{{margin:0;background:#f5f8fc;color:#17263d;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif}}
header{{padding:30px 5%;color:#fff;background:linear-gradient(120deg,#071b35,#0f766e)}}
main{{max-width:1500px;margin:auto;padding:24px}}.panel{{background:#fff;border:1px solid #d9e3ed;border-radius:14px;padding:18px;margin:18px 0;box-shadow:0 4px 18px rgba(8,35,63,.06)}}
h1,h2{{margin-top:0}}table{{width:100%;border-collapse:collapse}}th,td{{padding:9px;border-bottom:1px solid #d9e3ed;text-align:left}}th{{background:#eef4f8}}.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}}figure{{margin:0;border:1px solid #d9e3ed;border-radius:10px;padding:10px}}figure img{{width:100%;height:auto;display:block;border-radius:7px}}figcaption{{margin-top:8px;font-weight:650;color:#40546a}}pre{{max-height:360px;overflow:auto;background:#f8fafc;border:1px solid #d9e3ed;border-radius:8px;padding:12px;font-size:12px}}
</style></head><body><header><h1>Phase 11.6 Common Resolution Re-evaluation</h1><p>Validation-only checkpoint audit. Native input is retained; native logits are bilinearly resized to 256×256 before sigmoid and thresholding.</p></header><main>
<section class="panel"><h2>Resolution comparison</h2><table><thead><tr><th>Method</th><th>Model input</th><th>Metric output</th><th>Mean Dice</th><th>Empty prediction rate</th><th>Source</th></tr></thead><tbody>{''.join(comparison_rows)}</tbody></table></section>
<section class="panel"><h2>Validation checks</h2><pre>{html.escape(checks_payload)}</pre></section>
<section class="panel"><h2>Figures and gallery</h2><div class="gallery">{''.join(figure_html)}</div></section>
<section class="panel"><h2>Run summary</h2><pre>{html.escape(full_payload)}</pre></section>
</main></body></html>"""


def reevaluate(args: argparse.Namespace) -> Path:
    experiment_dir = args.experiment_dir.resolve()
    config = _read_json(experiment_dir / "training_config.json", "training_config.json")
    context = _config_context(config)
    output_candidate = args.output_dir or DEFAULT_OUTPUT_DIR
    output_dir = experiment.resolve_new_output_dir(output_candidate)
    artifacts = _load_existing_artifacts(experiment_dir)

    manifest_dir = args.manifest_dir or _resolve_path(context["manifest_directory"], "manifest directory")
    pairs_dir = args.pairs_dir or _resolve_path(context["pairs_directory"], "pairs directory")
    baseline_dir = args.baseline_dir or _resolve_path(context["baseline_directory"], "baseline directory")
    inputs = experiment.validate_inputs(manifest_dir, pairs_dir, int(context["input_size"]))
    fingerprint_check = _check_manifest_fingerprints(inputs, context)
    validation_samples = _select_validation_samples(inputs, context)
    expected_ids = tuple(sample.sample_id for sample in validation_samples)

    device = experiment.require_cuda()
    experiment.final_dataset.ensure_sagemaker_runtime()
    baseline.set_seed(int(context["seed"]))
    model = experiment.build_model(
        str(context["model_name"]),
        device,
        pretrained_encoder=bool(context["pretrained_encoder"]),
    )
    configured_parameter_counts = context.get("parameter_counts")
    if isinstance(configured_parameter_counts, Mapping) and dict(configured_parameter_counts) != dict(baseline.parameter_counts(model)):
        raise ReevaluationError("Restored model parameter counts do not match training_config.json.")

    checkpoint_path = experiment_dir / "best_model.pt"
    if checkpoint_path.is_symlink() or not checkpoint_path.is_file():
        raise ReevaluationError(f"best_model.pt is missing or unsafe: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except (OSError, RuntimeError, ValueError) as exception:
        raise ReevaluationError(f"Could not load best_model.pt: {exception}") from exception
    if not isinstance(checkpoint, Mapping) or "model_state_dict" not in checkpoint:
        raise ReevaluationError("best_model.pt does not contain model_state_dict.")
    checkpoint_experiment = checkpoint.get("experiment_id")
    if checkpoint_experiment is not None and str(checkpoint_experiment) != str(context["experiment_id"]):
        raise ReevaluationError("Checkpoint experiment ID does not match training_config.json.")
    try:
        incompatible = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except RuntimeError as exception:
        raise ReevaluationError(f"Strict checkpoint restore failed: {exception}") from exception
    if list(getattr(incompatible, "missing_keys", ())) or list(getattr(incompatible, "unexpected_keys", ())):
        raise ReevaluationError("Strict checkpoint restore reported incompatible keys.")
    model.eval()

    native_metrics, native_records, native_class_rows, native_size_rows = _evaluate_with_existing_run_epoch(
        model,
        inputs,
        validation_samples,
        device,
        context,
        image_size=int(context["input_size"]),
    )
    legacy_metrics, legacy_records, legacy_class_rows, legacy_size_rows = _evaluate_with_existing_run_epoch(
        model,
        inputs,
        validation_samples,
        device,
        context,
        image_size=COMMON_RESOLUTION,
    )
    corrected_metrics, corrected_records, corrected_class_rows, corrected_size_rows = experiment.common_resolution_validation(
        model,
        validation_samples,
        inputs,
        device,
        batch_size=int(context["batch_size"]),
        num_workers=int(context["num_workers"]),
        loss_name=str(context["loss_name"]),
        focal_alpha=float(context["focal_alpha"]),
        focal_gamma=float(context["focal_gamma"]),
    )
    _verify_record_order(native_records, expected_ids, "Native evaluation")
    _verify_record_order(legacy_records, expected_ids, "Existing Common direct-input evaluation")
    _verify_record_order(corrected_records, expected_ids, "Corrected Common evaluation")

    training_summary = _mapping(artifacts["training_summary"], "existing training_summary.json")
    existing_best_validation = _mapping(training_summary.get("best_validation"), "training_summary.best_validation")
    existing_common_payload = _mapping(artifacts["common_metrics"], "existing common-resolution metrics")
    existing_common_metrics = _mapping(existing_common_payload.get("metrics"), "existing common-resolution metrics.metrics")
    native_metric_check = _compare_metrics(native_metrics, existing_best_validation)
    native_class_check = _compare_class_rows(native_class_rows, artifacts["native_class_rows"])
    legacy_metric_check = _compare_metrics(legacy_metrics, existing_common_metrics)
    legacy_class_check = _compare_class_rows(legacy_class_rows, artifacts["legacy_class_rows"])
    resolution_equivalence = _compare_records(legacy_records, corrected_records) if int(context["input_size"]) == COMMON_RESOLUTION else {
        "matches": None,
        "applicable": False,
        "reason": "native_training_resolution_differs_from_common_resolution",
    }

    baseline_summary, baseline_class_rows = experiment.load_baseline_reference(baseline_dir)
    baseline_comparison, baseline_gap = experiment.comparison_rows(
        corrected_class_rows,
        baseline_class_rows,
        COMMON_RESOLUTION,
    )
    resolution_rows = [
        _comparison_row("native", int(context["input_size"]), int(context["input_size"]), native_metrics, "recomputed_from_best_checkpoint", native_metric_check["matches"]),
        _comparison_row("existing_common_direct_input", COMMON_RESOLUTION, COMMON_RESOLUTION, legacy_metrics, "recomputed_legacy_protocol", legacy_metric_check["matches"]),
        _comparison_row("corrected_common_output_resize", int(context["input_size"]), COMMON_RESOLUTION, corrected_metrics, "recomputed_corrected_protocol", None),
    ]

    experiment.create_output_dir(output_dir)
    figures_dir = output_dir / "figures"
    figure_paths = _save_comparison_figures(
        baseline_class_rows,
        legacy_class_rows,
        corrected_class_rows,
        resolution_rows,
        figures_dir,
    )
    gallery_paths, gallery_sample_ids = _save_resolution_gallery(
        model,
        inputs,
        validation_samples,
        device,
        context,
        native_records,
        legacy_records,
        corrected_records,
        figures_dir,
    )
    figure_paths.extend(gallery_paths)

    validation_checks: JsonDict = {
        "manifest_fingerprints": fingerprint_check,
        "validation_sample_count": len(validation_samples),
        "sample_id_order_verified": True,
        "model_eval_applied": True,
        "torch_no_grad_applied": True,
        "native_metric_reproduction": native_metric_check,
        "native_classwise_reproduction": native_class_check,
        "existing_common_metric_reproduction": legacy_metric_check,
        "existing_common_classwise_reproduction": legacy_class_check,
        "native_vs_corrected_256_equivalence": resolution_equivalence,
        "gallery_sample_ids": gallery_sample_ids,
    }
    summary: JsonDict = {
        "schema_version": "1.0",
        "report_version": "segmentation-common-resolution-reevaluation-v1",
        "status": "completed_train_validation_only",
        "experiment": dict(_mapping(config.get("experiment"), "training_config.experiment")),
        "checkpoint": {
            "path": segmentation_eda.project_relative(checkpoint_path),
            "best_epoch": checkpoint.get("best_epoch"),
            "best_validation_mean_dice": checkpoint.get("best_validation_mean_dice"),
        },
        "evaluation": {
            "native_input_resolution": int(context["input_size"]),
            "common_output_resolution": COMMON_RESOLUTION,
            "legacy_method": "resize image to 256, direct model input, sigmoid, threshold 0.5",
            "corrected_method": "native image input, native logits, bilinear resize to 256 with align_corners=False, sigmoid, threshold 0.5",
            "gt_method": "original pair mask aligned to image with nearest-neighbor, then direct 256 nearest-neighbor resize and mask > 0 binarization",
        },
        "native": {"metrics": native_metrics, "class_rows": native_class_rows, "size_rows": native_size_rows},
        "existing_common_direct_input": {"metrics": legacy_metrics, "class_rows": legacy_class_rows, "size_rows": legacy_size_rows},
        "corrected_common_resolution": {"metrics": corrected_metrics, "class_rows": corrected_class_rows, "size_rows": corrected_size_rows},
        "baseline_comparison": {
            "baseline_reference": segmentation_eda.project_relative(baseline_dir),
            "baseline_reference_best_validation": baseline_summary.get("best_validation", {}),
            "corrected_class_dice_gap": baseline_gap,
        },
        "validation": validation_checks,
        "resolution_evaluation_comparison": resolution_rows,
        "test_evaluation": {"performed": False, "reason": "Test images and masks were not loaded, inferred, or evaluated."},
        "figures": figure_paths,
        "artifacts": [
            "corrected_common_resolution_validation_metrics.json",
            "corrected_common_resolution_classwise_metrics.csv",
            "corrected_common_resolution_sizewise_metrics.csv",
            "corrected_validation_predictions.csv",
            "corrected_baseline_comparison.csv",
            "resolution_evaluation_comparison.csv",
            "common_resolution_reevaluation_report.html",
            "figures/",
        ],
    }

    corrected_payload = {
        "schema_version": "1.0",
        "evaluation_scope": "Validation_only_corrected_common_resolution",
        "input_image_size": int(context["input_size"]),
        "evaluation_image_size": COMMON_RESOLUTION,
        "evaluation_method": summary["evaluation"]["corrected_method"],
        "metrics": corrected_metrics,
        "class_rows": corrected_class_rows,
        "size_rows": corrected_size_rows,
        "sample_id_order_verified": True,
        "manifest_fingerprints": dict(inputs.baseline_inputs.manifest_fingerprints),
    }
    experiment.write_json(output_dir / "corrected_common_resolution_validation_metrics.json", corrected_payload)
    experiment.write_csv(
        output_dir / "corrected_common_resolution_classwise_metrics.csv",
        experiment.COMMON_CLASSWISE_FIELDS,
        [
            {
                **row,
                "evaluation_image_size": COMMON_RESOLUTION,
                "evaluation_scope": "Validation_only_corrected_common_resolution",
            }
            for row in corrected_class_rows
        ],
    )
    experiment.write_csv(output_dir / "corrected_common_resolution_sizewise_metrics.csv", experiment.SIZEWISE_FIELDS, corrected_size_rows)
    experiment.write_csv(output_dir / "corrected_validation_predictions.csv", baseline.PREDICTION_FIELDS, baseline.prediction_rows(corrected_records))
    experiment.write_csv(output_dir / "corrected_baseline_comparison.csv", experiment.BASELINE_COMPARISON_FIELDS, baseline_comparison)
    experiment.write_csv(output_dir / "resolution_evaluation_comparison.csv", RESOLUTION_COMPARISON_FIELDS, resolution_rows)
    experiment.write_text_atomic(output_dir / "common_resolution_reevaluation_report.html", _render_report(summary, output_dir, figure_paths))
    return output_dir


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-evaluate a Phase 11.6 segmentation checkpoint at corrected common output resolution.")
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--pairs-dir", type=Path, default=None)
    parser.add_argument("--baseline-dir", type=Path, default=None)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        output = reevaluate(args)
    except (
        ReevaluationError,
        experiment.SegmentationExperimentError,
        baseline.SegmentationTrainingError,
        experiment.final_dataset.FinalDatasetError,
        segmentation_eda.SegmentationEdaError,
        OSError,
        ValueError,
        RuntimeError,
        csv.Error,
        json.JSONDecodeError,
    ) as exception:
        LOGGER.error("Segmentation re-evaluation did not complete: %s", exception)
        return 2
    LOGGER.info("Segmentation re-evaluation completed: %s", output)
    LOGGER.info("Test images and masks were not loaded or evaluated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
