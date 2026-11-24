#!/usr/bin/env python3
"""Run controlled, validation-only NeuroScope-AI classification experiments.

This script reuses the completed baseline's frozen-approval validation before it
creates a result directory. It trains only the approved Train split, evaluates
only the approved Validation split, and never constructs a Test DataLoader or
performs Test inference.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

import final_strategy_b_dataset as final_dataset
import train_classification_baseline as baseline


LOGGER = logging.getLogger("neuroscope.train_classification_advanced")

MAX_EPOCHS = 20
DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_NUM_WORKERS = 4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
COSINE_MIN_LEARNING_RATE = 1e-6
EARLY_STOPPING_PATIENCE = 5
HIGH_CONFIDENCE_ERROR_THRESHOLD = 0.90
IMAGE_SIZE = (224, 224)
E00_BASELINE_DIR = baseline.REPORTS_DIR / "training" / "resnet18_baseline_v1"
LEGACY_BASELINE_DIR = baseline.DEFAULT_OUTPUT_DIR


@dataclass(frozen=True)
class ExperimentDefinition:
    """One named, intentionally bounded model experiment."""

    identifier: str
    name: str
    architecture: str
    pretrained_weights: str
    scheduler: str


EXPERIMENTS: dict[str, ExperimentDefinition] = {
    "resnet18_regularized": ExperimentDefinition(
        identifier="E01",
        name="resnet18_regularized",
        architecture="resnet18",
        pretrained_weights="ResNet18_Weights.IMAGENET1K_V1",
        scheduler="constant",
    ),
    "resnet18_scheduled": ExperimentDefinition(
        identifier="E02",
        name="resnet18_scheduled",
        architecture="resnet18",
        pretrained_weights="ResNet18_Weights.IMAGENET1K_V1",
        scheduler="cosine_annealing",
    ),
    "convnext_tiny": ExperimentDefinition(
        identifier="E03",
        name="convnext_tiny",
        architecture="convnext_tiny",
        pretrained_weights="ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
        scheduler="cosine_annealing",
    ),
    "efficientnet_b0": ExperimentDefinition(
        identifier="E04",
        name="efficientnet_b0",
        architecture="efficientnet_b0",
        pretrained_weights="EfficientNet_B0_Weights.IMAGENET1K_V1",
        scheduler="cosine_annealing",
    ),
}

ARTIFACT_FILENAMES = (
    "best_model.pt",
    "last_model.pt",
    "history.csv",
    "training_config.json",
    "training_summary.json",
    "validation_predictions.csv",
    "loss_curve.png",
    "accuracy_curve.png",
    "macro_f1_curve.png",
    "validation_confusion_matrix.png",
    "validation_class_metrics.png",
)

# Keep the Phase 08-compatible CSV contracts exactly unchanged. Additional
# validation facts belong in the extensible JSON summary instead of these CSVs.
HISTORY_FIELDS = baseline.HISTORY_FIELDS
PREDICTION_FIELDS = baseline.PREDICTION_FIELDS


class AdvancedTrainingError(RuntimeError):
    """Raised when a controlled experiment cannot run safely or reproducibly."""


def experiment_definition(name: str) -> ExperimentDefinition:
    """Return a declared experiment and reject untracked model variants."""
    try:
        return EXPERIMENTS[name]
    except (KeyError, TypeError) as exception:
        choices = ", ".join(EXPERIMENTS)
        raise AdvancedTrainingError(f"--experiment must be one of: {choices}.") from exception


def default_output_dir(definition: ExperimentDefinition) -> Path:
    """Return a separate, versioned default result location for one experiment."""
    return baseline.REPORTS_DIR / "training" / f"{definition.identifier.lower()}_{definition.name}"


def augmentation_description() -> dict[str, Any]:
    """Describe the exact Train-only MRI augmentation policy for provenance."""
    return {
        "resize": {"height": IMAGE_SIZE[0], "width": IMAGE_SIZE[1], "interpolation": "bilinear"},
        "random_affine": {
            "rotation_degrees": [-10.0, 10.0],
            "translation_fraction_of_image": [0.05, 0.05],
            "scale": None,
            "shear": None,
            "interpolation": "bilinear",
            "fill": 0,
        },
        "color_jitter": {
            "brightness_factor_range": [0.9, 1.1],
            "contrast_factor_range": [0.9, 1.1],
            "saturation": 0.0,
            "hue": 0.0,
        },
        "random_horizontal_flip_probability": 0.0,
        "random_vertical_flip_probability": 0.0,
        "random_crop": False,
        "normalization": {
            "mean": list(baseline.IMAGENET_MEAN),
            "std": list(baseline.IMAGENET_STD),
        },
    }


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Build stochastic Train augmentation and the unchanged baseline validation transform."""
    train_transform = transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE, interpolation=InterpolationMode.BILINEAR),
            transforms.RandomAffine(
                degrees=10,
                translate=(0.05, 0.05),
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            ),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=baseline.IMAGENET_MEAN, std=baseline.IMAGENET_STD),
        ]
    )
    # Reuse the completed baseline implementation directly so all validation
    # comparisons retain its exact resize, RGB tensor, and ImageNet normalization.
    _, validation_transform = baseline.build_transforms()
    return train_transform, validation_transform


def build_data_loaders(
    inputs: baseline.ValidatedTrainingInputs,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    """Construct only approved Train and Validation loaders from frozen membership."""
    train_samples = inputs.samples_by_bucket.get("Train", ())
    validation_samples = inputs.samples_by_bucket.get("Validation", ())
    if not train_samples or not validation_samples:
        raise AdvancedTrainingError("The approved Train and Validation buckets must both contain samples.")

    train_transform, validation_transform = build_transforms()
    train_dataset = baseline.ApprovedImageDataset(inputs.data_root, train_samples, train_transform)
    validation_dataset = baseline.ApprovedImageDataset(
        inputs.data_root, validation_samples, validation_transform
    )
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": baseline.seed_worker,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        **common,
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        generator=torch.Generator().manual_seed(seed + 1),
        **common,
    )
    return train_loader, validation_loader


def parameter_counts(model: nn.Module) -> dict[str, int]:
    """Count the complete and trainable parameter populations for one model."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "non_trainable": int(total - trainable),
    }


def replace_classifier_tail(model: nn.Module, attribute: str) -> None:
    """Replace the final linear classifier while preserving the pretrained feature extractor."""
    classifier = getattr(model, attribute, None)
    if not isinstance(classifier, nn.Sequential) or not classifier:
        raise AdvancedTrainingError(f"Unexpected {attribute} structure for {model.__class__.__name__}.")
    final_layer = classifier[-1]
    if not isinstance(final_layer, nn.Linear):
        raise AdvancedTrainingError(
            f"The final {attribute} layer for {model.__class__.__name__} is not linear."
        )
    classifier[-1] = nn.Linear(final_layer.in_features, len(baseline.CLASS_TO_INDEX))


def build_model(definition: ExperimentDefinition, device: torch.device) -> nn.Module:
    """Create a fully fine-tuned ImageNet-pretrained experiment architecture."""
    try:
        if definition.architecture == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            model = models.resnet18(weights=weights)
            if not isinstance(model.fc, nn.Linear):
                raise AdvancedTrainingError("Unexpected ResNet18 final classifier structure.")
            model.fc = nn.Linear(model.fc.in_features, len(baseline.CLASS_TO_INDEX))
        elif definition.architecture == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
            model = models.convnext_tiny(weights=weights)
            replace_classifier_tail(model, "classifier")
        elif definition.architecture == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
            model = models.efficientnet_b0(weights=weights)
            replace_classifier_tail(model, "classifier")
        else:  # Defensive guard if a definition is changed without implementation.
            raise AdvancedTrainingError(f"Unsupported experiment architecture: {definition.architecture}")
    except AdvancedTrainingError:
        raise
    except AttributeError as exception:
        raise AdvancedTrainingError(
            f"Installed torchvision does not provide {definition.pretrained_weights}."
        ) from exception
    except (OSError, RuntimeError) as exception:
        raise AdvancedTrainingError(
            f"Could not initialize ImageNet-pretrained {definition.architecture}: {exception}"
        ) from exception

    for parameter in model.parameters():
        parameter.requires_grad = True
    return model.to(device)


def require_cuda() -> torch.device:
    """Require the documented SageMaker CUDA FP16 execution path."""
    if not torch.cuda.is_available():
        raise AdvancedTrainingError("CUDA is required for the FP16 advanced classification experiments.")
    return torch.device("cuda")


def require_finite_tensor(value: Tensor, label: str) -> None:
    """Fail with an actionable error instead of silently propagating non-finite values."""
    if not torch.isfinite(value).all().item():
        raise AdvancedTrainingError(f"Non-finite {label} encountered; training was stopped before publication.")


def classification_metrics(targets: Sequence[int], predictions: Sequence[int]) -> dict[str, Any]:
    """Calculate fixed-four-class validation metrics and a true-by-predicted matrix."""
    class_count = len(baseline.CLASS_TO_INDEX)
    if len(targets) != len(predictions) or not targets:
        raise AdvancedTrainingError("Classification metrics require equal, non-empty targets and predictions.")

    matrix = np.zeros((class_count, class_count), dtype=int)
    for target, prediction in zip(targets, predictions):
        if (
            isinstance(target, bool)
            or isinstance(prediction, bool)
            or not isinstance(target, int)
            or not isinstance(prediction, int)
            or not 0 <= target < class_count
            or not 0 <= prediction < class_count
        ):
            raise AdvancedTrainingError("Classification metrics received an invalid class index.")
        matrix[target, prediction] += 1

    class_metrics: list[dict[str, Any]] = []
    for class_index in range(class_count):
        true_positive = int(matrix[class_index, class_index])
        false_positive = int(matrix[:, class_index].sum() - true_positive)
        false_negative = int(matrix[class_index, :].sum() - true_positive)
        true_negative = int(matrix.sum() - true_positive - false_positive - false_negative)
        support = int(matrix[class_index, :].sum())
        predicted_count = int(matrix[:, class_index].sum())
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        class_metrics.append(
            {
                "class_name": baseline.INDEX_TO_CLASS[class_index],
                "class_index": class_index,
                "support": support,
                "predicted_count": predicted_count,
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "true_negative": true_negative,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    correct = int(np.trace(matrix))
    return {
        "accuracy": correct / len(targets),
        "macro_f1": sum(float(metric["f1"]) for metric in class_metrics) / class_count,
        "balanced_accuracy": sum(float(metric["recall"]) for metric in class_metrics)
        / class_count,
        "class_metrics": class_metrics,
        "confusion_matrix": matrix.tolist(),
    }


def validate_batch(images: Tensor, targets: Tensor) -> None:
    """Reject malformed or non-finite batches before the model consumes them."""
    if images.ndim != 4 or images.size(1) != 3:
        raise AdvancedTrainingError("Each input batch must be a four-dimensional RGB tensor.")
    if targets.ndim != 1 or targets.size(0) != images.size(0):
        raise AdvancedTrainingError("Input images and target labels have inconsistent batch dimensions.")
    if targets.numel() == 0:
        raise AdvancedTrainingError("An empty batch is not valid for training or validation.")
    minimum_target = int(targets.min().item())
    maximum_target = int(targets.max().item())
    if minimum_target < 0 or maximum_target >= len(baseline.CLASS_TO_INDEX):
        raise AdvancedTrainingError("A batch contains a target outside the approved four-class mapping.")
    require_finite_tensor(images, "input tensor")


def run_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    collect_predictions: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one FP16 Train or Validation pass, collecting only requested Validation rows."""
    is_training = optimizer is not None
    if is_training != (scaler is not None):
        raise AdvancedTrainingError("Optimizer and GradScaler must be supplied together for training.")
    if device.type != "cuda":
        raise AdvancedTrainingError("Advanced experiment epochs require the CUDA FP16 execution path.")

    model.train(is_training)
    total_loss = 0.0
    total_samples = 0
    targets_all: list[int] = []
    predictions_all: list[int] = []
    prediction_rows: list[dict[str, Any]] = []
    grad_context = torch.enable_grad() if is_training else torch.no_grad()

    with grad_context:
        for images, targets, source_paths in loader:
            if not isinstance(images, Tensor) or not isinstance(targets, Tensor):
                raise AdvancedTrainingError("DataLoader yielded an invalid batch type.")
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            validate_batch(images, targets)
            if is_training:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                logits = model(images)
            if logits.ndim != 2 or logits.size(0) != targets.size(0) or logits.size(1) != len(
                baseline.CLASS_TO_INDEX
            ):
                raise AdvancedTrainingError("Model output does not match the required four-class logits shape.")
            logits = logits.float()
            require_finite_tensor(logits, "model logits")
            loss = criterion(logits, targets)
            require_finite_tensor(loss, "loss")

            if is_training:
                assert optimizer is not None
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            batch_size = int(targets.size(0))
            total_loss += float(loss.detach().item()) * batch_size
            total_samples += batch_size
            probabilities = torch.softmax(logits.detach(), dim=1)
            require_finite_tensor(probabilities, "class probabilities")
            predictions = probabilities.argmax(dim=1)
            target_values = [int(value) for value in targets.detach().cpu().tolist()]
            prediction_values = [int(value) for value in predictions.detach().cpu().tolist()]
            targets_all.extend(target_values)
            predictions_all.extend(prediction_values)

            if collect_predictions:
                probability_values = probabilities.detach().cpu().tolist()
                for source_path, target, prediction, probability in zip(
                    source_paths, target_values, prediction_values, probability_values
                ):
                    prediction_rows.append(
                        {
                            "canonical_source_path": str(source_path),
                            "true_class_name": baseline.INDEX_TO_CLASS[target],
                            "true_class_index": target,
                            "predicted_class_name": baseline.INDEX_TO_CLASS[prediction],
                            "predicted_class_index": prediction,
                            "is_correct": target == prediction,
                            **{
                                f"probability_{class_index}_{baseline.INDEX_TO_CLASS[class_index]}": float(
                                    probability[class_index]
                                )
                                for class_index in range(len(baseline.CLASS_TO_INDEX))
                            },
                        }
                    )

    if total_samples == 0:
        raise AdvancedTrainingError("An epoch received no samples.")
    average_loss = total_loss / total_samples
    if not math.isfinite(average_loss):
        raise AdvancedTrainingError("Non-finite mean epoch loss encountered; training was stopped.")
    metrics = classification_metrics(targets_all, predictions_all)
    return {
        "loss": average_loss,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "class_metrics": metrics["class_metrics"],
        "confusion_matrix": metrics["confusion_matrix"],
        "targets": targets_all,
        "predictions": predictions_all,
    }, prediction_rows


def scheduler_settings(definition: ExperimentDefinition, epochs: int) -> dict[str, Any]:
    """Return serializable scheduler settings for the requested full run length."""
    if definition.scheduler == "constant":
        return {"name": "constant", "minimum_learning_rate": None, "t_max_epochs": None}
    if definition.scheduler == "cosine_annealing":
        # With two or more epochs, the first epoch uses the initial rate and the
        # final epoch uses eta_min. A one-epoch smoke test remains well defined.
        return {
            "name": "CosineAnnealingLR",
            "minimum_learning_rate": COSINE_MIN_LEARNING_RATE,
            "t_max_epochs": max(1, epochs - 1),
        }
    raise AdvancedTrainingError(f"Unsupported scheduler for {definition.name}: {definition.scheduler}")


def build_scheduler(
    definition: ExperimentDefinition, optimizer: torch.optim.Optimizer, epochs: int
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Build the declared constant or cosine schedule without hidden policy changes."""
    settings = scheduler_settings(definition, epochs)
    if definition.scheduler == "constant":
        return None
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(settings["t_max_epochs"]),
        eta_min=float(settings["minimum_learning_rate"]),
    )


def checkpoint_payload(
    *,
    definition: ExperimentDefinition,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler,
    parameters: Mapping[str, int],
    epoch: int,
    best_epoch: int,
    best_validation_macro_f1: float,
    epoch_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Construct an auditable checkpoint for the current controlled experiment state."""
    return {
        "schema_version": "1.0",
        "experiment_id": definition.identifier,
        "experiment": definition.name,
        "model_name": definition.architecture,
        "pretrained_weights": definition.pretrained_weights,
        "class_to_index": baseline.CLASS_TO_INDEX,
        "parameter_counts": dict(parameters),
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_validation_macro_f1,
        "epoch_metrics": dict(epoch_metrics),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
        "grad_scaler_state_dict": scaler.state_dict(),
    }


def atomic_torch_save(payload: Mapping[str, Any], destination: Path) -> None:
    """Write one checkpoint atomically inside the already-created new run directory."""
    temporary = destination.with_name(f".{destination.name}.tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, destination)


def write_history(history: Sequence[Mapping[str, Any]], output_dir: Path) -> None:
    """Publish the dashboard-compatible history contract after each completed epoch."""
    final_dataset.csv_write(output_dir / "history.csv", HISTORY_FIELDS, history)


def write_predictions(predictions: Sequence[Mapping[str, Any]], output_dir: Path) -> None:
    """Write all four probabilities for every best-checkpoint Validation prediction."""
    final_dataset.csv_write(
        output_dir / "validation_predictions.csv",
        PREDICTION_FIELDS,
        sorted(predictions, key=lambda row: str(row["canonical_source_path"])),
    )


def prediction_probabilities(row: Mapping[str, Any]) -> list[float]:
    """Read and validate one internally produced four-class probability vector."""
    values: list[float] = []
    for class_index in range(len(baseline.CLASS_TO_INDEX)):
        field = f"probability_{class_index}_{baseline.INDEX_TO_CLASS[class_index]}"
        try:
            value = float(row[field])
        except (KeyError, TypeError, ValueError) as exception:
            raise AdvancedTrainingError(f"Validation prediction is missing a valid {field} value.") from exception
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise AdvancedTrainingError(f"Validation prediction has an invalid probability in {field}.")
        values.append(value)
    if abs(sum(values) - 1.0) > 1e-6:
        raise AdvancedTrainingError("Validation prediction probabilities do not sum to one.")
    return values


def error_record(row: Mapping[str, Any], confidence: float) -> dict[str, Any]:
    """Create a compact error record retaining source provenance and all probabilities."""
    return {
        "canonical_source_path": str(row["canonical_source_path"]),
        "true_class_name": str(row["true_class_name"]),
        "true_class_index": int(row["true_class_index"]),
        "predicted_class_name": str(row["predicted_class_name"]),
        "predicted_class_index": int(row["predicted_class_index"]),
        "max_softmax_probability": confidence,
        **{
            f"probability_{class_index}_{baseline.INDEX_TO_CLASS[class_index]}": float(row[
                f"probability_{class_index}_{baseline.INDEX_TO_CLASS[class_index]}"
            ])
            for class_index in range(len(baseline.CLASS_TO_INDEX))
        },
    }


def validation_error_analysis(
    predictions: Sequence[Mapping[str, Any]],
    *,
    high_confidence_threshold: float = HIGH_CONFIDENCE_ERROR_THRESHOLD,
) -> dict[str, Any]:
    """Report high-confidence and tumor-presence errors from Validation predictions only."""
    if not math.isfinite(high_confidence_threshold) or not 0.0 <= high_confidence_threshold <= 1.0:
        raise AdvancedTrainingError("The high-confidence error threshold must be finite and within [0, 1].")

    high_confidence_errors: list[dict[str, Any]] = []
    tumor_false_negatives: list[dict[str, Any]] = []
    tumor_false_positives: list[dict[str, Any]] = []
    for row in predictions:
        true_index = int(row["true_class_index"])
        predicted_index = int(row["predicted_class_index"])
        if (
            true_index not in baseline.INDEX_TO_CLASS
            or predicted_index not in baseline.INDEX_TO_CLASS
            or row.get("true_class_name") != baseline.INDEX_TO_CLASS[true_index]
            or row.get("predicted_class_name") != baseline.INDEX_TO_CLASS[predicted_index]
        ):
            raise AdvancedTrainingError("Validation prediction class names or indices are inconsistent.")
        probabilities = prediction_probabilities(row)
        expected_prediction = max(range(len(probabilities)), key=lambda index: probabilities[index])
        if predicted_index != expected_prediction:
            raise AdvancedTrainingError(
                "Validation prediction class does not match the maximum stored probability."
            )
        is_correct = row.get("is_correct")
        if not isinstance(is_correct, bool) or is_correct != (true_index == predicted_index):
            raise AdvancedTrainingError("Validation prediction is_correct value is inconsistent with class indices.")
        confidence = max(probabilities)
        incorrect = not is_correct
        record = error_record(row, confidence)
        if incorrect and confidence >= high_confidence_threshold:
            high_confidence_errors.append(record)
        true_tumor = baseline.INDEX_TO_CLASS[true_index] != "no_tumor"
        predicted_tumor = baseline.INDEX_TO_CLASS[predicted_index] != "no_tumor"
        if true_tumor and not predicted_tumor:
            tumor_false_negatives.append(record)
        if not true_tumor and predicted_tumor:
            tumor_false_positives.append(record)

    sort_key = lambda record: (-float(record["max_softmax_probability"]), str(record["canonical_source_path"]))
    return {
        "scope": "approved_validation_only",
        "high_confidence_error_threshold": high_confidence_threshold,
        "high_confidence_errors": {
            "count": len(high_confidence_errors),
            "records": sorted(high_confidence_errors, key=sort_key),
        },
        "tumor_false_negatives": {
            "definition": "true class is a tumor class and predicted class is no_tumor",
            "count": len(tumor_false_negatives),
            "records": sorted(tumor_false_negatives, key=sort_key),
        },
        "tumor_false_positives": {
            "definition": "true class is no_tumor and predicted class is a tumor class",
            "count": len(tumor_false_positives),
            "records": sorted(tumor_false_positives, key=sort_key),
        },
    }


def gpu_metadata(device: torch.device) -> dict[str, Any]:
    """Record the concrete CUDA hardware and FP16 execution settings used by a run."""
    properties = torch.cuda.get_device_properties(device)
    return {
        "type": device.type,
        "name": torch.cuda.get_device_name(device),
        "total_memory_mb": properties.total_memory / (1024**2),
        "compute_capability": [properties.major, properties.minor],
        "cuda_version": torch.version.cuda,
        "amp_dtype": "float16",
        "grad_scaler_enabled": True,
    }


def training_config(
    args: argparse.Namespace,
    inputs: baseline.ValidatedTrainingInputs,
    definition: ExperimentDefinition,
    parameters: Mapping[str, int],
    device_info: Mapping[str, Any],
) -> dict[str, Any]:
    """Record reproducible model, data, objective, and safety settings for one run."""
    return {
        "schema_version": "1.0",
        "created_at_utc": baseline.utc_now(),
        "experiment": {
            "id": definition.identifier,
            "name": definition.name,
            "manual_execution_only": True,
        },
        "seed": args.seed,
        "determinism": {
            "python_random_seeded": True,
            "numpy_seeded": True,
            "torch_cpu_seeded": True,
            "torch_cuda_seeded": True,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "train_loader_generator_seed": args.seed,
            "validation_loader_generator_seed": args.seed + 1,
        },
        "device": dict(device_info),
        "model": {
            "architecture": definition.architecture,
            "pretrained_weights": definition.pretrained_weights,
            "fine_tuning": "all_layers",
            "class_to_index": baseline.CLASS_TO_INDEX,
            "parameter_counts": dict(parameters),
        },
        "data": {
            "raw_data_root": final_dataset.project_relative(inputs.data_root),
            "approval_directory": final_dataset.project_relative(inputs.approval_dir),
            "approval_integrity": inputs.approval_integrity,
            "image_mode": "RGB",
            "image_size": list(IMAGE_SIZE),
            "normalization": {
                "mean": list(baseline.IMAGENET_MEAN),
                "std": list(baseline.IMAGENET_STD),
            },
            "train_augmentation": augmentation_description(),
            "validation_transform": "Baseline-preserved Resize(224x224, bilinear) + ToTensor + ImageNet normalization",
            "validation_augmentation": "none",
            "source_directory_names_used_as_split_assignments": False,
        },
        "training": {
            "epochs_requested": args.epochs,
            "epochs_maximum": MAX_EPOCHS,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": WEIGHT_DECAY,
            "optimizer": "AdamW",
            "class_weighting": {"policy": "none", "matches_baseline": True},
            "training_objective": {
                "name": "CrossEntropyLoss",
                "label_smoothing": LABEL_SMOOTHING,
                "applies_to": "Train_only",
            },
            "validation_objective": {
                "name": "CrossEntropyLoss",
                "label_smoothing": 0.0,
                "reported_as": "unsmoothed_cross_entropy_and_negative_log_likelihood",
                "applies_to": "Validation_only",
            },
            "scheduler": scheduler_settings(definition, args.epochs),
            "early_stopping": {
                "monitor": "validation_macro_f1",
                "mode": "max",
                "patience": EARLY_STOPPING_PATIENCE,
            },
            "num_workers": args.num_workers,
            "mixed_precision": "cuda_fp16_autocast_with_grad_scaler",
            "test_inference_or_evaluation_performed": False,
        },
    }


def public_validation_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Select JSON-safe comparable Validation facts, omitting raw target arrays."""
    return {
        "loss": float(metrics["loss"]),
        "unsmoothed_cross_entropy": float(metrics["loss"]),
        "negative_log_likelihood": float(metrics["loss"]),
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "class_metrics": list(metrics["class_metrics"]),
        "confusion_matrix": list(metrics["confusion_matrix"]),
    }


def validate_cli_arguments(args: argparse.Namespace) -> ExperimentDefinition:
    """Reject unsafe or uncontrolled command-line settings before input validation."""
    definition = experiment_definition(args.experiment)
    if isinstance(args.epochs, bool) or not isinstance(args.epochs, int) or not 1 <= args.epochs <= MAX_EPOCHS:
        raise AdvancedTrainingError(f"--epochs must be an integer between 1 and {MAX_EPOCHS}.")
    if isinstance(args.batch_size, bool) or not isinstance(args.batch_size, int) or args.batch_size <= 0:
        raise AdvancedTrainingError("--batch-size must be a positive integer.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise AdvancedTrainingError("--learning-rate must be a positive finite value.")
    if isinstance(args.num_workers, bool) or not isinstance(args.num_workers, int) or args.num_workers < 0:
        raise AdvancedTrainingError("--num-workers must be an integer that is zero or greater.")
    if (
        isinstance(args.seed, bool)
        or not isinstance(args.seed, int)
        or not 0 <= args.seed < 2**63
    ):
        raise AdvancedTrainingError("--seed must be an integer from 0 through 2**63 - 1.")
    if args.output_dir is not None and not isinstance(args.output_dir, Path):
        raise AdvancedTrainingError("--output-dir must be a filesystem path.")
    return definition


def resolve_new_output_dir(args: argparse.Namespace, definition: ExperimentDefinition) -> Path:
    """Resolve a create-only report directory without touching any existing experiment run."""
    requested = args.output_dir if args.output_dir is not None else default_output_dir(definition)
    try:
        output_dir = baseline.resolve_new_output_dir(requested)
    except baseline.BaselineTrainingError as exception:
        raise AdvancedTrainingError(str(exception)) from exception
    reserved_dirs = {E00_BASELINE_DIR.resolve(), LEGACY_BASELINE_DIR.resolve()}
    if any(output_dir == reserved or reserved in output_dir.parents for reserved in reserved_dirs):
        raise AdvancedTrainingError(
            "E00 baseline artifacts are immutable comparison inputs; choose a separate advanced experiment directory."
        )
    return output_dir


def create_output_dir(output_dir: Path) -> None:
    """Create the already-vetted result directory through the baseline create-only safeguard."""
    try:
        baseline.create_output_dir(output_dir)
    except baseline.BaselineTrainingError as exception:
        raise AdvancedTrainingError(str(exception)) from exception


def train(args: argparse.Namespace) -> Path:
    """Run exactly one declared Train/Validation experiment and leave Test untouched."""
    definition = validate_cli_arguments(args)
    final_dataset.ensure_sagemaker_runtime()
    try:
        inputs = baseline.validate_training_inputs()
    except baseline.BaselineTrainingError as exception:
        raise AdvancedTrainingError(str(exception)) from exception

    output_dir = resolve_new_output_dir(args, definition)
    device = require_cuda()
    baseline.set_seed(args.seed)
    train_loader, validation_loader = build_data_loaders(
        inputs, args.batch_size, args.num_workers, args.seed
    )
    model = build_model(definition, device)
    parameters = parameter_counts(model)
    if parameters["total"] <= 0 or parameters["trainable"] <= 0:
        raise AdvancedTrainingError("The experiment model has no trainable parameters.")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=WEIGHT_DECAY
    )
    scheduler = build_scheduler(definition, optimizer, args.epochs)
    train_criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    validation_criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    config = training_config(args, inputs, definition, parameters, gpu_metadata(device))

    create_output_dir(output_dir)
    final_dataset.json_write(output_dir / "training_config.json", config)

    history: list[dict[str, Any]] = []
    best_validation_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False

    for epoch in range(1, args.epochs + 1):
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        epoch_started = time.perf_counter()
        learning_rate = float(optimizer.param_groups[0]["lr"])
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise AdvancedTrainingError("Optimizer produced an invalid learning rate.")
        train_metrics, _ = run_epoch(
            model,
            train_loader,
            train_criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
        )
        validation_metrics, _ = run_epoch(model, validation_loader, validation_criterion, device)
        torch.cuda.synchronize(device)
        epoch_duration_seconds = time.perf_counter() - epoch_started
        peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
            "learning_rate": learning_rate,
            "epoch_duration_seconds": epoch_duration_seconds,
            "peak_gpu_memory_mb": peak_gpu_memory_mb,
        }
        history.append(row)
        improved = validation_metrics["macro_f1"] > best_validation_macro_f1
        if improved:
            best_validation_macro_f1 = float(validation_metrics["macro_f1"])
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        should_stop_early = epochs_without_improvement >= EARLY_STOPPING_PATIENCE
        # Advance only after recording the rate actually used for this epoch. Do
        # not step after the final or early-stopped epoch, which keeps the final
        # checkpoint at the final rate that was actually used.
        if scheduler is not None and not should_stop_early and epoch < args.epochs:
            scheduler.step()
        payload = checkpoint_payload(
            definition=definition,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            parameters=parameters,
            epoch=epoch,
            best_epoch=best_epoch,
            best_validation_macro_f1=best_validation_macro_f1,
            epoch_metrics=row,
        )
        if improved:
            atomic_torch_save(payload, output_dir / "best_model.pt")
        atomic_torch_save(payload, output_dir / "last_model.pt")
        write_history(history, output_dir)
        LOGGER.info(
            "[%s] epoch %d/%d | train loss %.4f, acc %.4f, macro F1 %.4f | "
            "validation loss %.4f, acc %.4f, macro F1 %.4f, balanced acc %.4f | "
            "lr %.8f | %.1fs | peak %.1f MiB",
            definition.identifier,
            epoch,
            args.epochs,
            train_metrics["loss"],
            train_metrics["accuracy"],
            train_metrics["macro_f1"],
            validation_metrics["loss"],
            validation_metrics["accuracy"],
            validation_metrics["macro_f1"],
            validation_metrics["balanced_accuracy"],
            learning_rate,
            epoch_duration_seconds,
            peak_gpu_memory_mb,
        )
        if should_stop_early:
            stopped_early = True
            LOGGER.info(
                "[%s] early stopping after epoch %d; Validation Macro F1 did not improve for %d epochs.",
                definition.identifier,
                epoch,
                EARLY_STOPPING_PATIENCE,
            )
            break

    best_checkpoint = torch.load(
        output_dir / "best_model.pt", map_location=device, weights_only=True
    )
    if not isinstance(best_checkpoint, Mapping) or "model_state_dict" not in best_checkpoint:
        raise AdvancedTrainingError("best_model.pt is missing its model_state_dict.")
    model.load_state_dict(best_checkpoint["model_state_dict"])
    best_validation, prediction_rows = run_epoch(
        model,
        validation_loader,
        validation_criterion,
        device,
        collect_predictions=True,
    )
    write_predictions(prediction_rows, output_dir)
    baseline.write_visualizations(history, best_validation, output_dir)

    summary = {
        "schema_version": "1.0",
        "completed_at_utc": baseline.utc_now(),
        "status": "completed",
        "experiment": {"id": definition.identifier, "name": definition.name},
        "model": {
            "architecture": definition.architecture,
            "pretrained_weights": definition.pretrained_weights,
            "parameter_counts": parameters,
        },
        "epochs_requested": args.epochs,
        "epochs_completed": len(history),
        "early_stopping": {
            "patience": EARLY_STOPPING_PATIENCE,
            "stopped_early": stopped_early,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_validation_macro_f1,
        },
        "best_validation": public_validation_metrics(best_validation),
        "validation_error_analysis": validation_error_analysis(prediction_rows),
        "limitations": [
            "Patient-level independence remains unverified by the approved image-level split.",
            "Validation is used for early stopping and best-checkpoint selection, so it is not an independent final-performance estimate.",
            "The approved Test split was not loaded, inferred, or evaluated by this experiment.",
        ],
        "last_epoch": history[-1],
        "test_evaluation": {
            "performed": False,
            "reason": "Test inference and performance evaluation are outside Phase 09A controlled training.",
        },
        "artifacts": list(ARTIFACT_FILENAMES),
    }
    final_dataset.json_write(output_dir / "training_summary.json", summary)
    return output_dir


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse a single controlled model experiment without opening data or reports."""
    parser = argparse.ArgumentParser(
        description=(
            "Train one approved NeuroScope-AI experiment using Train and Validation only. "
            "Test images are never loaded or evaluated."
        )
    )
    parser.add_argument("--experiment", choices=tuple(EXPERIMENTS), required=True)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS, help="Maximum epochs, from 1 through 20.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Training and validation batch size. ConvNeXt-Tiny may use 16 if 32 exhausts GPU memory.",
    )
    parser.add_argument(
        "--learning-rate", type=float, default=DEFAULT_LEARNING_RATE, help="Initial AdamW learning rate."
    )
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS, help="DataLoader worker count.")
    parser.add_argument(
        "--seed", type=int, default=baseline.SEED, help="Reproducibility seed; defaults to the baseline seed."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="New create-only directory below reports/. Defaults to a distinct directory for the experiment.",
    )
    return parser.parse_args(argv)


def configure_logging() -> None:
    """Configure concise terminal logging without creating a log artifact."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    """Execute one controlled advanced experiment from the approved SageMaker clone."""
    configure_logging()
    args = parse_arguments(argv)
    try:
        output_dir = train(args)
    except (
        AdvancedTrainingError,
        baseline.BaselineTrainingError,
        final_dataset.FinalDatasetError,
        OSError,
        ValueError,
        RuntimeError,
        csv.Error,
        json.JSONDecodeError,
    ) as exception:
        LOGGER.error("Advanced classification experiment did not complete: %s", exception)
        return 2
    LOGGER.info("Advanced classification experiment completed: %s", output_dir)
    LOGGER.info("Validation-only training complete. Test images were not loaded or evaluated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
