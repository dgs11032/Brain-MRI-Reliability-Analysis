#!/usr/bin/env python3
"""Run controlled Phase 11.6 Train/Validation segmentation experiments.

This script imports the Phase 11.5 baseline data contract and metric definitions
without modifying it. The active manifest remains the only split authority;
Test and Excluded pair assets are never resolved, opened, inferred, or scored.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import logging
import math
import os
import random
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as functional
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models
from torchvision.transforms import InterpolationMode, functional as transform_functional

import final_strategy_b_dataset as final_dataset
import generate_segmentation_eda as segmentation_eda
import train_segmentation_unet_baseline as baseline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
SEGMENTATION_REPORTS_DIR = REPORTS_DIR / "segmentation"
TRAINING_DIR = SEGMENTATION_REPORTS_DIR / "training"
DEFAULT_MANIFEST_DIR = baseline.DEFAULT_MANIFEST_DIR
DEFAULT_PAIRS_DIR = baseline.DEFAULT_PAIRS_DIR
DEFAULT_BASELINE_DIR = baseline.DEFAULT_OUTPUT_DIR
DEFAULT_COMMON_EVALUATION_SIZE = 256
DEFAULT_SMOKE_OUTPUT_DIR = TRAINING_DIR / "segmentation_experiment_smoke_v1"

SEED = 20261125
MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10
DEFAULT_BATCH_SIZE = 16
DEFAULT_LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
PREDICTION_THRESHOLD = 0.5
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.25
FIGURE_DPI = 220
GALLERY_SIZE = baseline.GALLERY_SIZE

CLASS_NAMES = segmentation_eda.CLASS_NAMES
CLASS_COLORS = segmentation_eda.CLASS_COLORS
SIZE_BINS = ("small", "medium", "large")

HISTORY_FIELDS = (
    "epoch",
    "train_loss",
    "validation_loss",
    "validation_mean_dice",
    "validation_mean_iou",
    "validation_mean_precision",
    "validation_mean_recall",
    "validation_mean_specificity",
    "validation_mean_pixel_accuracy",
    "validation_empty_prediction_rate",
    "validation_class_macro_dice",
    "validation_class_macro_iou",
    "validation_worst_class_dice",
    "validation_class_dice_gap",
    "validation_glioma_dice",
    "validation_inference_seconds",
    "learning_rate",
    "epoch_duration_seconds",
    "peak_gpu_memory_mb",
)
PREDICTION_FIELDS = baseline.PREDICTION_FIELDS
CLASSWISE_FIELDS = baseline.CLASSWISE_FIELDS
SIZEWISE_FIELDS = baseline.SIZEWISE_FIELDS
COMMON_CLASSWISE_FIELDS = (*CLASSWISE_FIELDS, "evaluation_image_size", "evaluation_scope")
BASELINE_COMPARISON_FIELDS = (
    "class_label",
    "baseline_mean_dice_256",
    "experiment_mean_dice_common_resolution",
    "dice_delta_vs_baseline",
    "evaluation_image_size",
)

LOGGER = logging.getLogger("neuroscope.train_segmentation_experiment")
JsonDict = dict[str, Any]


class SegmentationExperimentError(RuntimeError):
    """Raised when a controlled Phase 11.6 segmentation experiment is unsafe."""


@dataclass(frozen=True)
class ExperimentDefinition:
    identifier: str
    description: str
    model: str
    sampling: str
    loss: str
    image_size: int


EXPERIMENTS = {
    "S01": ExperimentDefinition("S01", "U-Net + class-balanced Train sampling", "unet", "class_balanced", "bce_dice", 256),
    "S02": ExperimentDefinition("S02", "U-Net + focal-dice loss", "unet", "uniform", "focal_dice", 256),
    "S03": ExperimentDefinition("S03", "ResNet34 U-Net + ImageNet pretrained encoder", "resnet34_unet", "uniform", "bce_dice", 256),
    "S04": ExperimentDefinition("S04", "Attention U-Net", "attention_unet", "uniform", "bce_dice", 256),
    "S05": ExperimentDefinition("S05", "U-Net + 512 input", "unet", "uniform", "bce_dice", 512),
}


@dataclass(frozen=True)
class ExperimentInputs:
    baseline_inputs: baseline.SegmentationInputs
    image_size: int
    sample_by_id: Mapping[str, segmentation_eda.ActiveSample]
    train_class_weights: Mapping[str, float]
    common_evaluation_size: int


@dataclass(frozen=True)
class ExperimentPrediction:
    record: baseline.PredictionRecord
    image: np.ndarray | None = None
    target: np.ndarray | None = None
    prediction: np.ndarray | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise SegmentationExperimentError("CUDA is required for Phase 11.6 mixed-precision experiments.")
    return torch.device("cuda")


def require_finite(value: Tensor, label: str) -> None:
    if not torch.isfinite(value).all().item():
        raise SegmentationExperimentError(f"Non-finite {label} encountered.")


def set_seed(seed: int) -> None:
    baseline.set_seed(seed)


def seed_worker(worker_id: int) -> None:
    baseline.seed_worker(worker_id)


def resolve_new_output_dir(path: Path) -> Path:
    try:
        output = final_dataset.resolve_reports_artifact_path(path, must_exist=False, directory=True)
    except final_dataset.FinalDatasetError as exception:
        raise SegmentationExperimentError(str(exception)) from exception
    if output.parent != TRAINING_DIR.resolve():
        raise SegmentationExperimentError("Experiment output must be a direct new child of reports/segmentation/training/.")
    if output.exists():
        raise SegmentationExperimentError(f"Refusing to overwrite an existing experiment output: {output}")
    return output


def create_output_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir()
    except FileExistsError as exception:
        raise SegmentationExperimentError(f"Refusing to overwrite existing experiment output: {path}") from exception


def atomic_torch_save(payload: Mapping[str, Any], destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, destination)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    final_dataset.json_write(path, payload)


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    final_dataset.csv_write(path, fields, rows)



def validate_inputs(manifest_dir: Path, pairs_dir: Path, image_size: int) -> ExperimentInputs:
    if image_size not in {256, 512}:
        raise SegmentationExperimentError("--image-size must be 256 or 512.")
    try:
        base_inputs = baseline.validate_inputs(manifest_dir, pairs_dir)
    except baseline.SegmentationTrainingError as exception:
        raise SegmentationExperimentError(str(exception)) from exception
    train_samples = base_inputs.samples_by_split["Train"]
    validation_samples = base_inputs.samples_by_split["Validation"]
    if not train_samples or not validation_samples:
        raise SegmentationExperimentError("Manifest must provide non-empty Train and Validation samples.")
    counts = Counter(sample.class_label for sample in train_samples)
    if set(counts) != set(CLASS_NAMES) or any(counts[name] < 1 for name in CLASS_NAMES):
        raise SegmentationExperimentError("Train samples must cover every approved segmentation class for class-balanced sampling.")
    weights = {name: 1.0 / counts[name] for name in CLASS_NAMES}
    return ExperimentInputs(
        baseline_inputs=base_inputs,
        image_size=image_size,
        sample_by_id={sample.sample_id: sample for sample in validation_samples},
        train_class_weights=weights,
        common_evaluation_size=DEFAULT_COMMON_EVALUATION_SIZE,
    )


class ExperimentSegmentationDataset(baseline.SegmentationPairDataset):
    """Phase 11.5 pair loader with only resolution parameterization added."""

    def __init__(
        self,
        samples: Sequence[segmentation_eda.ActiveSample],
        pairs_dir: Path,
        *,
        split: str,
        augment: bool,
        seed: int,
        image_size: int,
    ) -> None:
        super().__init__(samples, pairs_dir, split=split, augment=augment, seed=seed)
        if image_size not in {256, 512}:
            raise SegmentationExperimentError("Experiment image size must be 256 or 512.")
        self.image_size = image_size

    def _augment_pair(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        if not self.augment:
            return image, mask
        if random.random() < 0.25:
            image = transform_functional.hflip(image)
            mask = transform_functional.hflip(mask)
        angle = random.uniform(-7.0, 7.0)
        translation = int(round(0.03 * self.image_size))
        translate = (random.randint(-translation, translation), random.randint(-translation, translation))
        image = transform_functional.affine(
            image, angle=angle, translate=translate, scale=1.0, shear=(0.0, 0.0), interpolation=InterpolationMode.BILINEAR, fill=0
        )
        mask = transform_functional.affine(
            mask, angle=angle, translate=translate, scale=1.0, shear=(0.0, 0.0), interpolation=InterpolationMode.NEAREST, fill=0
        )
        return image, mask

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, str, str, float]:
        sample = self.samples[index]
        try:
            image, mask = baseline._safe_open_pair(sample, self.pairs_dir)
        except baseline.SegmentationTrainingError as exception:
            raise SegmentationExperimentError(str(exception)) from exception
        if mask.size != image.size:
            mask = mask.resize(image.size, resample=Image.Resampling.NEAREST)
        source_foreground = int((np.asarray(mask, dtype=np.uint8) > 0).sum())
        if sample.foreground_pixels > 0 and source_foreground == 0:
            raise SegmentationExperimentError(
                f"Decoded mask is empty despite positive manifest foreground_pixels for {sample.sample_id}."
            )
        image = transform_functional.resize(image, (self.image_size, self.image_size), interpolation=InterpolationMode.BILINEAR, antialias=True)
        mask = transform_functional.resize(mask, (self.image_size, self.image_size), interpolation=InterpolationMode.NEAREST)
        before_augmentation_foreground = int((np.asarray(mask, dtype=np.uint8) > 0).sum())
        if source_foreground > 0 and before_augmentation_foreground == 0:
            raise SegmentationExperimentError(f"Tumor mask disappeared during nearest-neighbor resize for {sample.sample_id}.")
        image, mask = self._augment_pair(image, mask)
        image_tensor = transform_functional.to_tensor(image).float()
        mask_tensor = torch.from_numpy((np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32, copy=False)).unsqueeze(0)
        if tuple(image_tensor.shape) != (1, self.image_size, self.image_size) or tuple(mask_tensor.shape) != tuple(image_tensor.shape):
            raise SegmentationExperimentError(f"Invalid image/mask tensor shapes for {sample.sample_id}.")
        if source_foreground > 0 and int(mask_tensor.sum().item()) == 0:
            raise SegmentationExperimentError(f"Tumor mask disappeared during Train geometric augmentation for {sample.sample_id}.")
        require_finite(image_tensor, "segmentation image tensor")
        require_finite(mask_tensor, "segmentation mask tensor")
        if torch.any((mask_tensor != 0) & (mask_tensor != 1)).item():
            raise SegmentationExperimentError(f"Mask tensor is not binary for {sample.sample_id}.")
        return image_tensor, mask_tensor, sample.sample_id, sample.class_label, sample.foreground_fraction


def build_data_loaders(
    inputs: ExperimentInputs,
    batch_size: int,
    num_workers: int,
    *,
    sampling: str,
    smoke_test: bool,
    smoke_train_samples: int,
    smoke_validation_samples: int,
    seed: int,
) -> tuple[DataLoader[Any], DataLoader[Any], tuple[segmentation_eda.ActiveSample, ...], tuple[segmentation_eda.ActiveSample, ...], JsonDict]:
    if sampling not in {"uniform", "class_balanced"}:
        raise SegmentationExperimentError("--sampling must be uniform or class_balanced.")
    train_samples = inputs.baseline_inputs.samples_by_split["Train"]
    validation_samples = inputs.baseline_inputs.samples_by_split["Validation"]
    if smoke_test:
        train_samples = baseline.select_smoke_subset(train_samples, smoke_train_samples, seed)
        validation_samples = baseline.select_smoke_subset(validation_samples, smoke_validation_samples, seed + 1)
    train_dataset = ExperimentSegmentationDataset(train_samples, inputs.baseline_inputs.pairs_dir, split="Train", augment=True, seed=seed, image_size=inputs.image_size)
    validation_dataset = ExperimentSegmentationDataset(validation_samples, inputs.baseline_inputs.pairs_dir, split="Validation", augment=False, seed=seed + 1, image_size=inputs.image_size)
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": seed_worker,
    }
    train_generator = torch.Generator().manual_seed(seed)
    if sampling == "uniform":
        train_loader = DataLoader(train_dataset, shuffle=True, generator=train_generator, **common)
        sampling_record = {
            "policy": "uniform",
            "applies_to": "Train_only",
            "validation_sampling": "sequential_unchanged",
            "replacement": False,
            "num_samples": len(train_dataset),
            "class_inverse_frequency_weights": {name: 1.0 for name in CLASS_NAMES},
        }
    else:
        selected_counts = Counter(sample.class_label for sample in train_samples)
        if set(selected_counts) != set(CLASS_NAMES) or any(selected_counts[name] < 1 for name in CLASS_NAMES):
            raise SegmentationExperimentError("class_balanced sampling requires every class in the selected Train dataset.")
        actual_weights = {name: 1.0 / selected_counts[name] for name in CLASS_NAMES}
        weights = torch.as_tensor([actual_weights[sample.class_label] for sample in train_samples], dtype=torch.double)
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(train_dataset), replacement=True, generator=train_generator)
        train_loader = DataLoader(train_dataset, shuffle=False, sampler=sampler, **common)
        sampling_record = {
            "policy": "class_balanced_inverse_frequency",
            "applies_to": "Train_only",
            "validation_sampling": "sequential_unchanged",
            "replacement": True,
            "num_samples": len(train_dataset),
            "class_inverse_frequency_weights": actual_weights,
            "train_class_counts_used_for_weights": dict(selected_counts),
            "per_sample_weight_definition": "weight[class_label] = 1 / selected Train class count",
        }
    validation_loader = DataLoader(validation_dataset, shuffle=False, generator=torch.Generator().manual_seed(seed + 1), **common)
    return train_loader, validation_loader, tuple(train_samples), tuple(validation_samples), sampling_record


class AttentionGate(nn.Module):
    def __init__(self, gating_channels: int, skip_channels: int, intermediate_channels: int) -> None:
        super().__init__()
        self.gating = nn.Sequential(nn.Conv2d(gating_channels, intermediate_channels, 1, bias=False), nn.BatchNorm2d(intermediate_channels))
        self.skip = nn.Sequential(nn.Conv2d(skip_channels, intermediate_channels, 1, bias=False), nn.BatchNorm2d(intermediate_channels))
        self.attention = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(intermediate_channels, 1, 1), nn.Sigmoid())

    def forward(self, gate: Tensor, skip: Tensor) -> Tensor:
        return skip * self.attention(self.gating(gate) + self.skip(skip))


class AttentionUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc1 = baseline.DoubleConv(1, 32)
        self.enc2 = baseline.DoubleConv(32, 64)
        self.enc3 = baseline.DoubleConv(64, 128)
        self.enc4 = baseline.DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = baseline.DoubleConv(256, 512)
        self.up4 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.att4 = AttentionGate(256, 256, 128)
        self.dec4 = baseline.DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.att3 = AttentionGate(128, 128, 64)
        self.dec3 = baseline.DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.att2 = AttentionGate(64, 64, 32)
        self.dec2 = baseline.DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.att1 = AttentionGate(32, 32, 16)
        self.dec1 = baseline.DoubleConv(64, 32)
        self.output = nn.Conv2d(32, 1, 1)

    def forward(self, image: Tensor) -> Tensor:
        first = self.enc1(image)
        second = self.enc2(self.pool(first))
        third = self.enc3(self.pool(second))
        fourth = self.enc4(self.pool(third))
        center = self.bottleneck(self.pool(fourth))
        up4 = self.up4(center)
        decoded4 = self.dec4(torch.cat((up4, self.att4(up4, fourth)), dim=1))
        up3 = self.up3(decoded4)
        decoded3 = self.dec3(torch.cat((up3, self.att3(up3, third)), dim=1))
        up2 = self.up2(decoded3)
        decoded2 = self.dec2(torch.cat((up2, self.att2(up2, second)), dim=1))
        up1 = self.up1(decoded2)
        decoded1 = self.dec1(torch.cat((up1, self.att1(up1, first)), dim=1))
        return self.output(decoded1)


class ResNet34UNet(nn.Module):
    """ResNet34 encoder U-Net with explicit grayscale-to-ImageNet preprocessing."""

    def __init__(self, *, pretrained: bool) -> None:
        super().__init__()
        if not pretrained:
            raise SegmentationExperimentError("ResNet34 U-Net requires --pretrained-encoder for the approved S03 experiment.")
        try:
            weights = models.ResNet34_Weights.IMAGENET1K_V1
            encoder = models.resnet34(weights=weights)
        except AttributeError as exception:
            raise SegmentationExperimentError("Installed torchvision does not provide ResNet34 ImageNet pretrained weights.") from exception
        except (OSError, RuntimeError) as exception:
            raise SegmentationExperimentError(
                "Could not download or initialize ImageNet pretrained ResNet34 weights. Random initialization fallback is forbidden."
            ) from exception
        self.conv1 = encoder.conv1
        self.bn1 = encoder.bn1
        self.relu = encoder.relu
        self.maxpool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.dec3 = baseline.DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec2 = baseline.DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec1 = baseline.DoubleConv(128, 64)
        self.up0 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec0 = baseline.DoubleConv(96, 64)
        self.up_final = nn.ConvTranspose2d(64, 32, 2, 2)
        self.final = baseline.DoubleConv(32, 32)
        self.output = nn.Conv2d(32, 1, 1)

    def forward(self, image: Tensor) -> Tensor:
        # Dataset tensors remain grayscale [0,1]. Replication and ImageNet
        # normalization occur here for pretrained encoder compatibility.
        rgb = image.repeat(1, 3, 1, 1)
        rgb = (rgb - self.imagenet_mean) / self.imagenet_std
        stem = self.relu(self.bn1(self.conv1(rgb)))      # H/2
        layer1 = self.layer1(self.maxpool(stem))          # H/4
        layer2 = self.layer2(layer1)                      # H/8
        layer3 = self.layer3(layer2)                      # H/16
        layer4 = self.layer4(layer3)                      # H/32
        decoded3 = self.dec3(torch.cat((self.up3(layer4), layer3), dim=1))
        decoded2 = self.dec2(torch.cat((self.up2(decoded3), layer2), dim=1))
        decoded1 = self.dec1(torch.cat((self.up1(decoded2), layer1), dim=1))
        decoded0 = self.dec0(torch.cat((self.up0(decoded1), stem), dim=1))
        return self.output(self.final(self.up_final(decoded0)))


def build_model(model_name: str, device: torch.device, *, pretrained_encoder: bool) -> nn.Module:
    if model_name == "unet":
        model = baseline.UNetBaseline()
    elif model_name == "attention_unet":
        model = AttentionUNet()
    elif model_name == "resnet34_unet":
        model = ResNet34UNet(pretrained=pretrained_encoder)
    else:
        raise SegmentationExperimentError("--model must be unet, attention_unet, or resnet34_unet.")
    return model.to(device)


def binary_focal_loss(logits: Tensor, targets: Tensor, *, alpha: float, gamma: float) -> Tensor:
    if not 0 <= alpha <= 1 or gamma < 0 or not math.isfinite(alpha) or not math.isfinite(gamma):
        raise SegmentationExperimentError("Focal alpha must be within [0,1] and gamma must be a nonnegative finite value.")
    logits = logits.float()
    targets = targets.float()
    bce = functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probabilities = torch.sigmoid(logits)
    p_t = probabilities * targets + (1 - probabilities) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    value = (alpha_t * torch.pow(1 - p_t, gamma) * bce).mean()
    require_finite(value, "binary focal loss")
    return value


def loss_value(logits: Tensor, masks: Tensor, *, loss_name: str, focal_alpha: float, focal_gamma: float, bce: nn.BCEWithLogitsLoss) -> Tensor:
    if loss_name == "bce_dice":
        try:
            return baseline.composite_loss(logits, masks, bce)
        except baseline.SegmentationTrainingError as exception:
            raise SegmentationExperimentError(str(exception)) from exception
    if loss_name == "focal_dice":
        value = binary_focal_loss(logits, masks, alpha=focal_alpha, gamma=focal_gamma) + baseline.soft_dice_loss(logits.float(), masks)
        require_finite(value, "focal + soft dice loss")
        return value
    raise SegmentationExperimentError("--loss must be bce_dice or focal_dice.")


def validate_batch(images: Tensor, masks: Tensor, image_size: int) -> None:
    if images.ndim != 4 or masks.ndim != 4 or images.shape != masks.shape:
        raise SegmentationExperimentError("Experiment image and mask batches must have matching NCHW shapes.")
    if images.shape[1] != 1 or tuple(images.shape[2:]) != (image_size, image_size):
        raise SegmentationExperimentError("Experiment inputs must be grayscale tensors at the configured square resolution.")
    require_finite(images, "experiment image batch")
    require_finite(masks, "experiment mask batch")
    if torch.any((masks != 0) & (masks != 1)).item():
        raise SegmentationExperimentError("Experiment batch contains non-binary masks.")


def prediction_metric_records(
    probabilities: Tensor,
    masks: Tensor,
    sample_ids: Sequence[str],
    class_labels: Sequence[str],
    manifest_fractions: Sequence[Any],
    inputs: ExperimentInputs,
) -> list[baseline.PredictionRecord]:
    try:
        metrics = baseline.per_image_metrics(probabilities, masks)
    except baseline.SegmentationTrainingError as exception:
        raise SegmentationExperimentError(str(exception)) from exception
    result: list[baseline.PredictionRecord] = []
    for sample_id, class_label, fraction, metric in zip(sample_ids, class_labels, manifest_fractions, metrics):
        sample = inputs.sample_by_id.get(str(sample_id))
        if sample is None:
            raise SegmentationExperimentError("Validation loader yielded a sample outside the approved Validation split.")
        result.append(
            baseline.PredictionRecord(
                sample_id=str(sample_id),
                class_label=str(class_label),
                size_bin=segmentation_eda.assign_size_bin(sample.foreground_fraction, inputs.baseline_inputs.size_bins),
                manifest_foreground_fraction=float(fraction),
                **metric,
            )
        )
    return result



def summarize_class_metrics(records: Sequence[baseline.PredictionRecord]) -> tuple[list[JsonDict], JsonDict]:
    rows = baseline.grouped_metrics(records, "class_label", CLASS_NAMES)
    valid = [row for row in rows if int(row["sample_count"]) > 0]
    dices = [float(row["mean_dice"]) for row in valid]
    ious = [float(row["mean_iou"]) for row in valid]
    if len(dices) != len(CLASS_NAMES):
        raise SegmentationExperimentError("Validation class-wise metrics do not cover every approved segmentation class.")
    return rows, {
        "class_macro_dice": float(np.mean(dices)),
        "class_macro_iou": float(np.mean(ious)),
        "worst_class_dice": float(np.min(dices)),
        "class_dice_gap": float(np.max(dices) - np.min(dices)),
        "glioma_dice": float(next(row["mean_dice"] for row in rows if row["class_label"] == "glioma_tumor")),
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    image_size: int,
    loss_name: str,
    focal_alpha: float,
    focal_gamma: float,
    inputs: ExperimentInputs | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    collect_predictions: bool = False,
) -> tuple[JsonDict, list[baseline.PredictionRecord]]:
    is_training = optimizer is not None
    if is_training != (scaler is not None):
        raise SegmentationExperimentError("Optimizer and GradScaler must be supplied together for Train epochs.")
    if device.type != "cuda":
        raise SegmentationExperimentError("Phase 11.6 epochs require the CUDA mixed-precision execution path.")
    model.train(is_training)
    bce = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_samples = 0
    metric_rows: list[JsonDict] = []
    records: list[baseline.PredictionRecord] = []
    inference_seconds = 0.0
    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for images, masks, sample_ids, class_labels, manifest_fractions in loader:
            if not isinstance(images, Tensor) or not isinstance(masks, Tensor):
                raise SegmentationExperimentError("DataLoader yielded invalid experiment tensor types.")
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            validate_batch(images, masks, image_size)
            if is_training:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
            if not is_training:
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                logits = model(images)
            if not is_training:
                torch.cuda.synchronize(device)
                inference_seconds += time.perf_counter() - started
            if tuple(logits.shape) != tuple(masks.shape):
                raise SegmentationExperimentError("Experiment model output does not match mask geometry.")
            require_finite(logits.float(), "experiment logits")
            loss = loss_value(logits, masks, loss_name=loss_name, focal_alpha=focal_alpha, focal_gamma=focal_gamma, bce=bce)
            if is_training:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            batch_size = int(images.shape[0])
            total_loss += float(loss.detach().item()) * batch_size
            total_samples += batch_size
            probabilities = torch.sigmoid(logits.detach().float())
            require_finite(probabilities, "experiment probabilities")
            try:
                batch_metrics = baseline.per_image_metrics(probabilities, masks.detach())
            except baseline.SegmentationTrainingError as exception:
                raise SegmentationExperimentError(str(exception)) from exception
            metric_rows.extend(batch_metrics)
            if collect_predictions:
                if inputs is None:
                    raise SegmentationExperimentError("Prediction collection requires approved experiment inputs.")
                records.extend(prediction_metric_records(probabilities, masks.detach(), sample_ids, class_labels, manifest_fractions, inputs))
    if total_samples == 0:
        raise SegmentationExperimentError("Experiment epoch received no samples.")
    try:
        summary = baseline.summarize_metrics(metric_rows)
    except baseline.SegmentationTrainingError as exception:
        raise SegmentationExperimentError(str(exception)) from exception
    output: JsonDict = {
        "loss": total_loss / total_samples,
        **summary,
        "validation_inference_seconds": inference_seconds if not is_training else None,
    }
    if not math.isfinite(float(output["loss"])):
        raise SegmentationExperimentError("Non-finite mean experiment loss encountered.")
    if collect_predictions:
        class_rows, advanced = summarize_class_metrics(records)
        output["class_rows"] = class_rows
        output.update(advanced)
    return output, records


def _evaluation_loader(
    validation_samples: Sequence[segmentation_eda.ActiveSample],
    inputs: ExperimentInputs,
    *,
    image_size: int,
    batch_size: int,
    num_workers: int,
) -> tuple[ExperimentSegmentationDataset, DataLoader[Any]]:
    dataset = ExperimentSegmentationDataset(
        validation_samples,
        inputs.baseline_inputs.pairs_dir,
        split="Validation",
        augment=False,
        seed=SEED + 1,
        image_size=image_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        generator=torch.Generator().manual_seed(SEED + 1),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
    )
    return dataset, loader


def _resize_logits_to_common(logits: Tensor, common_resolution: int) -> Tensor:
    target_size = (common_resolution, common_resolution)
    logits_float = logits.float()
    if tuple(logits_float.shape[-2:]) == target_size:
        return logits_float
    return functional.interpolate(logits_float, size=target_size, mode="bilinear", align_corners=False)


def common_resolution_validation(
    model: nn.Module,
    validation_samples: Sequence[segmentation_eda.ActiveSample],
    inputs: ExperimentInputs,
    device: torch.device,
    *,
    batch_size: int,
    num_workers: int,
    loss_name: str,
    focal_alpha: float,
    focal_gamma: float,
) -> tuple[JsonDict, list[baseline.PredictionRecord], list[JsonDict], list[JsonDict]]:
    """Run native inference, then score bilinearly resized logits at common resolution."""
    if device.type != "cuda":
        raise SegmentationExperimentError("Common-resolution evaluation requires the CUDA mixed-precision execution path.")
    native_dataset, native_loader = _evaluation_loader(
        validation_samples,
        inputs,
        image_size=inputs.image_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    common_target_dataset, common_target_loader = _evaluation_loader(
        validation_samples,
        inputs,
        image_size=inputs.common_evaluation_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    expected_ids = tuple(sample.sample_id for sample in validation_samples)
    if tuple(sample.sample_id for sample in native_dataset.samples) != expected_ids or tuple(sample.sample_id for sample in common_target_dataset.samples) != expected_ids:
        raise SegmentationExperimentError("Common-resolution evaluation datasets do not preserve the approved Validation sample order.")

    model.eval()
    bce = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_samples = 0
    metric_rows: list[JsonDict] = []
    records: list[baseline.PredictionRecord] = []
    native_seen: list[str] = []
    common_seen: list[str] = []
    inference_seconds = 0.0
    with torch.no_grad():
        for native_batch, common_target_batch in zip(native_loader, common_target_loader):
            native_images, native_masks, native_ids, native_labels, native_fractions = native_batch
            _, common_masks, common_ids, common_labels, _ = common_target_batch
            native_id_tuple = tuple(str(value) for value in native_ids)
            common_id_tuple = tuple(str(value) for value in common_ids)
            if native_id_tuple != common_id_tuple:
                raise SegmentationExperimentError("Native and common-resolution evaluation batches have different sample IDs or order.")
            if tuple(str(value) for value in native_labels) != tuple(str(value) for value in common_labels):
                raise SegmentationExperimentError("Native and common-resolution evaluation batches have different class-label order.")
            native_seen.extend(native_id_tuple)
            common_seen.extend(common_id_tuple)

            native_images = native_images.to(device, non_blocking=True)
            native_masks = native_masks.to(device, non_blocking=True)
            common_masks = common_masks.to(device, non_blocking=True)
            validate_batch(native_images, native_masks, inputs.image_size)
            if common_masks.ndim != 4 or common_masks.shape[1] != 1 or tuple(common_masks.shape[2:]) != (inputs.common_evaluation_size, inputs.common_evaluation_size):
                raise SegmentationExperimentError("Common-resolution target masks have an invalid geometry.")
            require_finite(common_masks, "common-resolution target mask batch")
            if torch.any((common_masks != 0) & (common_masks != 1)).item():
                raise SegmentationExperimentError("Common-resolution target masks are not binary.")

            torch.cuda.synchronize(device)
            started = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                logits = model(native_images)
            torch.cuda.synchronize(device)
            inference_seconds += time.perf_counter() - started
            if tuple(logits.shape) != tuple(native_masks.shape):
                raise SegmentationExperimentError("Native model output does not match native mask geometry.")
            require_finite(logits.float(), "native experiment logits")
            common_logits = _resize_logits_to_common(logits, inputs.common_evaluation_size)
            if tuple(common_logits.shape) != tuple(common_masks.shape):
                raise SegmentationExperimentError("Common-resolution logits do not match common target geometry.")
            require_finite(common_logits, "common-resolution logits")
            loss = loss_value(common_logits, common_masks, loss_name=loss_name, focal_alpha=focal_alpha, focal_gamma=focal_gamma, bce=bce)
            batch_size_actual = int(native_images.shape[0])
            total_loss += float(loss.detach().item()) * batch_size_actual
            total_samples += batch_size_actual
            probabilities = torch.sigmoid(common_logits.detach().float())
            require_finite(probabilities, "common-resolution probabilities")
            try:
                metric_rows.extend(baseline.per_image_metrics(probabilities, common_masks.detach()))
                records.extend(prediction_metric_records(probabilities, common_masks.detach(), native_ids, native_labels, native_fractions, inputs))
            except baseline.SegmentationTrainingError as exception:
                raise SegmentationExperimentError(str(exception)) from exception

    if len(native_dataset) != len(common_target_dataset) or total_samples != len(validation_samples) or tuple(native_seen) != expected_ids or tuple(common_seen) != expected_ids:
        raise SegmentationExperimentError("Common-resolution evaluation did not cover the approved Validation sample IDs in order.")
    if not metric_rows or len(metric_rows) != len(validation_samples) or len(records) != len(validation_samples):
        raise SegmentationExperimentError("Common-resolution evaluation produced an unexpected Validation sample count.")
    try:
        summary = baseline.summarize_metrics(metric_rows)
    except baseline.SegmentationTrainingError as exception:
        raise SegmentationExperimentError(str(exception)) from exception
    summary["loss"] = total_loss / total_samples
    summary["validation_inference_seconds"] = inference_seconds
    class_rows, advanced = summarize_class_metrics(records)
    summary.update(advanced)
    size_rows = baseline.grouped_metrics(records, "size_bin", SIZE_BINS)
    return summary, records, class_rows, size_rows


def checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    *,
    args: argparse.Namespace,
    experiment: ExperimentDefinition,
    inputs: ExperimentInputs,
    parameters: Mapping[str, int],
    epoch: int,
    best_epoch: int,
    best_validation_dice: float,
    epoch_metrics: Mapping[str, Any],
) -> JsonDict:
    return {
        "schema_version": "1.0",
        "experiment_id": experiment.identifier,
        "model_name": args.model,
        "architecture": {
            "input_channels": 1,
            "output_channels": 1,
            "image_size": args.image_size,
            "unet_encoder_channels": list(baseline.ENCODER_CHANNELS),
            "unet_bottleneck_channels": baseline.BOTTLENECK_CHANNELS,
            "pretrained_encoder": bool(args.pretrained_encoder),
            "resnet34_grayscale_policy": "repeat grayscale channel three times then ImageNet normalize inside model" if args.model == "resnet34_unet" else None,
        },
        "manifest": dict(inputs.baseline_inputs.manifest_fingerprints),
        "split_counts": dict(inputs.baseline_inputs.split_counts),
        "seed": args.seed,
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_validation_mean_dice": best_validation_dice,
        "epoch_metrics": dict(epoch_metrics),
        "parameter_counts": dict(parameters),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "grad_scaler_state_dict": scaler.state_dict(),
    }



def training_config(
    args: argparse.Namespace,
    experiment: ExperimentDefinition,
    inputs: ExperimentInputs,
    device: torch.device,
    parameters: Mapping[str, int],
    train_count: int,
    validation_count: int,
    sampling_record: Mapping[str, Any],
) -> JsonDict:
    device_info = baseline.device_metadata(device)
    return {
        "schema_version": "1.0",
        "created_at_utc": utc_now(),
        "experiment": {"id": experiment.identifier, "description": experiment.description},
        "seed": args.seed,
        "device": device_info,
        "model": {
            "name": args.model,
            "input_channels": 1,
            "output_channels": 1,
            "input_resolution": [args.image_size, args.image_size],
            "parameter_counts": dict(parameters),
            "pretrained_encoder": bool(args.pretrained_encoder),
            "pretrained_encoder_source": "torchvision.models.ResNet34_Weights.IMAGENET1K_V1" if args.model == "resnet34_unet" else None,
            "grayscale_encoder_compatibility": "repeat grayscale to 3 channels then ImageNet mean/std normalize internally" if args.model == "resnet34_unet" else "native 1-channel model",
        },
        "data": {
            "manifest_directory": segmentation_eda.project_relative(inputs.baseline_inputs.manifest_dir),
            "pairs_directory": segmentation_eda.project_relative(inputs.baseline_inputs.pairs_dir),
            "manifest_fingerprints": dict(inputs.baseline_inputs.manifest_fingerprints),
            "manifest_split_counts": dict(inputs.baseline_inputs.split_counts),
            "loaded_train_samples": train_count,
            "loaded_validation_samples": validation_count,
            "test_images_masks_loaded": False,
            "excluded_images_masks_loaded": False,
            "image_mode": "grayscale",
            "image_normalization": "[0,1]; ResNet34 variant additionally repeats to RGB and applies ImageNet mean/std inside encoder",
            "image_resize": {"size": [args.image_size, args.image_size], "interpolation": "bilinear"},
            "mask_resize": {"size": [args.image_size, args.image_size], "interpolation": "nearest_neighbor"},
            "mask_binarization": "mask > 0",
            "train_augmentation": "Phase 11.5 conservative shared horizontal flip + affine transform",
            "validation_augmentation": "none",
            "small_tumor_resize_disappearance": "error",
            "size_bin_definition": dict(inputs.baseline_inputs.size_bin_metadata),
            "common_evaluation_resolution": inputs.common_evaluation_size,
        },
        "training": {
            "smoke_test": bool(args.smoke_test),
            "epochs_requested": args.epochs,
            "epochs_maximum": MAX_EPOCHS,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": WEIGHT_DECAY,
            "optimizer": "AdamW",
            "sampling": dict(sampling_record),
            "loss": {
                "name": args.loss,
                "bce_with_logits_weight": 1.0 if args.loss == "bce_dice" else 0.0,
                "focal_weight": 1.0 if args.loss == "focal_dice" else 0.0,
                "soft_dice_weight": 1.0,
                "focal_gamma": args.focal_gamma if args.loss == "focal_dice" else None,
                "focal_alpha": args.focal_alpha if args.loss == "focal_dice" else None,
                "focal_alpha_meaning": "positive target multiplier alpha; negative target multiplier 1-alpha" if args.loss == "focal_dice" else None,
            },
            "early_stopping": {"monitor": "validation_mean_per_image_dice", "mode": "max", "patience": EARLY_STOPPING_PATIENCE},
            "prediction_threshold": PREDICTION_THRESHOLD,
            "num_workers": args.num_workers,
            "mixed_precision": "cuda_fp16_autocast_with_grad_scaler",
            "test_inference_or_evaluation_performed": False,
        },
        "comparison": {
            "baseline_reference_directory": segmentation_eda.project_relative(args.baseline_dir),
            "native_evaluation_resolution": args.image_size,
            "common_evaluation_resolution": inputs.common_evaluation_size,
            "rule": "Use common-resolution metrics for comparisons when native resolutions differ.",
        },
    }


def load_baseline_reference(path: Path) -> tuple[JsonDict, list[JsonDict]]:
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise SegmentationExperimentError(f"Baseline reference directory is missing or unsafe: {root}")
    summary_path = root / "training_summary.json"
    class_path = root / "classwise_metrics.csv"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exception:
        raise SegmentationExperimentError(f"Could not read baseline training_summary.json: {exception}") from exception
    if not isinstance(summary, Mapping) or summary.get("test_evaluation", {}).get("performed") is not False:
        raise SegmentationExperimentError("Baseline reference is not a Train/Validation-only segmentation result.")
    try:
        with class_path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != list(CLASSWISE_FIELDS):
                raise SegmentationExperimentError("Baseline classwise_metrics.csv schema is incompatible.")
            rows = list(reader)
    except (OSError, csv.Error) as exception:
        raise SegmentationExperimentError(f"Could not read baseline classwise_metrics.csv: {exception}") from exception
    if {row["class_label"] for row in rows} != set(CLASS_NAMES):
        raise SegmentationExperimentError("Baseline classwise metrics do not cover approved segmentation classes.")
    return dict(summary), [dict(row) for row in rows]


def comparison_rows(common_class_rows: Sequence[Mapping[str, Any]], baseline_class_rows: Sequence[Mapping[str, Any]], common_resolution: int) -> tuple[list[JsonDict], JsonDict]:
    baseline_by_class = {str(row["class_label"]): row for row in baseline_class_rows}
    rows: list[JsonDict] = []
    baseline_dice: list[float] = []
    experiment_dice: list[float] = []
    for class_name in CLASS_NAMES:
        current = next(row for row in common_class_rows if row["class_label"] == class_name)
        reference = baseline_by_class[class_name]
        baseline_value = float(reference["mean_dice"])
        experiment_value = float(current["mean_dice"])
        baseline_dice.append(baseline_value)
        experiment_dice.append(experiment_value)
        rows.append({
            "class_label": class_name,
            "baseline_mean_dice_256": baseline_value,
            "experiment_mean_dice_common_resolution": experiment_value,
            "dice_delta_vs_baseline": experiment_value - baseline_value,
            "evaluation_image_size": common_resolution,
        })
    return rows, {
        "baseline_class_dice_gap": float(max(baseline_dice) - min(baseline_dice)),
        "experiment_class_dice_gap_common_resolution": float(max(experiment_dice) - min(experiment_dice)),
        "class_dice_gap_delta_vs_baseline": float((max(experiment_dice) - min(experiment_dice)) - (max(baseline_dice) - min(baseline_dice))),
    }


def save_stat_figure(figure: Any, figures_dir: Path, stem: str) -> list[str]:
    return baseline.save_stat_figure(figure, figures_dir, stem)


def plot_advanced_curves(history: Sequence[Mapping[str, Any]], figures_dir: Path) -> list[str]:
    paths: list[str] = []
    epochs = [int(row["epoch"]) for row in history]
    for field, title, color, stem in (
        ("validation_class_macro_dice", "Validation Class Macro Dice", "#7c3aed", "validation_class_macro_dice_curve"),
        ("validation_worst_class_dice", "Validation Worst-class Dice", "#b42318", "validation_worst_class_dice_curve"),
        ("validation_glioma_dice", "Validation Glioma Dice", CLASS_COLORS["glioma_tumor"], "validation_glioma_dice_curve"),
    ):
        figure, axis = plt.subplots(figsize=(8.5, 4.8))
        axis.plot(epochs, [float(row[field]) for row in history], marker="o", color=color)
        axis.set_ylim(0, 1)
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Dice")
        axis.grid(alpha=0.3)
        paths.extend(save_stat_figure(figure, figures_dir, stem))
    return paths


def plot_baseline_comparison(rows: Sequence[Mapping[str, Any]], gap: Mapping[str, Any], figures_dir: Path) -> list[str]:
    labels = [str(row["class_label"]).replace("_tumor", "") for row in rows]
    position = np.arange(len(rows))
    paths: list[str] = []
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(position - 0.18, [float(row["baseline_mean_dice_256"]) for row in rows], width=0.36, label="Baseline U-Net (256)", color="#64748b")
    axis.bar(position + 0.18, [float(row["experiment_mean_dice_common_resolution"]) for row in rows], width=0.36, label="Experiment common resolution", color="#0f766e")
    axis.set_xticks(position, labels)
    axis.set_ylim(0, 1)
    axis.set_title("Class-wise Dice Comparison Against Baseline · Common Resolution")
    axis.set_xlabel("Tumor class")
    axis.set_ylabel("Mean per-image Dice")
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    paths.extend(save_stat_figure(figure, figures_dir, "classwise_dice_vs_baseline"))
    figure, axis = plt.subplots(figsize=(6.5, 4.8))
    labels = ["Baseline", "Experiment"]
    values = [float(gap["baseline_class_dice_gap"]), float(gap["experiment_class_dice_gap_common_resolution"])]
    bars = axis.bar(labels, values, color=["#64748b", "#ea580c"])
    axis.set_title("Class Dice Gap Comparison · Common Resolution")
    axis.set_xlabel("Model")
    axis.set_ylabel("Max class Dice − Min class Dice")
    axis.bar_label(bars, fmt="%.4f", padding=3)
    axis.grid(axis="y", alpha=0.3)
    paths.extend(save_stat_figure(figure, figures_dir, "class_dice_gap_vs_baseline"))
    return paths



def prediction_visual_data(
    model: nn.Module,
    sample: segmentation_eda.ActiveSample,
    inputs: ExperimentInputs,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dataset = ExperimentSegmentationDataset((sample,), inputs.baseline_inputs.pairs_dir, split="Validation", augment=False, seed=SEED + 1, image_size=inputs.image_size)
    image, mask, _, _, _ = dataset[0]
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
        probabilities = torch.sigmoid(model(image.unsqueeze(0).to(device)).float())[0, 0]
    prediction = (probabilities >= PREDICTION_THRESHOLD).detach().cpu().numpy().astype(bool)
    image_array = (image[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    target = mask[0].detach().cpu().numpy() >= 0.5
    return image_array, target, prediction


def save_prediction_gallery(
    model: nn.Module,
    selected: Sequence[baseline.PredictionRecord],
    inputs: ExperimentInputs,
    device: torch.device,
    figures_dir: Path,
    stem: str,
    title: str,
) -> str:
    columns = 5
    rows = max(1, len(selected))
    figure, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.0 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for row_index, record in enumerate(selected):
        sample = inputs.sample_by_id.get(record.sample_id)
        if sample is None:
            raise SegmentationExperimentError("Prediction gallery selection is outside the selected Validation set.")
        image, target, prediction = prediction_visual_data(model, sample, inputs, device)
        panels = (
            (image, "MRI", "gray"),
            (target, "Ground Truth", "Greens"),
            (prediction, "Prediction", "Oranges"),
            (baseline._mask_overlay(image, target, prediction), "GT / Prediction Overlay", None),
            (baseline._error_map(target, prediction), f"Error Map\nDice {record.dice:.3f}", None),
        )
        for axis, (panel, label, cmap) in zip(axes[row_index], panels):
            if cmap:
                axis.imshow(panel, cmap=cmap, vmin=0, vmax=1 if cmap != "gray" else 255)
            else:
                axis.imshow(panel)
            axis.set_title(label, fontsize=8)
            axis.axis("off")
        axes[row_index, 0].set_ylabel(sample.class_label.replace("_tumor", ""), fontsize=8)
    figure.suptitle(title, fontsize=14, fontweight="semibold")
    path = figures_dir / f"{stem}.png"
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="#ffffff")
    plt.close(figure)
    return f"figures/{path.name}"


def data_uri_png(path: Path) -> str:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file() or candidate.suffix.casefold() != ".png":
        raise SegmentationExperimentError(f"Standalone report asset is missing or unsafe: {candidate}")
    return "data:image/png;base64," + base64.b64encode(candidate.read_bytes()).decode("ascii")


def render_standalone_report(summary: Mapping[str, Any], output_dir: Path, figure_paths: Sequence[str]) -> str:
    figure_html = []
    for reference in figure_paths:
        if not reference.endswith(".png"):
            continue
        source = output_dir / reference
        figure_html.append(
            f"<figure><img src=\"{data_uri_png(source)}\" alt=\"Segmentation experiment figure\"><figcaption>{html.escape(Path(reference).stem.replace('_', ' ').title())}</figcaption></figure>"
        )
    payload = json.dumps(summary, ensure_ascii=False, indent=2).replace("</", "<\\/")
    return f"""<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>NeuroScope-AI · Advanced Segmentation Experiment</title>
<style>
:root {{ --navy:#071b35; --teal:#0f766e; --blue:#2563eb; --violet:#7c3aed; --amber:#ea580c; --bg:#f5f8fc; --panel:#fff; --line:#d9e3ed; --muted:#64748b; }}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:#17263d;font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif}}header{{padding:32px max(24px,calc((100vw - 1500px)/2));color:#fff;background:linear-gradient(120deg,#071b35,#123a5e 60%,#0f766e);border-bottom:4px solid #30b4ac}}h1{{margin:0}}header p{{max-width:1050px;color:#dce9f3}}main{{max-width:1500px;margin:auto;padding:25px}}.notice,.panel{{background:var(--panel);border:1px solid var(--line);border-radius:14px;box-shadow:0 4px 18px rgba(8,35,63,.06)}}.notice{{padding:14px 16px;border-left:5px solid var(--amber);color:#6f4208}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:20px 0}}.metric{{padding:14px;background:#fff;border:1px solid var(--line);border-radius:12px}}.metric strong{{display:block;font-size:24px;color:var(--navy)}}.metric span{{color:var(--muted);font-size:12px}}.panel{{padding:17px;margin:20px 0}}h2{{margin:0 0 9px;color:var(--navy)}}.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px}}figure{{margin:0;padding:10px;border:1px solid var(--line);border-radius:12px;background:#fff}}figure img{{display:block;width:100%;height:auto;border-radius:8px}}figcaption{{margin:8px 3px 2px;color:#40546a;font-weight:650}}pre{{max-height:320px;overflow:auto;padding:12px;border:1px solid var(--line);border-radius:10px;background:#f8fafc;font-size:12px}}</style></head>
<body><header><h1>NeuroScope-AI · Advanced Segmentation Experiment</h1><p>Standalone Train/Validation-only research report. Embedded PNG assets require no external CDN or relative image paths.</p></header><main><section class=\"notice\"><strong>Comparison boundary.</strong> Baseline comparisons use common-resolution metrics. Native metrics from different input resolutions are not directly mixed.</section><section class=\"metrics\"><article class=\"metric\"><strong>{summary['best_validation']['mean_dice']:.4f}</strong><span>Best Validation mean Dice · native resolution</span></article><article class=\"metric\"><strong>{summary['best_validation']['class_macro_dice']:.4f}</strong><span>Validation class macro Dice</span></article><article class=\"metric\"><strong>{summary['best_validation']['worst_class_dice']:.4f}</strong><span>Validation worst-class Dice</span></article><article class=\"metric\"><strong>{summary['best_validation']['glioma_dice']:.4f}</strong><span>Validation Glioma Dice</span></article></section><section class=\"panel\"><h2>Figures</h2><div class=\"gallery\">{''.join(figure_html)}</div></section><section class=\"panel\"><h2>Run Summary</h2><pre>{html.escape(payload)}</pre></section></main></body></html>"""



def validate_cli_arguments(args: argparse.Namespace) -> None:
    if args.model not in {"unet", "attention_unet", "resnet34_unet"}:
        raise SegmentationExperimentError("--model must be unet, attention_unet, or resnet34_unet.")
    if args.sampling not in {"uniform", "class_balanced"}:
        raise SegmentationExperimentError("--sampling must be uniform or class_balanced.")
    if args.loss not in {"bce_dice", "focal_dice"}:
        raise SegmentationExperimentError("--loss must be bce_dice or focal_dice.")
    if args.image_size not in {256, 512}:
        raise SegmentationExperimentError("--image-size must be 256 or 512.")
    if not 1 <= args.epochs <= MAX_EPOCHS:
        raise SegmentationExperimentError(f"--epochs must be between 1 and {MAX_EPOCHS}.")
    if args.batch_size < 1 or args.num_workers < 0:
        raise SegmentationExperimentError("--batch-size must be positive and --num-workers must be nonnegative.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise SegmentationExperimentError("--learning-rate must be a positive finite value.")
    if not math.isfinite(args.focal_alpha) or not 0 <= args.focal_alpha <= 1:
        raise SegmentationExperimentError("--focal-alpha must be within [0,1].")
    if not math.isfinite(args.focal_gamma) or args.focal_gamma < 0:
        raise SegmentationExperimentError("--focal-gamma must be nonnegative and finite.")
    if args.smoke_test and args.epochs != 1:
        raise SegmentationExperimentError("--smoke-test requires --epochs 1.")
    if args.smoke_train_samples < 1 or args.smoke_validation_samples < 1:
        raise SegmentationExperimentError("Smoke sample counts must be positive.")
    if args.model == "resnet34_unet" and not args.pretrained_encoder:
        raise SegmentationExperimentError("ResNet34 U-Net requires --pretrained-encoder; random fallback is forbidden.")


def experiment_definition(args: argparse.Namespace) -> ExperimentDefinition:
    known = EXPERIMENTS.get(args.experiment_id)
    if known is not None:
        expected = (known.model, known.sampling, known.loss, known.image_size)
        actual = (args.model, args.sampling, args.loss, args.image_size)
        if actual != expected:
            raise SegmentationExperimentError(
                f"{args.experiment_id} must preserve its declared primary-change configuration: expected={expected}, provided={actual}."
            )
        return known
    return ExperimentDefinition(args.experiment_id, "custom controlled segmentation experiment", args.model, args.sampling, args.loss, args.image_size)


def train(args: argparse.Namespace) -> Path:
    validate_cli_arguments(args)
    experiment = experiment_definition(args)
    final_dataset.ensure_sagemaker_runtime()
    inputs = validate_inputs(args.manifest_dir, args.pairs_dir, args.image_size)
    if args.smoke_test and Path(args.output_dir).resolve() == DEFAULT_BASELINE_DIR.resolve():
        raise SegmentationExperimentError("Smoke experiment must not target the Phase 11.5 baseline output directory.")
    output_dir = resolve_new_output_dir(args.output_dir)
    device = require_cuda()
    set_seed(args.seed)
    train_loader, validation_loader, selected_train, selected_validation, sampling_record = build_data_loaders(
        inputs, args.batch_size, args.num_workers, sampling=args.sampling, smoke_test=args.smoke_test,
        smoke_train_samples=args.smoke_train_samples, smoke_validation_samples=args.smoke_validation_samples, seed=args.seed,
    )
    model = build_model(args.model, device, pretrained_encoder=args.pretrained_encoder)
    parameters = baseline.parameter_counts(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    config = training_config(args, experiment, inputs, device, parameters, len(selected_train), len(selected_validation), sampling_record)
    baseline_summary, baseline_class_rows = load_baseline_reference(args.baseline_dir)

    create_output_dir(output_dir)
    write_json(output_dir / "training_config.json", config)
    history: list[JsonDict] = []
    best_dice = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False

    for epoch in range(1, args.epochs + 1):
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        train_metrics, _ = run_epoch(model, train_loader, device, image_size=args.image_size, loss_name=args.loss, focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma, optimizer=optimizer, scaler=scaler)
        validation_metrics, validation_epoch_records = run_epoch(model, validation_loader, device, image_size=args.image_size, loss_name=args.loss, focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma, inputs=inputs, collect_predictions=True)
        class_rows, advanced = summarize_class_metrics(validation_epoch_records)
        torch.cuda.synchronize(device)
        duration = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) / (1024**2)
        row: JsonDict = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "validation_loss": validation_metrics["loss"],
            "validation_mean_dice": validation_metrics["mean_dice"],
            "validation_mean_iou": validation_metrics["mean_iou"],
            "validation_mean_precision": validation_metrics["mean_precision"],
            "validation_mean_recall": validation_metrics["mean_recall"],
            "validation_mean_specificity": validation_metrics["mean_specificity"],
            "validation_mean_pixel_accuracy": validation_metrics["mean_pixel_accuracy"],
            "validation_empty_prediction_rate": validation_metrics["empty_prediction_rate"],
            "validation_class_macro_dice": advanced["class_macro_dice"],
            "validation_class_macro_iou": advanced["class_macro_iou"],
            "validation_worst_class_dice": advanced["worst_class_dice"],
            "validation_class_dice_gap": advanced["class_dice_gap"],
            "validation_glioma_dice": advanced["glioma_dice"],
            "validation_inference_seconds": validation_metrics["validation_inference_seconds"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "epoch_duration_seconds": duration,
            "peak_gpu_memory_mb": peak,
        }
        history.append(row)
        improved = float(validation_metrics["mean_dice"]) > best_dice
        if improved:
            best_dice = float(validation_metrics["mean_dice"])
            best_epoch = epoch
            epochs_without_improvement = 0
            atomic_torch_save(checkpoint_payload(model, optimizer, scaler, args=args, experiment=experiment, inputs=inputs, parameters=parameters, epoch=epoch, best_epoch=best_epoch, best_validation_dice=best_dice, epoch_metrics=row), output_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1
        atomic_torch_save(checkpoint_payload(model, optimizer, scaler, args=args, experiment=experiment, inputs=inputs, parameters=parameters, epoch=epoch, best_epoch=best_epoch, best_validation_dice=best_dice, epoch_metrics=row), output_dir / "last_model.pt")
        write_csv(output_dir / "history.csv", HISTORY_FIELDS, history)
        LOGGER.info("[%s] epoch %d/%d | loss %.4f / %.4f | dice %.4f | macro %.4f | glioma %.4f | %.1fs | peak %.1f MiB", experiment.identifier, epoch, args.epochs, train_metrics["loss"], validation_metrics["loss"], validation_metrics["mean_dice"], advanced["class_macro_dice"], advanced["glioma_dice"], duration, peak)
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            stopped_early = True
            LOGGER.info("[%s] early stopping after %d non-improving Validation Dice epochs.", experiment.identifier, EARLY_STOPPING_PATIENCE)
            break

    try:
        checkpoint = torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True)
    except (OSError, RuntimeError, ValueError) as exception:
        raise SegmentationExperimentError(f"Could not reload best_model.pt: {exception}") from exception
    if not isinstance(checkpoint, Mapping) or "model_state_dict" not in checkpoint:
        raise SegmentationExperimentError("best_model.pt is missing model_state_dict.")
    try:
        incompatible = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except RuntimeError as exception:
        raise SegmentationExperimentError(f"Strict best checkpoint reload failed: {exception}") from exception
    if list(getattr(incompatible, "missing_keys", ())) or list(getattr(incompatible, "unexpected_keys", ())):
        raise SegmentationExperimentError("Strict best checkpoint reload reported unexpected keys.")

    native_metrics, records = run_epoch(model, validation_loader, device, image_size=args.image_size, loss_name=args.loss, focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma, inputs=inputs, collect_predictions=True)
    native_class_rows, native_advanced = summarize_class_metrics(records)
    native_size_rows = baseline.grouped_metrics(records, "size_bin", SIZE_BINS)
    common_metrics, common_records, common_class_rows, common_size_rows = common_resolution_validation(model, selected_validation, inputs, device, batch_size=args.batch_size, num_workers=args.num_workers, loss_name=args.loss, focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma)
    baseline_comparison, gap_comparison = comparison_rows(common_class_rows, baseline_class_rows, inputs.common_evaluation_size)

    write_csv(output_dir / "validation_predictions.csv", PREDICTION_FIELDS, baseline.prediction_rows(records))
    write_csv(output_dir / "classwise_metrics.csv", CLASSWISE_FIELDS, native_class_rows)
    write_csv(output_dir / "sizewise_metrics.csv", SIZEWISE_FIELDS, native_size_rows)
    write_csv(output_dir / "common_resolution_classwise_metrics.csv", COMMON_CLASSWISE_FIELDS, [{**row, "evaluation_image_size": inputs.common_evaluation_size, "evaluation_scope": "Validation_only_common_resolution"} for row in common_class_rows])
    write_csv(output_dir / "common_resolution_sizewise_metrics.csv", SIZEWISE_FIELDS, common_size_rows)
    write_csv(output_dir / "baseline_comparison.csv", BASELINE_COMPARISON_FIELDS, baseline_comparison)
    write_json(output_dir / "common_resolution_validation_metrics.json", {"image_size": inputs.common_evaluation_size, "metrics": common_metrics, "class_rows": common_class_rows, "size_rows": common_size_rows})

    figures_dir = output_dir / "figures"
    figure_paths = baseline.make_training_figures(history, figures_dir)
    figure_paths.extend(baseline.plot_validation_metric_summaries(native_class_rows, native_size_rows, records, figures_dir))
    figure_paths.extend(plot_advanced_curves(history, figures_dir))
    figure_paths.extend(plot_baseline_comparison(baseline_comparison, gap_comparison, figures_dir))
    ordered = sorted(records, key=lambda item: (item.dice, item.sample_id))
    rng = random.Random(args.seed)
    random_records = [ordered[index] for index in sorted(rng.sample(range(len(ordered)), min(GALLERY_SIZE, len(ordered))))]
    best_records = list(reversed(ordered[-min(GALLERY_SIZE, len(ordered)):]))
    worst_records = ordered[:min(GALLERY_SIZE, len(ordered))]
    figure_paths.append(save_prediction_gallery(model, best_records, inputs, device, figures_dir, "validation_best_prediction_gallery", "Best Validation Prediction Gallery"))
    figure_paths.append(save_prediction_gallery(model, worst_records, inputs, device, figures_dir, "validation_worst_prediction_gallery", "Worst Validation Prediction Gallery"))
    figure_paths.append(save_prediction_gallery(model, random_records, inputs, device, figures_dir, "validation_random_prediction_gallery", "Random Validation Prediction Gallery"))
    figure_paths.append(save_prediction_gallery(model, worst_records, inputs, device, figures_dir, "validation_false_positive_false_negative_error_maps", "Validation False Positive / False Negative Error Maps"))

    summary: JsonDict = {
        "schema_version": "1.0",
        "report_version": "segmentation-experiment-v1",
        "status": "completed_train_validation_only",
        "completed_at_utc": utc_now(),
        "experiment": {"id": experiment.identifier, "description": experiment.description},
        "smoke_test": bool(args.smoke_test),
        "epochs_requested": args.epochs,
        "epochs_completed": len(history),
        "best_validation": {"epoch": best_epoch, **native_metrics, **native_advanced},
        "common_resolution_validation": {"image_size": inputs.common_evaluation_size, **common_metrics},
        "baseline_comparison": {"baseline_reference": segmentation_eda.project_relative(args.baseline_dir), "baseline_reference_best_validation": baseline_summary.get("best_validation", {}), **gap_comparison},
        "early_stopping": {"monitor": "validation_mean_per_image_dice", "patience": EARLY_STOPPING_PATIENCE, "stopped_early": stopped_early, "best_epoch": best_epoch, "best_validation_mean_dice": best_dice},
        "data": {"manifest_fingerprints": dict(inputs.baseline_inputs.manifest_fingerprints), "manifest_split_counts": dict(inputs.baseline_inputs.split_counts), "loaded_train_samples": len(selected_train), "loaded_validation_samples": len(selected_validation), "size_bin_definition": dict(inputs.baseline_inputs.size_bin_metadata)},
        "sampling": sampling_record,
        "test_evaluation": {"performed": False, "reason": "Test images and masks are outside Phase 11.6 experiment scope."},
        "empty_metric_policy": {
            "dice_iou_both_empty": 1.0,
            "dice_iou_one_sided_empty": 0.0,
            "precision_zero_prediction": "1 if ground truth empty else 0",
            "recall_zero_ground_truth": "1 if prediction empty else 0",
            "specificity_zero_negative_ground_truth": "1 if false positives are zero else 0",
        },
        "figures": figure_paths,
        "artifacts": ["best_model.pt", "last_model.pt", "training_config.json", "training_summary.json", "history.csv", "validation_predictions.csv", "classwise_metrics.csv", "sizewise_metrics.csv", "common_resolution_validation_metrics.json", "common_resolution_classwise_metrics.csv", "common_resolution_sizewise_metrics.csv", "baseline_comparison.csv", "figures/", "segmentation_experiment_report.html"],
    }
    write_json(output_dir / "training_summary.json", summary)
    write_text_atomic(output_dir / "segmentation_experiment_report.html", render_standalone_report(summary, output_dir, figure_paths))
    return output_dir



def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def default_output_dir(args: argparse.Namespace) -> Path:
    if args.smoke_test:
        return DEFAULT_SMOKE_OUTPUT_DIR
    safe_name = f"{args.experiment_id.lower()}_{args.model}_{args.sampling}_{args.loss}_{args.image_size}_v1"
    return TRAINING_DIR / safe_name


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one controlled Phase 11.6 advanced segmentation experiment without Test evaluation.")
    parser.add_argument("--experiment-id", choices=tuple(EXPERIMENTS) + ("custom",), default="custom")
    parser.add_argument("--model", choices=("unet", "attention_unet", "resnet34_unet"), required=True)
    parser.add_argument("--sampling", choices=("uniform", "class_balanced"), default="uniform")
    parser.add_argument("--loss", choices=("bce_dice", "focal_dice"), default="bce_dice")
    parser.add_argument("--image-size", type=int, choices=(256, 512), default=256)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--pairs-dir", type=Path, default=DEFAULT_PAIRS_DIR)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--pretrained-encoder", action="store_true")
    parser.add_argument("--focal-alpha", type=float, default=FOCAL_ALPHA)
    parser.add_argument("--focal-gamma", type=float, default=FOCAL_GAMMA)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-train-samples", type=int, default=baseline.SMOKE_TRAIN_SAMPLES)
    parser.add_argument("--smoke-validation-samples", type=int, default=baseline.SMOKE_VALIDATION_SAMPLES)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    if args.output_dir is None:
        args.output_dir = default_output_dir(args)
    try:
        output = train(args)
    except (
        SegmentationExperimentError,
        baseline.SegmentationTrainingError,
        final_dataset.FinalDatasetError,
        segmentation_eda.SegmentationEdaError,
        OSError,
        ValueError,
        RuntimeError,
        csv.Error,
        json.JSONDecodeError,
    ) as exception:
        LOGGER.error("Segmentation experiment did not complete: %s", exception)
        return 2
    LOGGER.info("Segmentation experiment completed: %s", output)
    LOGGER.info("Test images and masks were not loaded or evaluated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
