#!/usr/bin/env python3
"""Train the Phase 11.5 Train/Validation-only segmentation U-Net baseline.

The active segmentation manifest is the sole split authority. This script builds
only Train and Validation datasets. Test and Excluded assets are never resolved,
opened, decoded, inferred, or evaluated.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import logging
import math
import os
import random
import shutil
import tempfile
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import Tensor, nn
from torch.nn import functional as functional
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, functional as transform_functional

import final_strategy_b_dataset as final_dataset
import generate_segmentation_eda as segmentation_eda


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
SEGMENTATION_REPORTS_DIR = REPORTS_DIR / "segmentation"
DEFAULT_MANIFEST_DIR = SEGMENTATION_REPORTS_DIR / "final_manifest_v1"
DEFAULT_PAIRS_DIR = PROJECT_ROOT / "data" / "processed" / "segmentation" / "pairs"
DEFAULT_OUTPUT_DIR = SEGMENTATION_REPORTS_DIR / "training" / "unet_baseline_v1"
DEFAULT_SMOKE_OUTPUT_DIR = SEGMENTATION_REPORTS_DIR / "training" / "unet_baseline_smoke_v1"

ACTIVE_MANIFEST_FILENAME = segmentation_eda.ACTIVE_MANIFEST_FILENAME
FINAL_MANIFEST_FILENAME = segmentation_eda.FINAL_MANIFEST_FILENAME
EXCLUSIONS_FILENAME = segmentation_eda.EXCLUSIONS_FILENAME
MANIFEST_SUMMARY_FILENAME = segmentation_eda.MANIFEST_SUMMARY_FILENAME

SEED = 20261125
IMAGE_SIZE = (256, 256)
ENCODER_CHANNELS = (32, 64, 128, 256)
BOTTLENECK_CHANNELS = 512
DEFAULT_BATCH_SIZE = 16
DEFAULT_LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10
PREDICTION_THRESHOLD = 0.5
DICE_EPSILON = 1e-7
MAX_IMAGE_PIXELS = segmentation_eda.MAX_IMAGE_PIXELS
FIGURE_DPI = 220
GALLERY_SIZE = 12
SMOKE_TRAIN_SAMPLES = 32
SMOKE_VALIDATION_SAMPLES = 16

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
    "learning_rate",
    "epoch_duration_seconds",
    "peak_gpu_memory_mb",
)
PREDICTION_FIELDS = (
    "sample_id",
    "class_label",
    "size_bin",
    "manifest_foreground_fraction",
    "ground_truth_foreground_pixels",
    "predicted_foreground_pixels",
    "ground_truth_foreground_fraction",
    "predicted_foreground_fraction",
    "dice",
    "iou",
    "precision",
    "recall",
    "specificity",
    "pixel_accuracy",
    "empty_prediction",
)
CLASSWISE_FIELDS = (
    "class_label",
    "sample_count",
    "mean_dice",
    "mean_iou",
    "mean_precision",
    "mean_recall",
    "mean_specificity",
    "mean_pixel_accuracy",
    "empty_prediction_rate",
)
SIZEWISE_FIELDS = (
    "size_bin",
    "sample_count",
    "mean_dice",
    "mean_iou",
    "mean_precision",
    "mean_recall",
    "mean_specificity",
    "mean_pixel_accuracy",
    "empty_prediction_rate",
)

CLASS_COLORS = segmentation_eda.CLASS_COLORS
LOGGER = logging.getLogger("neuroscope.train_segmentation_unet_baseline")
JsonDict = dict[str, Any]


class SegmentationTrainingError(RuntimeError):
    """Raised when the Phase 11.5 baseline cannot proceed safely."""


@dataclass(frozen=True)
class SegmentationInputs:
    """Approved active-manifest evidence needed by this Train/Validation run."""

    manifest_dir: Path
    pairs_dir: Path
    active_manifest_path: Path
    samples_by_split: Mapping[str, tuple[segmentation_eda.ActiveSample, ...]]
    manifest_fingerprints: Mapping[str, Any]
    split_counts: Mapping[str, int]
    size_bins: Mapping[str, tuple[float | None, float | None]]
    size_bin_metadata: Mapping[str, Any]


@dataclass(frozen=True)
class PredictionRecord:
    """One Validation-only sample-level metric record."""

    sample_id: str
    class_label: str
    size_bin: str
    manifest_foreground_fraction: float
    ground_truth_foreground_pixels: int
    predicted_foreground_pixels: int
    ground_truth_foreground_fraction: float
    predicted_foreground_fraction: float
    dice: float
    iou: float
    precision: float
    recall: float
    specificity: float
    pixel_accuracy: float
    empty_prediction: bool


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise SegmentationTrainingError("CUDA is required for the Phase 11.5 mixed-precision U-Net baseline.")
    return torch.device("cuda")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def require_finite(tensor: Tensor, label: str) -> None:
    if not torch.isfinite(tensor).all().item():
        raise SegmentationTrainingError(f"Non-finite {label} encountered.")


def file_fingerprint(path: Path, label: str) -> JsonDict:
    try:
        return segmentation_eda.file_fingerprint(path, label)
    except segmentation_eda.SegmentationEdaError as exception:
        raise SegmentationTrainingError(str(exception)) from exception


def resolve_new_output_dir(path: Path) -> Path:
    try:
        output = final_dataset.resolve_reports_artifact_path(path, must_exist=False, directory=True)
    except final_dataset.FinalDatasetError as exception:
        raise SegmentationTrainingError(str(exception)) from exception
    training_root = (SEGMENTATION_REPORTS_DIR / "training").resolve()
    if output.parent != training_root:
        raise SegmentationTrainingError("Segmentation training output must be a direct new child of reports/segmentation/training/.")
    if output.exists():
        raise SegmentationTrainingError(f"Refusing to overwrite an existing segmentation training directory: {output}")
    return output


def create_output_dir(output_dir: Path) -> None:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        output_dir.mkdir()
    except FileExistsError as exception:
        raise SegmentationTrainingError(f"Refusing to overwrite existing output directory: {output_dir}") from exception


def atomic_torch_save(payload: Mapping[str, Any], destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, destination)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    final_dataset.json_write(path, payload)


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    final_dataset.csv_write(path, fields, rows)



def validate_inputs(manifest_dir: Path, pairs_dir: Path) -> SegmentationInputs:
    """Parse the active manifest and admit only Train/Validation assets to loaders."""
    manifest_root = Path(manifest_dir)
    if manifest_root.is_symlink() or not manifest_root.is_dir():
        raise SegmentationTrainingError(f"Segmentation manifest directory is missing or unsafe: {manifest_root}")
    manifest_root = manifest_root.resolve()
    active_path = manifest_root / ACTIVE_MANIFEST_FILENAME
    try:
        samples = segmentation_eda.read_active_manifest(active_path)
    except segmentation_eda.SegmentationEdaError as exception:
        raise SegmentationTrainingError(str(exception)) from exception
    by_split: dict[str, list[segmentation_eda.ActiveSample]] = {split: [] for split in segmentation_eda.SPLIT_NAMES}
    for sample in samples:
        by_split[sample.split].append(sample)
    if not by_split["Train"] or not by_split["Validation"]:
        raise SegmentationTrainingError("Active manifest must contain non-empty Train and Validation segmentation samples.")
    # Test remains text-only manifest context. It is not passed to Dataset or
    # resolve_pair_asset, so no Test image or mask path is opened.
    train_dataframe = segmentation_eda.active_dataframe(by_split["Train"])
    bins, metadata = segmentation_eda.train_size_bins(train_dataframe)
    fingerprints = {
        "active_manifest": file_fingerprint(active_path, ACTIVE_MANIFEST_FILENAME),
        "final_manifest": file_fingerprint(manifest_root / FINAL_MANIFEST_FILENAME, FINAL_MANIFEST_FILENAME),
        "exclusions": file_fingerprint(manifest_root / EXCLUSIONS_FILENAME, EXCLUSIONS_FILENAME),
        "manifest_summary": file_fingerprint(manifest_root / MANIFEST_SUMMARY_FILENAME, MANIFEST_SUMMARY_FILENAME),
    }
    pairs = Path(pairs_dir)
    if pairs.is_symlink() or not pairs.is_dir():
        raise SegmentationTrainingError(f"Segmentation pairs directory is missing or unsafe: {pairs}")
    return SegmentationInputs(
        manifest_dir=manifest_root,
        pairs_dir=pairs.resolve(),
        active_manifest_path=active_path.resolve(),
        samples_by_split={split: tuple(sorted(items, key=lambda item: item.sample_id)) for split, items in by_split.items()},
        manifest_fingerprints=fingerprints,
        split_counts={split: len(items) for split, items in by_split.items()} | {"Excluded": 104},
        size_bins=bins,
        size_bin_metadata=metadata,
    )


def select_smoke_subset(
    samples: Sequence[segmentation_eda.ActiveSample],
    count: int,
    seed: int,
) -> tuple[segmentation_eda.ActiveSample, ...]:
    if count < 1:
        raise SegmentationTrainingError("Smoke subset count must be positive.")
    ordered = sorted(samples, key=lambda item: item.sample_id)
    if len(ordered) <= count:
        return tuple(ordered)
    rng = random.Random(seed)
    indexes = sorted(rng.sample(range(len(ordered)), count))
    return tuple(ordered[index] for index in indexes)


def _safe_open_pair(sample: segmentation_eda.ActiveSample, pairs_dir: Path) -> tuple[Image.Image, Image.Image]:
    try:
        image_path = segmentation_eda.resolve_pair_asset(pairs_dir, sample.image_path, "segmentation_image_path")
        mask_path = segmentation_eda.resolve_pair_asset(pairs_dir, sample.mask_path, "segmentation_mask_path")
    except segmentation_eda.SegmentationEdaError as exception:
        raise SegmentationTrainingError(str(exception)) from exception
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(image_path) as opened_image:
                if opened_image.width * opened_image.height > MAX_IMAGE_PIXELS:
                    raise ValueError("image_exceeds_pixel_limit")
                opened_image.load()
                image = ImageOps.exif_transpose(opened_image).convert("L").copy()
            with Image.open(mask_path) as opened_mask:
                if opened_mask.width * opened_mask.height > MAX_IMAGE_PIXELS:
                    raise ValueError("mask_exceeds_pixel_limit")
                opened_mask.load()
                mask = ImageOps.exif_transpose(opened_mask).convert("L").copy()
    except (UnidentifiedImageError, OSError, ValueError, Warning, Image.DecompressionBombError) as exception:
        raise SegmentationTrainingError(
            f"Could not decode segmentation pair for {sample.sample_id}: {exception.__class__.__name__}"
        ) from exception
    return image, mask


class SegmentationPairDataset(Dataset[tuple[Tensor, Tensor, str, str, float]]):
    """One approved Train or Validation segmentation dataset; never accepts Test samples."""

    def __init__(
        self,
        samples: Sequence[segmentation_eda.ActiveSample],
        pairs_dir: Path,
        *,
        split: str,
        augment: bool,
        seed: int,
    ) -> None:
        if split not in {"Train", "Validation"}:
            raise SegmentationTrainingError("Segmentation datasets may only use Train or Validation splits.")
        if any(sample.split != split for sample in samples):
            raise SegmentationTrainingError("Dataset samples do not match their approved split.")
        if augment and split != "Train":
            raise SegmentationTrainingError("Augmentation is permitted only for Train segmentation samples.")
        self.samples = tuple(samples)
        self.pairs_dir = pairs_dir
        self.split = split
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_pair(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        if not self.augment:
            return image, mask
        if random.random() < 0.25:
            image = transform_functional.hflip(image)
            mask = transform_functional.hflip(mask)
        angle = random.uniform(-7.0, 7.0)
        max_dx = int(round(0.03 * IMAGE_SIZE[1]))
        max_dy = int(round(0.03 * IMAGE_SIZE[0]))
        translate = (random.randint(-max_dx, max_dx), random.randint(-max_dy, max_dy))
        image = transform_functional.affine(
            image,
            angle=angle,
            translate=translate,
            scale=1.0,
            shear=(0.0, 0.0),
            interpolation=InterpolationMode.BILINEAR,
            fill=0,
        )
        mask = transform_functional.affine(
            mask,
            angle=angle,
            translate=translate,
            scale=1.0,
            shear=(0.0, 0.0),
            interpolation=InterpolationMode.NEAREST,
            fill=0,
        )
        return image, mask

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, str, str, float]:
        sample = self.samples[index]
        image, mask = _safe_open_pair(sample, self.pairs_dir)
        if mask.size != image.size:
            mask = mask.resize(image.size, resample=Image.Resampling.NEAREST)
        original_mask = np.asarray(mask, dtype=np.uint8) > 0
        original_foreground = int(original_mask.sum())
        if sample.foreground_pixels > 0 and original_foreground == 0:
            raise SegmentationTrainingError(
                f"Decoded mask is empty despite positive manifest foreground_pixels for {sample.sample_id}."
            )
        image = transform_functional.resize(image, IMAGE_SIZE, interpolation=InterpolationMode.BILINEAR, antialias=True)
        mask = transform_functional.resize(mask, IMAGE_SIZE, interpolation=InterpolationMode.NEAREST)
        image, mask = self._augment_pair(image, mask)
        image_tensor = transform_functional.to_tensor(image).float()  # grayscale values in [0, 1]
        mask_array = np.asarray(mask, dtype=np.uint8) > 0
        resized_foreground = int(mask_array.sum())
        if original_foreground > 0 and resized_foreground == 0:
            raise SegmentationTrainingError(
                f"Tumor mask disappeared during resize/augmentation for {sample.sample_id}; sample was not silently excluded."
            )
        mask_tensor = torch.from_numpy(mask_array.astype(np.float32, copy=False)).unsqueeze(0)
        if tuple(image_tensor.shape) != (1, IMAGE_SIZE[0], IMAGE_SIZE[1]) or tuple(mask_tensor.shape) != tuple(image_tensor.shape):
            raise SegmentationTrainingError(f"Invalid resized segmentation tensor shape for {sample.sample_id}.")
        require_finite(image_tensor, "segmentation image tensor")
        require_finite(mask_tensor, "segmentation mask tensor")
        if torch.any((mask_tensor != 0) & (mask_tensor != 1)).item():
            raise SegmentationTrainingError(f"Mask tensor is not binary for {sample.sample_id}.")
        return image_tensor, mask_tensor, sample.sample_id, sample.class_label, sample.foreground_fraction


def build_data_loaders(
    inputs: SegmentationInputs,
    batch_size: int,
    num_workers: int,
    *,
    smoke_test: bool,
    smoke_train_samples: int,
    smoke_validation_samples: int,
) -> tuple[DataLoader[Any], DataLoader[Any], tuple[segmentation_eda.ActiveSample, ...], tuple[segmentation_eda.ActiveSample, ...]]:
    train_samples = inputs.samples_by_split["Train"]
    validation_samples = inputs.samples_by_split["Validation"]
    if smoke_test:
        train_samples = select_smoke_subset(train_samples, smoke_train_samples, SEED)
        validation_samples = select_smoke_subset(validation_samples, smoke_validation_samples, SEED + 1)
    train_dataset = SegmentationPairDataset(train_samples, inputs.pairs_dir, split="Train", augment=True, seed=SEED)
    validation_dataset = SegmentationPairDataset(validation_samples, inputs.pairs_dir, split="Validation", augment=False, seed=SEED + 1)
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": seed_worker,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, generator=torch.Generator().manual_seed(SEED), **common)
    validation_loader = DataLoader(validation_dataset, shuffle=False, generator=torch.Generator().manual_seed(SEED + 1), **common)
    return train_loader, validation_loader, tuple(train_samples), tuple(validation_samples)



class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.layers(value)


class UNetBaseline(nn.Module):
    """Standard 2D grayscale U-Net with the approved encoder/bottleneck widths."""

    def __init__(self) -> None:
        super().__init__()
        self.enc1 = DoubleConv(1, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.enc4 = DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConv(256, 512)
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(64, 32)
        self.output = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, image: Tensor) -> Tensor:
        first = self.enc1(image)
        second = self.enc2(self.pool(first))
        third = self.enc3(self.pool(second))
        fourth = self.enc4(self.pool(third))
        center = self.bottleneck(self.pool(fourth))
        decoded4 = self.dec4(torch.cat((self.up4(center), fourth), dim=1))
        decoded3 = self.dec3(torch.cat((self.up3(decoded4), third), dim=1))
        decoded2 = self.dec2(torch.cat((self.up2(decoded3), second), dim=1))
        decoded1 = self.dec1(torch.cat((self.up1(decoded2), first), dim=1))
        return self.output(decoded1)


def soft_dice_loss(logits: Tensor, targets: Tensor) -> Tensor:
    probabilities = torch.sigmoid(logits.float())
    targets = targets.float()
    numerator = 2.0 * (probabilities * targets).sum(dim=(1, 2, 3)) + DICE_EPSILON
    denominator = probabilities.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + DICE_EPSILON
    return 1.0 - (numerator / denominator).mean()


def composite_loss(logits: Tensor, targets: Tensor, bce: nn.BCEWithLogitsLoss) -> Tensor:
    logits_fp32 = logits.float()
    value = bce(logits_fp32, targets.float()) + soft_dice_loss(logits_fp32, targets)
    require_finite(value, "segmentation composite loss")
    return value


def validate_batch(images: Tensor, masks: Tensor) -> None:
    if images.ndim != 4 or masks.ndim != 4 or images.shape != masks.shape:
        raise SegmentationTrainingError("Segmentation images and masks must be matching four-dimensional tensors.")
    if images.shape[1] != 1 or tuple(images.shape[2:]) != IMAGE_SIZE:
        raise SegmentationTrainingError("Segmentation inputs must be grayscale 256x256 tensors.")
    require_finite(images, "segmentation input batch")
    require_finite(masks, "segmentation target batch")
    if torch.any((masks != 0) & (masks != 1)).item():
        raise SegmentationTrainingError("Segmentation target batch contains non-binary mask values.")


def per_image_metrics(probabilities: Tensor, targets: Tensor) -> list[JsonDict]:
    """Compute per-image metrics with an explicit empty-mask policy.

    For Dice/IoU, both-empty masks score 1.0, while a one-sided empty mask scores
    0.0. Precision, recall, and specificity use the same both-empty=1.0 policy
    for their otherwise-zero denominator; this prevents undefined values while
    retaining false-positive and false-negative penalties.
    """
    predictions = probabilities >= PREDICTION_THRESHOLD
    targets_bool = targets >= 0.5
    values: list[JsonDict] = []
    for prediction, target in zip(predictions, targets_bool):
        pred = prediction.bool()
        truth = target.bool()
        tp = int(torch.count_nonzero(pred & truth).item())
        fp = int(torch.count_nonzero(pred & ~truth).item())
        fn = int(torch.count_nonzero(~pred & truth).item())
        tn = int(torch.count_nonzero(~pred & ~truth).item())
        predicted_count = tp + fp
        truth_count = tp + fn
        union = tp + fp + fn
        dice_denominator = 2 * tp + fp + fn
        if dice_denominator == 0:
            dice = 1.0
        else:
            dice = (2 * tp) / dice_denominator
        if union == 0:
            iou = 1.0
        else:
            iou = tp / union
        precision = tp / predicted_count if predicted_count else (1.0 if truth_count == 0 else 0.0)
        recall = tp / truth_count if truth_count else (1.0 if predicted_count == 0 else 0.0)
        negative_truth = tn + fp
        specificity = tn / negative_truth if negative_truth else (1.0 if fp == 0 else 0.0)
        total = tp + fp + fn + tn
        values.append(
            {
                "dice": float(dice),
                "iou": float(iou),
                "precision": float(precision),
                "recall": float(recall),
                "specificity": float(specificity),
                "pixel_accuracy": float((tp + tn) / total if total else 0.0),
                "empty_prediction": predicted_count == 0,
                "ground_truth_foreground_pixels": truth_count,
                "predicted_foreground_pixels": predicted_count,
                "ground_truth_foreground_fraction": truth_count / int(truth.numel()),
                "predicted_foreground_fraction": predicted_count / int(pred.numel()),
            }
        )
    return values


def summarize_metrics(rows: Sequence[Mapping[str, Any]]) -> JsonDict:
    if not rows:
        raise SegmentationTrainingError("Segmentation metric summary requires non-empty rows.")
    fields = ("dice", "iou", "precision", "recall", "specificity", "pixel_accuracy")
    result: JsonDict = {f"mean_{field}": float(np.mean([float(row[field]) for row in rows])) for field in fields}
    result["empty_prediction_rate"] = float(np.mean([bool(row["empty_prediction"]) for row in rows]))
    result["sample_count"] = len(rows)
    return result


def size_bin_for_sample(sample: segmentation_eda.ActiveSample, inputs: SegmentationInputs) -> str:
    return segmentation_eda.assign_size_bin(sample.foreground_fraction, inputs.size_bins)


def run_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    bce: nn.BCEWithLogitsLoss,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    inputs: SegmentationInputs | None = None,
    collect_predictions: bool = False,
) -> tuple[JsonDict, list[PredictionRecord]]:
    is_training = optimizer is not None
    if is_training != (scaler is not None):
        raise SegmentationTrainingError("Optimizer and GradScaler must be supplied together for Train epochs.")
    if device.type != "cuda":
        raise SegmentationTrainingError("Segmentation epochs require the CUDA mixed-precision execution path.")
    model.train(is_training)
    total_loss = 0.0
    total_samples = 0
    metrics_rows: list[JsonDict] = []
    prediction_rows: list[PredictionRecord] = []
    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for images, masks, sample_ids, class_labels, manifest_fractions in loader:
            if not isinstance(images, Tensor) or not isinstance(masks, Tensor):
                raise SegmentationTrainingError("DataLoader yielded invalid image or mask batch types.")
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            validate_batch(images, masks)
            if is_training:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                logits = model(images)
            if tuple(logits.shape) != tuple(masks.shape):
                raise SegmentationTrainingError("U-Net output shape does not match the binary target mask shape.")
            require_finite(logits.float(), "segmentation logits")
            loss = composite_loss(logits, masks, bce)
            if is_training:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            batch_size = int(images.shape[0])
            total_loss += float(loss.detach().item()) * batch_size
            total_samples += batch_size
            probabilities = torch.sigmoid(logits.detach().float())
            require_finite(probabilities, "segmentation probabilities")
            batch_metrics = per_image_metrics(probabilities, masks.detach())
            metrics_rows.extend(batch_metrics)
            if collect_predictions:
                if inputs is None:
                    raise SegmentationTrainingError("Validation prediction collection requires segmentation inputs for Train-derived size bins.")
                for sample_id, class_label, fraction, metric in zip(sample_ids, class_labels, manifest_fractions, batch_metrics):
                    sample = next((item for item in inputs.samples_by_split["Validation"] if item.sample_id == str(sample_id)), None)
                    if sample is None:
                        raise SegmentationTrainingError("Validation loader yielded a sample outside the approved Validation manifest.")
                    prediction_rows.append(
                        PredictionRecord(
                            sample_id=str(sample_id),
                            class_label=str(class_label),
                            size_bin=size_bin_for_sample(sample, inputs),
                            manifest_foreground_fraction=float(fraction),
                            **metric,
                        )
                    )
    if total_samples == 0:
        raise SegmentationTrainingError("An epoch received no segmentation samples.")
    mean_loss = total_loss / total_samples
    if not math.isfinite(mean_loss):
        raise SegmentationTrainingError("Non-finite mean epoch loss encountered.")
    return {"loss": mean_loss, **summarize_metrics(metrics_rows)}, prediction_rows



def parameter_counts(model: nn.Module) -> JsonDict:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": int(total), "trainable": int(trainable), "non_trainable": int(total - trainable)}


def checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    *,
    epoch: int,
    best_epoch: int,
    best_validation_mean_dice: float,
    epoch_metrics: Mapping[str, Any],
    inputs: SegmentationInputs,
    parameters: Mapping[str, int],
) -> JsonDict:
    return {
        "schema_version": "1.0",
        "model_name": "unet_baseline_2d",
        "architecture": {
            "input_channels": 1,
            "output_channels": 1,
            "encoder_channels": list(ENCODER_CHANNELS),
            "bottleneck_channels": BOTTLENECK_CHANNELS,
            "input_size": list(IMAGE_SIZE),
        },
        "manifest": dict(inputs.manifest_fingerprints),
        "split_counts": dict(inputs.split_counts),
        "seed": SEED,
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_validation_mean_dice": best_validation_mean_dice,
        "epoch_metrics": dict(epoch_metrics),
        "parameter_counts": dict(parameters),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "grad_scaler_state_dict": scaler.state_dict(),
    }


def device_metadata(device: torch.device) -> JsonDict:
    properties = torch.cuda.get_device_properties(device)
    return {
        "type": device.type,
        "name": torch.cuda.get_device_name(device),
        "total_memory_mb": properties.total_memory / (1024**2),
        "compute_capability": [properties.major, properties.minor],
        "cuda_version": torch.version.cuda,
        "mixed_precision": "cuda_fp16_autocast_with_grad_scaler",
    }


def training_config(args: argparse.Namespace, inputs: SegmentationInputs, device: torch.device, parameters: Mapping[str, int], train_count: int, validation_count: int) -> JsonDict:
    return {
        "schema_version": "1.0",
        "created_at_utc": utc_now(),
        "seed": SEED,
        "device": device_metadata(device),
        "model": {
            "name": "Standard 2D U-Net",
            "input_channels": 1,
            "output_channels": 1,
            "encoder_channels": list(ENCODER_CHANNELS),
            "bottleneck_channels": BOTTLENECK_CHANNELS,
            "parameter_counts": dict(parameters),
        },
        "data": {
            "manifest_directory": segmentation_eda.project_relative(inputs.manifest_dir),
            "pairs_directory": segmentation_eda.project_relative(inputs.pairs_dir),
            "manifest_fingerprints": dict(inputs.manifest_fingerprints),
            "manifest_split_counts": dict(inputs.split_counts),
            "loaded_train_samples": train_count,
            "loaded_validation_samples": validation_count,
            "test_images_masks_loaded": False,
            "excluded_images_masks_loaded": False,
            "image_mode": "grayscale",
            "image_normalization": "ToTensor [0,1]",
            "image_resize": {"size": list(IMAGE_SIZE), "interpolation": "bilinear"},
            "mask_resize": {"size": list(IMAGE_SIZE), "interpolation": "nearest_neighbor"},
            "mask_binarization": "mask > 0",
            "train_augmentation": {
                "horizontal_flip_probability": 0.25,
                "random_affine_rotation_degrees": [-7.0, 7.0],
                "random_affine_translation_fraction": [0.03, 0.03],
                "image_interpolation": "bilinear",
                "mask_interpolation": "nearest_neighbor",
                "geometric_pair_transform_shared": True,
            },
            "validation_augmentation": "none",
            "small_tumor_resize_disappearance": "error",
            "size_bin_definition": dict(inputs.size_bin_metadata),
        },
        "training": {
            "smoke_test": bool(args.smoke_test),
            "epochs_requested": args.epochs,
            "epochs_maximum": MAX_EPOCHS,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": WEIGHT_DECAY,
            "optimizer": "AdamW",
            "loss": {
                "bce_with_logits_weight": 1.0,
                "soft_dice_weight": 1.0,
                "combined": "BCEWithLogitsLoss + SoftDiceLoss",
            },
            "early_stopping": {"monitor": "validation_mean_per_image_dice", "mode": "max", "patience": EARLY_STOPPING_PATIENCE},
            "prediction_threshold": PREDICTION_THRESHOLD,
            "empty_metric_policy": {
                "dice_iou_both_empty": 1.0,
                "dice_iou_one_sided_empty": 0.0,
                "precision_zero_prediction": "1 if ground truth empty else 0",
                "recall_zero_ground_truth": "1 if prediction empty else 0",
                "specificity_zero_negative_ground_truth": "1 if false positives are zero else 0",
            },
            "num_workers": args.num_workers,
            "mixed_precision": "cuda_fp16_autocast_with_grad_scaler",
            "test_inference_or_evaluation_performed": False,
        },
    }


def prediction_rows(records: Sequence[PredictionRecord]) -> list[JsonDict]:
    return [
        {
            "sample_id": record.sample_id,
            "class_label": record.class_label,
            "size_bin": record.size_bin,
            "manifest_foreground_fraction": record.manifest_foreground_fraction,
            "ground_truth_foreground_pixels": record.ground_truth_foreground_pixels,
            "predicted_foreground_pixels": record.predicted_foreground_pixels,
            "ground_truth_foreground_fraction": record.ground_truth_foreground_fraction,
            "predicted_foreground_fraction": record.predicted_foreground_fraction,
            "dice": record.dice,
            "iou": record.iou,
            "precision": record.precision,
            "recall": record.recall,
            "specificity": record.specificity,
            "pixel_accuracy": record.pixel_accuracy,
            "empty_prediction": record.empty_prediction,
        }
        for record in sorted(records, key=lambda item: item.sample_id)
    ]


def grouped_metrics(records: Sequence[PredictionRecord], field: str, groups: Sequence[str]) -> list[JsonDict]:
    grouped: dict[str, list[PredictionRecord]] = defaultdict(list)
    for record in records:
        grouped[str(getattr(record, field))].append(record)
    rows: list[JsonDict] = []
    for group in groups:
        subset = grouped.get(group, [])
        if not subset:
            rows.append({
                field: group,
                "sample_count": 0,
                "mean_dice": "",
                "mean_iou": "",
                "mean_precision": "",
                "mean_recall": "",
                "mean_specificity": "",
                "mean_pixel_accuracy": "",
                "empty_prediction_rate": "",
            })
            continue
        summary = summarize_metrics([record.__dict__ for record in subset])
        rows.append({field: group, **summary})
    return rows


def save_stat_figure(figure: Any, figures_dir: Path, stem: str) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    png = figures_dir / f"{stem}.png"
    svg = figures_dir / f"{stem}.svg"
    figure.tight_layout()
    figure.savefig(png, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="#ffffff")
    figure.savefig(svg, format="svg", bbox_inches="tight", facecolor="#ffffff")
    plt.close(figure)
    return [f"figures/{png.name}", f"figures/{svg.name}"]


def make_training_figures(history: Sequence[Mapping[str, Any]], figures_dir: Path) -> list[str]:
    epochs = [int(row["epoch"]) for row in history]
    paths: list[str] = []
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    axis.plot(epochs, [float(row["train_loss"]) for row in history], marker="o", label="Train", color="#0f766e")
    axis.plot(epochs, [float(row["validation_loss"]) for row in history], marker="o", label="Validation", color="#2563eb")
    axis.set_title("Train and Validation Loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("BCE + Soft Dice loss")
    axis.grid(alpha=0.3)
    axis.legend()
    paths.extend(save_stat_figure(figure, figures_dir, "train_validation_loss_curve"))
    for field, title, stem in (
        ("validation_mean_dice", "Validation Mean Per-image Dice", "validation_dice_curve"),
        ("validation_mean_iou", "Validation Mean Per-image IoU", "validation_iou_curve"),
    ):
        figure, axis = plt.subplots(figsize=(8.5, 4.8))
        axis.plot(epochs, [float(row[field]) for row in history], marker="o", color="#7c3aed")
        axis.set_ylim(0, 1)
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Score")
        axis.grid(alpha=0.3)
        paths.extend(save_stat_figure(figure, figures_dir, stem))
    return paths



def plot_validation_metric_summaries(class_rows: Sequence[Mapping[str, Any]], size_rows: Sequence[Mapping[str, Any]], records: Sequence[PredictionRecord], figures_dir: Path) -> list[str]:
    paths: list[str] = []
    for rows, label_field, title, stem, colors in (
        (class_rows, "class_label", "Validation Class-wise Dice", "validation_classwise_dice", CLASS_COLORS),
        (size_rows, "size_bin", "Validation Tumor-size-wise Dice", "validation_sizewise_dice", {"small": "#2563eb", "medium": "#0f766e", "large": "#ea580c"}),
    ):
        valid = [row for row in rows if int(row["sample_count"]) > 0]
        figure, axis = plt.subplots(figsize=(8.6, 4.8))
        labels = [str(row[label_field]).replace("_tumor", "") for row in valid]
        values = [float(row["mean_dice"]) for row in valid]
        bars = axis.bar(labels, values, color=[colors[str(row[label_field])] for row in valid])
        axis.set_ylim(0, 1)
        axis.set_title(title)
        axis.set_xlabel("Class" if label_field == "class_label" else "Train-derived tumor-size bin")
        axis.set_ylabel("Mean per-image Dice")
        axis.bar_label(bars, fmt="%.3f", padding=3)
        paths.extend(save_stat_figure(figure, figures_dir, stem))
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    axis.hist([record.dice for record in records], bins=30, color="#0f766e", alpha=0.8)
    axis.set_title("Validation Per-image Dice Distribution")
    axis.set_xlabel("Dice score")
    axis.set_ylabel("Validation samples (count)")
    paths.extend(save_stat_figure(figure, figures_dir, "validation_dice_distribution"))
    figure, axis = plt.subplots(figsize=(6.5, 6.0))
    x = [record.ground_truth_foreground_fraction for record in records]
    y = [record.predicted_foreground_fraction for record in records]
    colors = [CLASS_COLORS[record.class_label] for record in records]
    axis.scatter(x, y, alpha=0.6, s=25, c=colors, edgecolors="none")
    axis.plot([0, max(1e-6, max(x + y))], [0, max(1e-6, max(x + y))], linestyle="--", color="#64748b", label="Identity")
    axis.set_title("Validation Tumor Area Fraction: Ground Truth vs Prediction")
    axis.set_xlabel("Ground-truth tumor area fraction")
    axis.set_ylabel("Predicted tumor area fraction")
    axis.legend()
    paths.extend(save_stat_figure(figure, figures_dir, "validation_tumor_area_fraction_comparison"))
    return paths


def _mask_overlay(image: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    base = np.stack((image, image, image), axis=-1).astype(np.float32)
    output = base.copy()
    gt_color = np.asarray((15, 118, 110), dtype=np.float32)
    pred_color = np.asarray((234, 88, 12), dtype=np.float32)
    output[gt] = 0.58 * base[gt] + 0.42 * gt_color
    output[pred] = 0.58 * output[pred] + 0.42 * pred_color
    return np.clip(output, 0, 255).astype(np.uint8)


def _error_map(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    output = np.zeros((*gt.shape, 3), dtype=np.uint8)
    output[gt & pred] = (15, 118, 110)      # true positive
    output[~gt & pred] = (220, 38, 38)      # false positive
    output[gt & ~pred] = (37, 99, 235)      # false negative
    return output


def prediction_visual_data(
    model: nn.Module,
    sample: segmentation_eda.ActiveSample,
    pairs_dir: Path,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one approved Validation pair for qualitative best-checkpoint rendering only."""
    dataset = SegmentationPairDataset((sample,), pairs_dir, split="Validation", augment=False, seed=SEED)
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
    selected: Sequence[PredictionRecord],
    sample_by_id: Mapping[str, segmentation_eda.ActiveSample],
    pairs_dir: Path,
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
        sample = sample_by_id.get(record.sample_id)
        if sample is None:
            raise SegmentationTrainingError("Prediction gallery selection is outside the approved Validation sample set.")
        image, target, prediction = prediction_visual_data(model, sample, pairs_dir, device)
        panels = (
            (image, "MRI", "gray"),
            (target, "Ground Truth", "Greens"),
            (prediction, "Prediction", "Oranges"),
            (_mask_overlay(image, target, prediction), "GT / Prediction Overlay", None),
            (_error_map(target, prediction), f"Error Map\nDice {record.dice:.3f}", None),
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


def render_report(summary: Mapping[str, Any], figure_paths: Sequence[str]) -> str:
    figures = "".join(
        f"<figure><a href=\"{html.escape(path, quote=True)}\" target=\"_blank\" rel=\"noopener\"><img src=\"{html.escape(path, quote=True)}\" alt=\"Segmentation baseline figure\"></a><figcaption>{html.escape(Path(path).stem.replace('_', ' ').title())}</figcaption></figure>"
        for path in figure_paths
        if path.endswith(".png")
    )
    payload = json.dumps(summary, ensure_ascii=False, indent=2).replace("</", "<\\/")
    return f"""<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>NeuroScope-AI · Segmentation U-Net Baseline</title>
<style>
:root {{ --navy:#071b35; --teal:#0f766e; --blue:#2563eb; --violet:#7c3aed; --amber:#ea580c; --bg:#f5f8fc; --panel:#fff; --line:#d9e3ed; --muted:#64748b; }}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:#17263d;font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif}}header{{padding:32px max(24px,calc((100vw - 1500px)/2));color:#fff;background:linear-gradient(120deg,#071b35,#123a5e 60%,#0f766e);border-bottom:4px solid #30b4ac}}h1{{margin:0}}header p{{max-width:1020px;color:#dce9f3}}main{{max-width:1500px;margin:auto;padding:25px}}.notice,.panel{{background:var(--panel);border:1px solid var(--line);border-radius:14px;box-shadow:0 4px 18px rgba(8,35,63,.06)}}.notice{{padding:14px 16px;border-left:5px solid var(--amber);color:#6f4208}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:20px 0}}.metric{{padding:14px;background:#fff;border:1px solid var(--line);border-radius:12px}}.metric strong{{display:block;font-size:24px;color:var(--navy)}}.metric span{{color:var(--muted);font-size:12px}}.panel{{padding:17px;margin:20px 0}}h2{{margin:0 0 9px;color:var(--navy)}}.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px}}figure{{margin:0;padding:10px;border:1px solid var(--line);border-radius:12px;background:#fff}}figure img{{display:block;width:100%;height:auto;border-radius:8px}}figcaption{{margin:8px 3px 2px;color:#40546a;font-weight:650}}a{{color:#0f5d8a}}pre{{max-height:300px;overflow:auto;padding:12px;border:1px solid var(--line);border-radius:10px;background:#f8fafc;font-size:12px}}</style></head>
<body><header><h1>NeuroScope-AI · Segmentation Baseline U-Net</h1><p>Train/Validation-only research baseline. Best checkpoint is selected by Validation mean per-image Dice. Test images and masks are not loaded or evaluated.</p></header><main><section class=\"notice\"><strong>Research boundary.</strong> Validation informed checkpoint selection. Results are research-only and do not establish clinical utility, localization validity, or Test performance.</section><section class=\"metrics\"><article class=\"metric\"><strong>{summary['best_validation']['mean_dice']:.4f}</strong><span>Best Validation mean per-image Dice</span></article><article class=\"metric\"><strong>{summary['best_validation']['mean_iou']:.4f}</strong><span>Best Validation mean per-image IoU</span></article><article class=\"metric\"><strong>{summary['best_validation']['empty_prediction_rate']:.2%}</strong><span>Validation empty prediction rate</span></article><article class=\"metric\"><strong>{summary['epochs_completed']}</strong><span>Completed epochs</span></article></section><section class=\"panel\"><h2>Training, Validation, and Qualitative Results</h2><div class=\"gallery\">{figures}</div></section><section class=\"panel\"><h2>Run Summary</h2><pre>{html.escape(payload)}</pre></section></main></body></html>"""



def validate_cli_arguments(args: argparse.Namespace) -> None:
    if not 1 <= args.epochs <= MAX_EPOCHS:
        raise SegmentationTrainingError(f"--epochs must be between 1 and {MAX_EPOCHS}.")
    if args.batch_size < 1:
        raise SegmentationTrainingError("--batch-size must be positive.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise SegmentationTrainingError("--learning-rate must be a positive finite value.")
    if args.num_workers < 0:
        raise SegmentationTrainingError("--num-workers must be zero or greater.")
    if args.smoke_train_samples < 1 or args.smoke_validation_samples < 1:
        raise SegmentationTrainingError("Smoke sample limits must be positive.")
    if args.smoke_test and args.epochs != 1:
        raise SegmentationTrainingError("Smoke test must use exactly one epoch.")


def train(args: argparse.Namespace) -> Path:
    """Run the separate segmentation Train/Validation baseline without Test access."""
    validate_cli_arguments(args)
    final_dataset.ensure_sagemaker_runtime()
    inputs = validate_inputs(args.manifest_dir, args.pairs_dir)
    if args.smoke_test and Path(args.output_dir).resolve() == DEFAULT_OUTPUT_DIR.resolve():
        raise SegmentationTrainingError("Smoke test must use a separate output directory and may not target unet_baseline_v1.")
    requested_output = args.output_dir
    output_dir = resolve_new_output_dir(requested_output)
    device = require_cuda()
    set_seed(SEED)
    train_loader, validation_loader, selected_train, selected_validation = build_data_loaders(
        inputs,
        args.batch_size,
        args.num_workers,
        smoke_test=args.smoke_test,
        smoke_train_samples=args.smoke_train_samples,
        smoke_validation_samples=args.smoke_validation_samples,
    )
    model = UNetBaseline().to(device)
    parameters = parameter_counts(model)
    if parameters["total"] <= 0 or parameters["trainable"] <= 0:
        raise SegmentationTrainingError("U-Net has no trainable parameters.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=WEIGHT_DECAY)
    bce = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    config = training_config(args, inputs, device, parameters, len(selected_train), len(selected_validation))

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
        epoch_started = time.perf_counter()
        learning_rate = float(optimizer.param_groups[0]["lr"])
        train_metrics, _ = run_epoch(model, train_loader, bce, device, optimizer=optimizer, scaler=scaler)
        validation_metrics, _ = run_epoch(model, validation_loader, bce, device)
        torch.cuda.synchronize(device)
        duration = time.perf_counter() - epoch_started
        peak_memory = torch.cuda.max_memory_allocated(device) / (1024**2)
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
            "learning_rate": learning_rate,
            "epoch_duration_seconds": duration,
            "peak_gpu_memory_mb": peak_memory,
        }
        history.append(row)
        improved = float(validation_metrics["mean_dice"]) > best_dice
        if improved:
            best_dice = float(validation_metrics["mean_dice"])
            best_epoch = epoch
            epochs_without_improvement = 0
            atomic_torch_save(
                checkpoint_payload(
                    model,
                    optimizer,
                    scaler,
                    epoch=epoch,
                    best_epoch=best_epoch,
                    best_validation_mean_dice=best_dice,
                    epoch_metrics=row,
                    inputs=inputs,
                    parameters=parameters,
                ),
                output_dir / "best_model.pt",
            )
        else:
            epochs_without_improvement += 1
        atomic_torch_save(
            checkpoint_payload(
                model,
                optimizer,
                scaler,
                epoch=epoch,
                best_epoch=best_epoch,
                best_validation_mean_dice=best_dice,
                epoch_metrics=row,
                inputs=inputs,
                parameters=parameters,
            ),
            output_dir / "last_model.pt",
        )
        write_csv(output_dir / "history.csv", HISTORY_FIELDS, history)
        LOGGER.info(
            "Epoch %d/%d | train loss %.4f | validation loss %.4f | dice %.4f | IoU %.4f | %.1fs | peak %.1f MiB",
            epoch, args.epochs, train_metrics["loss"], validation_metrics["loss"], validation_metrics["mean_dice"], validation_metrics["mean_iou"], duration, peak_memory,
        )
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            stopped_early = True
            LOGGER.info("Early stopping after epoch %d; Validation mean per-image Dice did not improve for %d epochs.", epoch, EARLY_STOPPING_PATIENCE)
            break

    try:
        best_checkpoint = torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True)
    except (OSError, RuntimeError, ValueError) as exception:
        raise SegmentationTrainingError(f"Could not reload best_model.pt: {exception}") from exception
    if not isinstance(best_checkpoint, Mapping) or "model_state_dict" not in best_checkpoint:
        raise SegmentationTrainingError("best_model.pt is missing model_state_dict.")
    try:
        incompatible = model.load_state_dict(best_checkpoint["model_state_dict"], strict=True)
    except RuntimeError as exception:
        raise SegmentationTrainingError(f"Strict best checkpoint reload failed: {exception}") from exception
    if list(getattr(incompatible, "missing_keys", ())) or list(getattr(incompatible, "unexpected_keys", ())):
        raise SegmentationTrainingError("Strict best checkpoint reload reported unexpected state-dict keys.")
    best_validation, records = run_epoch(model, validation_loader, bce, device, inputs=inputs, collect_predictions=True)
    if len(records) != len(selected_validation):
        raise SegmentationTrainingError("Best checkpoint validation predictions do not cover the selected Validation set.")
    rows = prediction_rows(records)
    class_rows = grouped_metrics(records, "class_label", segmentation_eda.CLASS_NAMES)
    size_rows = grouped_metrics(records, "size_bin", ("small", "medium", "large"))
    write_csv(output_dir / "validation_predictions.csv", PREDICTION_FIELDS, rows)
    write_csv(output_dir / "classwise_metrics.csv", CLASSWISE_FIELDS, class_rows)
    write_csv(output_dir / "sizewise_metrics.csv", SIZEWISE_FIELDS, size_rows)

    figures_dir = output_dir / "figures"
    figure_paths = make_training_figures(history, figures_dir)
    figure_paths.extend(plot_validation_metric_summaries(class_rows, size_rows, records, figures_dir))
    sample_by_id = {sample.sample_id: sample for sample in selected_validation}
    ordered_records = sorted(records, key=lambda record: (record.dice, record.sample_id))
    rng = random.Random(SEED)
    random_records = [
        ordered_records[index]
        for index in sorted(rng.sample(range(len(ordered_records)), min(GALLERY_SIZE, len(ordered_records))))
    ]
    best_records = list(reversed(ordered_records[-min(GALLERY_SIZE, len(ordered_records)):]))
    worst_records = ordered_records[:min(GALLERY_SIZE, len(ordered_records))]
    figure_paths.append(save_prediction_gallery(model, best_records, sample_by_id, inputs.pairs_dir, device, figures_dir, "validation_best_prediction_gallery", "Best Validation Prediction Gallery"))
    figure_paths.append(save_prediction_gallery(model, worst_records, sample_by_id, inputs.pairs_dir, device, figures_dir, "validation_worst_prediction_gallery", "Worst Validation Prediction Gallery"))
    figure_paths.append(save_prediction_gallery(model, random_records, sample_by_id, inputs.pairs_dir, device, figures_dir, "validation_random_prediction_gallery", "Random Validation Prediction Gallery"))
    figure_paths.append(save_prediction_gallery(model, worst_records, sample_by_id, inputs.pairs_dir, device, figures_dir, "validation_false_positive_false_negative_error_maps", "Validation False Positive / False Negative Error Maps"))

    summary: JsonDict = {
        "schema_version": "1.0",
        "report_version": "segmentation-unet-baseline-v1",
        "status": "completed_train_validation_only",
        "completed_at_utc": utc_now(),
        "smoke_test": bool(args.smoke_test),
        "epochs_requested": args.epochs,
        "epochs_completed": len(history),
        "best_validation": {
            "epoch": best_epoch,
            "mean_dice": best_validation["mean_dice"],
            "mean_iou": best_validation["mean_iou"],
            "mean_precision": best_validation["mean_precision"],
            "mean_recall": best_validation["mean_recall"],
            "mean_specificity": best_validation["mean_specificity"],
            "mean_pixel_accuracy": best_validation["mean_pixel_accuracy"],
            "empty_prediction_rate": best_validation["empty_prediction_rate"],
            "loss": best_validation["loss"],
        },
        "early_stopping": {
            "monitor": "validation_mean_per_image_dice",
            "patience": EARLY_STOPPING_PATIENCE,
            "stopped_early": stopped_early,
            "best_epoch": best_epoch,
            "best_validation_mean_dice": best_dice,
        },
        "data": {
            "manifest_fingerprints": dict(inputs.manifest_fingerprints),
            "manifest_split_counts": dict(inputs.split_counts),
            "loaded_train_samples": len(selected_train),
            "loaded_validation_samples": len(selected_validation),
            "size_bin_definition": dict(inputs.size_bin_metadata),
        },
        "test_evaluation": {"performed": False, "reason": "Test images and masks are outside Phase 11.5 baseline scope."},
        "empty_metric_policy": config["training"]["empty_metric_policy"],
        "figures": figure_paths,
        "artifacts": [
            "best_model.pt", "last_model.pt", "training_config.json", "training_summary.json", "history.csv", "validation_predictions.csv", "classwise_metrics.csv", "sizewise_metrics.csv", "figures/", "segmentation_baseline_report.html",
        ],
    }
    write_json(output_dir / "training_summary.json", summary)
    write_text_atomic(output_dir / "segmentation_baseline_report.html", render_report(summary, figure_paths))
    return output_dir


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Phase 11.5 Train/Validation-only grayscale U-Net segmentation baseline.")
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--pairs-dir", type=Path, default=DEFAULT_PAIRS_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-train-samples", type=int, default=SMOKE_TRAIN_SAMPLES)
    parser.add_argument("--smoke-validation-samples", type=int, default=SMOKE_VALIDATION_SAMPLES)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    if args.output_dir is None:
        args.output_dir = DEFAULT_SMOKE_OUTPUT_DIR if args.smoke_test else DEFAULT_OUTPUT_DIR
    try:
        output = train(args)
    except (SegmentationTrainingError, final_dataset.FinalDatasetError, segmentation_eda.SegmentationEdaError, OSError, ValueError, RuntimeError, csv.Error, json.JSONDecodeError) as exception:
        LOGGER.error("Segmentation U-Net baseline did not complete: %s", exception)
        return 2
    LOGGER.info("Segmentation U-Net baseline completed: %s", output)
    LOGGER.info("Test images and masks were not loaded or evaluated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
