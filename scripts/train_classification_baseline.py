"""Train the approved NeuroScope-AI ResNet18 classification baseline in SageMaker.

The script treats the frozen approval bundle as an immutable training input.  It
revalidates the approved manifest, the frozen final-candidate evidence, and the
current raw-data snapshot before it creates a training output directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

import final_strategy_b_dataset as final_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "classification"
APPROVAL_DIR = (
    REPORTS_DIR
    / "split_v2"
    / "approvals"
    / "final_dataset_candidate_v1_approval_20261124"
)
DEFAULT_OUTPUT_DIR = REPORTS_DIR / "training" / "resnet18_baseline"

APPROVAL_RECORD_FILENAME = "approval_record.json"
APPROVED_MANIFEST_FILENAME = "approved_final_split_manifest.csv"
SEED = 20261124
CLASS_TO_INDEX = {
    "glioma_tumor": 0,
    "meningioma_tumor": 1,
    "no_tumor": 2,
    "pituitary_tumor": 3,
}
INDEX_TO_CLASS = {index: name for name, index in CLASS_TO_INDEX.items()}
SPLITS = ("Train", "Validation", "Test")
EXPECTED_BUCKET_COUNTS = {
    "Train": 1882,
    "Validation": 411,
    "Test": 399,
    "Excluded": 178,
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HISTORY_FIELDS = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "train_macro_f1",
    "validation_loss",
    "validation_accuracy",
    "validation_macro_f1",
    "learning_rate",
    "epoch_duration_seconds",
    "peak_gpu_memory_mb",
)
PREDICTION_FIELDS = (
    "canonical_source_path",
    "true_class_name",
    "true_class_index",
    "predicted_class_name",
    "predicted_class_index",
    "is_correct",
    *(f"probability_{CLASS_TO_INDEX[name]}_{name}" for name in CLASS_TO_INDEX),
)
LOGGER = logging.getLogger("neuroscope.train_classification_baseline")


class BaselineTrainingError(RuntimeError):
    """Raised when an approved input or training configuration is unsafe."""


@dataclass(frozen=True)
class ManifestSample:
    """One approved canonical image selected for a fixed assignment bucket."""

    canonical_source_path: str
    class_name: str
    class_index: int
    pixel_sha256: str
    exact_group_id: str
    bucket: str


@dataclass(frozen=True)
class ValidatedTrainingInputs:
    """Immutable input state established before any training output is written."""

    approval_dir: Path
    approval_record_path: Path
    approved_manifest_path: Path
    data_root: Path
    samples_by_bucket: Mapping[str, tuple[ManifestSample, ...]]
    approval_integrity: Mapping[str, Any]


def utc_now() -> str:
    """Return an explicit UTC timestamp for local training provenance."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def configure_logging() -> None:
    """Configure concise terminal logging without creating a log artifact."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def fail_from_final_dataset(exception: Exception) -> BaselineTrainingError:
    """Translate an existing approval-validation error for this consumer."""
    return BaselineTrainingError(str(exception))


def require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    """Require a JSON object using the established final-dataset contract."""
    try:
        return final_dataset.require_mapping(value, field)
    except final_dataset.FinalDatasetError as exception:
        raise fail_from_final_dataset(exception) from exception


def require_text(value: Any, field: str, *, allow_blank: bool = False) -> str:
    """Require safe non-empty text using the established final-dataset contract."""
    try:
        return final_dataset.require_text(value, field, allow_blank=allow_blank)
    except final_dataset.FinalDatasetError as exception:
        raise fail_from_final_dataset(exception) from exception


def require_explicit_bool(value: Any, field: str, row_number: int) -> bool:
    """Accept only a JSON boolean or the approval CSV's explicit boolean text."""
    if isinstance(value, bool):
        return value
    if not isinstance(value, str):
        raise BaselineTrainingError(
            f"{field} in row {row_number} must be a Boolean or explicit true/false text."
        )
    try:
        return final_dataset.parse_bool(value, field, row_number)
    except final_dataset.FinalDatasetError as exception:
        raise fail_from_final_dataset(exception) from exception


def require_json_false(mapping: Mapping[str, Any], field: str) -> None:
    """Reject missing, string, or true values for an immutable safety declaration."""
    if mapping.get(field) is not False:
        raise BaselineTrainingError(f"Approval safety field {field} must be the JSON Boolean false.")


def require_sha256(value: Any, field: str) -> str:
    """Validate a lowercase SHA-256 digest before comparing it to a file."""
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise BaselineTrainingError(f"{field} must be a lowercase 64-character SHA-256 digest.")
    return value


def require_size_bytes(value: Any, field: str) -> int:
    """Validate a non-zero integer byte size without accepting Boolean values."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise BaselineTrainingError(f"{field} must be a positive integer byte count.")
    return value


def immutable_file_metadata(path: Path) -> dict[str, Any]:
    """Capture checksum and size for an already safety-validated regular file."""
    if path.is_symlink() or not path.is_file():
        raise BaselineTrainingError(f"Required immutable input is not a regular file: {path}")
    return {
        "path": final_dataset.project_relative(path),
        "sha256": final_dataset.sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def read_json_object(path: Path, label: str) -> Mapping[str, Any]:
    """Read one regular JSON object without accepting non-object payloads."""
    if path.is_symlink() or not path.is_file():
        raise BaselineTrainingError(f"{label} must be a regular file: {path}")
    try:
        with path.open("r", encoding="utf-8") as source:
            return require_mapping(json.load(source), label)
    except (OSError, json.JSONDecodeError) as exception:
        raise BaselineTrainingError(f"Unable to read {label}: {exception}") from exception


def validate_approval_record(
    record: Mapping[str, Any],
    approval_record_path: Path,
    manifest_path: Path,
) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    """Validate the approval record's immutable status and manifest binding."""
    if record.get("schema_version") != "1.0":
        raise BaselineTrainingError("approval_record.json has an unsupported schema_version.")
    if record.get("approval_version") != final_dataset.APPROVAL_VERSION:
        raise BaselineTrainingError("approval_record.json has an unexpected approval_version.")
    if record.get("approval_status") != final_dataset.APPROVAL_STATUS:
        raise BaselineTrainingError("approval_record.json is not an approved frozen dataset record.")

    require_text(record.get("approved_at_utc"), "approval_record approved_at_utc")
    require_text(record.get("approver_id"), "approval_record approver_id")
    require_text(record.get("approval_rationale"), "approval_record approval_rationale")

    outputs = require_mapping(record.get("outputs"), "approval_record outputs")
    if outputs.get("approved_manifest") != APPROVED_MANIFEST_FILENAME:
        raise BaselineTrainingError("approval_record.json does not name the expected approved manifest.")
    if outputs.get("approval_record") != APPROVAL_RECORD_FILENAME:
        raise BaselineTrainingError("approval_record.json does not name itself as the approval record.")

    safety = require_mapping(record.get("safety"), "approval_record safety")
    for field in (
        "dataset_activated",
        "dataset_materialized",
        "model_training_performed",
        "source_images_modified_or_deleted",
        "labels_modified",
        "final_candidate_modified",
        "decision_ledger_modified",
    ):
        require_json_false(safety, field)

    manifest_record = require_mapping(record.get("approved_manifest"), "approval_record approved_manifest")
    if manifest_record.get("path") != APPROVED_MANIFEST_FILENAME:
        raise BaselineTrainingError("approval_record.json approved manifest path is not the frozen manifest file.")
    expected_manifest_sha256 = require_sha256(
        manifest_record.get("sha256"), "approval_record approved_manifest sha256"
    )
    expected_manifest_size = require_size_bytes(
        manifest_record.get("size_bytes"), "approval_record approved_manifest size_bytes"
    )
    actual_manifest = immutable_file_metadata(manifest_path)
    if actual_manifest["sha256"] != expected_manifest_sha256:
        raise BaselineTrainingError("Approved manifest SHA-256 differs from approval_record.json.")
    if actual_manifest["size_bytes"] != expected_manifest_size:
        raise BaselineTrainingError("Approved manifest byte size differs from approval_record.json.")

    final_candidate = require_mapping(record.get("final_candidate"), "approval_record final_candidate")
    approval_verification = require_mapping(
        record.get("approval_verification"), "approval_record approval_verification"
    )
    return final_candidate, approval_verification, {
        "approval_record": immutable_file_metadata(approval_record_path),
        "approved_manifest": actual_manifest,
    }


def resolve_raw_image_path(data_root: Path, canonical_source_path: str, row_number: int) -> Path:
    """Resolve one manifest path under the approved raw-data root only."""
    if "\\" in canonical_source_path or "\x00" in canonical_source_path:
        raise BaselineTrainingError(f"Manifest row {row_number} has an unsafe canonical_source_path.")
    relative_path = PurePosixPath(canonical_source_path)
    if (
        not relative_path.parts
        or relative_path.is_absolute()
        or any(part in {"", ".", ".."} for part in relative_path.parts)
    ):
        raise BaselineTrainingError(f"Manifest row {row_number} has an unsafe canonical_source_path.")
    image_path = (data_root / Path(*relative_path.parts)).resolve()
    if not image_path.is_relative_to(data_root):
        raise BaselineTrainingError(f"Manifest row {row_number} escapes the approved raw-data root.")
    if image_path.is_symlink() or not image_path.is_file():
        raise BaselineTrainingError(f"Manifest row {row_number} image is missing or unsafe: {image_path}")
    return image_path


def parse_approved_manifest(
    manifest_path: Path, data_root: Path
) -> tuple[dict[str, tuple[ManifestSample, ...]], list[dict[str, str]]]:
    """Validate every frozen manifest row and select only explicit true rows."""
    try:
        rows = final_dataset.read_csv_exact(
            manifest_path,
            final_dataset.APPROVED_MANIFEST_FIELDS,
            "approved final split manifest",
        )
    except final_dataset.FinalDatasetError as exception:
        raise fail_from_final_dataset(exception) from exception
    if not rows:
        raise BaselineTrainingError("Approved manifest must not be empty.")

    samples: dict[str, list[ManifestSample]] = {bucket: [] for bucket in SPLITS}
    bucket_counts: Counter[str] = Counter()
    seen_paths: set[str] = set()
    seen_groups: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        if row.get("approval_version") != final_dataset.APPROVAL_VERSION:
            raise BaselineTrainingError(f"Manifest row {row_number} has an unexpected approval_version.")
        if row.get("approval_status") != final_dataset.APPROVAL_STATUS:
            raise BaselineTrainingError(f"Manifest row {row_number} is not approved and frozen.")
        if row.get("final_candidate_version") != final_dataset.FINAL_CANDIDATE_VERSION:
            raise BaselineTrainingError(f"Manifest row {row_number} has an unexpected final candidate version.")
        if row.get("final_policy_version") != final_dataset.FINAL_POLICY_VERSION:
            raise BaselineTrainingError(f"Manifest row {row_number} has an unexpected final policy version.")
        if row.get("parent_strategy_id") != final_dataset.split_v2.STRATEGY_B:
            raise BaselineTrainingError(f"Manifest row {row_number} does not originate from Strategy B.")

        canonical_source_path = require_text(
            row.get("canonical_source_path"), f"manifest row {row_number} canonical_source_path"
        )
        class_name = require_text(row.get("class_name"), f"manifest row {row_number} class_name")
        if class_name not in CLASS_TO_INDEX:
            raise BaselineTrainingError(f"Manifest row {row_number} has an unknown class_name: {class_name}")
        pixel_sha256 = require_sha256(
            row.get("pixel_sha256"), f"manifest row {row_number} pixel_sha256"
        )
        exact_group_id = require_text(
            row.get("exact_group_id"), f"manifest row {row_number} exact_group_id"
        )
        assignment_fingerprint = require_sha256(
            row.get("final_assignment_fingerprint"),
            f"manifest row {row_number} final_assignment_fingerprint",
        )
        if assignment_fingerprint == "":  # Kept explicit to make the required field non-optional.
            raise BaselineTrainingError(f"Manifest row {row_number} is missing its assignment fingerprint.")
        bucket = require_text(
            row.get("approved_assignment_bucket"),
            f"manifest row {row_number} approved_assignment_bucket",
        )
        if bucket not in (*SPLITS, "Excluded"):
            raise BaselineTrainingError(f"Manifest row {row_number} has an invalid assignment bucket.")
        include = require_explicit_bool(
            row.get("include_in_approved_manifest"),
            "include_in_approved_manifest",
            row_number,
        )
        if include != (bucket in SPLITS):
            raise BaselineTrainingError(
                f"Manifest row {row_number} inclusion flag does not match its assignment bucket."
            )
        if canonical_source_path in seen_paths:
            raise BaselineTrainingError("Approved manifest repeats a canonical_source_path.")
        if exact_group_id in seen_groups:
            raise BaselineTrainingError("Approved manifest repeats an exact_group_id.")
        seen_paths.add(canonical_source_path)
        seen_groups.add(exact_group_id)
        bucket_counts[bucket] += 1

        # The path check applies to excluded rows as well, so the full frozen
        # assignment remains tied to the current raw source inventory.
        resolve_raw_image_path(data_root, canonical_source_path, row_number)
        if include:
            samples[bucket].append(
                ManifestSample(
                    canonical_source_path=canonical_source_path,
                    class_name=class_name,
                    class_index=CLASS_TO_INDEX[class_name],
                    pixel_sha256=pixel_sha256,
                    exact_group_id=exact_group_id,
                    bucket=bucket,
                )
            )

    actual_counts = {bucket: bucket_counts[bucket] for bucket in EXPECTED_BUCKET_COUNTS}
    if actual_counts != EXPECTED_BUCKET_COUNTS:
        raise BaselineTrainingError(
            "Approved manifest bucket counts do not match the expected frozen dataset: "
            f"expected {EXPECTED_BUCKET_COUNTS}, found {actual_counts}."
        )
    return {
        bucket: tuple(sorted(bucket_samples, key=lambda sample: sample.canonical_source_path))
        for bucket, bucket_samples in samples.items()
    }, rows


def approval_validation_args(final_candidate_dir: Path) -> argparse.Namespace:
    """Build the existing final-approval validator's read-only evidence arguments."""
    return argparse.Namespace(
        data_root=final_dataset.DATA_ROOT,
        quality_report=final_dataset.QUALITY_REPORT_PATH,
        exact_duplicates=final_dataset.EXACT_DUPLICATES_PATH,
        near_duplicates=final_dataset.NEAR_DUPLICATES_PATH,
        leakage_report=final_dataset.LEAKAGE_REPORT_PATH,
        decision_ledger=final_dataset.DECISION_LEDGER_PATH,
        legacy_review_queue=final_dataset.LEGACY_REVIEW_QUEUE_PATH,
        component_report=final_dataset.COMPONENT_REPORT_PATH,
        reference_source_manifest=final_dataset.REFERENCE_SOURCE_MANIFEST_PATH,
        reference_split_manifest=final_dataset.REFERENCE_SPLIT_MANIFEST_PATH,
        reference_plan_report=final_dataset.REFERENCE_PLAN_REPORT_PATH,
        reference_validation_report=final_dataset.REFERENCE_VALIDATION_REPORT_PATH,
        reference_cross_class_review=final_dataset.REFERENCE_CROSS_CLASS_REVIEW_PATH,
        reference_cross_provenance_review=final_dataset.REFERENCE_CROSS_PROVENANCE_REVIEW_PATH,
        reference_planned_cross_split_review=final_dataset.REFERENCE_PLANNED_CROSS_SPLIT_REVIEW_PATH,
        strategy_b_dir=final_dataset.DEFAULT_STRATEGY_B_DIR,
        final_candidate_dir=final_candidate_dir,
    )


def csv_cell(value: Any) -> str:
    """Match csv.DictWriter's scalar text representation for exact comparisons."""
    return "" if value is None else str(value)


def expected_approved_rows(
    split_rows: Sequence[Mapping[str, str]], assignment_fingerprint: str
) -> list[dict[str, Any]]:
    """Reconstruct the approved manifest expected from the validated final candidate."""
    expected: list[dict[str, Any]] = []
    for row_number, row in enumerate(split_rows, start=2):
        try:
            include = final_dataset.parse_bool(
                row.get("include_in_final_manifest"),
                "include_in_final_manifest",
                row_number,
            )
        except final_dataset.FinalDatasetError as exception:
            raise fail_from_final_dataset(exception) from exception
        expected.append(
            {
                "approval_version": final_dataset.APPROVAL_VERSION,
                "approval_status": final_dataset.APPROVAL_STATUS,
                "final_candidate_version": final_dataset.FINAL_CANDIDATE_VERSION,
                "final_policy_version": final_dataset.FINAL_POLICY_VERSION,
                "parent_strategy_id": final_dataset.split_v2.STRATEGY_B,
                "final_assignment_fingerprint": assignment_fingerprint,
                "canonical_source_path": row["canonical_source_path"],
                "class_name": row["class_name"],
                "pixel_sha256": row["pixel_sha256"],
                "exact_group_id": row["exact_group_id"],
                "strategy_b_proposed_split": row["strategy_b_proposed_split"],
                "approved_assignment_bucket": row["final_assignment_bucket"],
                "include_in_approved_manifest": include,
                "exclusion_reasons": row["exclusion_reasons"],
                "evidence_candidate_ids": row["evidence_candidate_ids"],
            }
        )
    return sorted(
        expected,
        key=lambda row: (
            str(row["approved_assignment_bucket"]),
            str(row["class_name"]),
            str(row["canonical_source_path"]),
        ),
    )


def validate_manifest_matches_final_candidate(
    manifest_rows: Sequence[Mapping[str, str]], artifacts: Mapping[str, Any]
) -> None:
    """Require an exact row-for-row frozen-manifest binding to the revalidated candidate."""
    policy = require_mapping(artifacts.get("policy"), "revalidated final candidate policy")
    assignment_fingerprint = require_sha256(
        policy.get("assignment_fingerprint"), "revalidated final candidate assignment_fingerprint"
    )
    expected_rows = expected_approved_rows(
        artifacts.get("split_rows", []), assignment_fingerprint
    )
    if len(manifest_rows) != len(expected_rows):
        raise BaselineTrainingError("Approved manifest row count differs from the final candidate.")
    for row_number, (actual, expected) in enumerate(zip(manifest_rows, expected_rows), start=2):
        for field in final_dataset.APPROVED_MANIFEST_FIELDS:
            if actual.get(field, "") != csv_cell(expected.get(field)):
                raise BaselineTrainingError(
                    "Approved manifest differs from the revalidated final candidate "
                    f"at row {row_number}, field {field}."
                )


def validate_recorded_artifact_metadata(
    recorded: Any, actual: Mapping[str, Any]
) -> None:
    """Compare the approval record's candidate artifact checksums and byte sizes."""
    recorded_mapping = require_mapping(recorded, "approval_record final_candidate artifact_metadata")
    if set(recorded_mapping) != set(actual):
        raise BaselineTrainingError("Approval record candidate artifact set differs from the current candidate.")
    for key, actual_metadata in actual.items():
        expected_metadata = require_mapping(recorded_mapping.get(key), f"approval artifact metadata {key}")
        if expected_metadata.get("path") != actual_metadata.get("path"):
            raise BaselineTrainingError(f"Approval record artifact path changed for {key}.")
        expected_sha256 = require_sha256(expected_metadata.get("sha256"), f"approval artifact {key} sha256")
        expected_size = require_size_bytes(expected_metadata.get("size_bytes"), f"approval artifact {key} size_bytes")
        if expected_sha256 != actual_metadata.get("sha256"):
            raise BaselineTrainingError(f"Approval evidence SHA-256 changed for {key}.")
        if expected_size != actual_metadata.get("size_bytes"):
            raise BaselineTrainingError(f"Approval evidence byte size changed for {key}.")


def validate_record_matches_revalidation(
    final_candidate_record: Mapping[str, Any],
    approval_verification_record: Mapping[str, Any],
    artifacts: Mapping[str, Any],
    verification: Mapping[str, Any],
) -> None:
    """Tie the record to the freshly revalidated candidate, source, and evidence."""
    candidate_path = require_text(final_candidate_record.get("path"), "approval_record final_candidate path")
    actual_candidate_path = final_dataset.project_relative(artifacts["paths"]["directory"])
    if candidate_path != actual_candidate_path:
        raise BaselineTrainingError("Approval record references a different final candidate directory.")
    if final_candidate_record.get("final_candidate_version") != final_dataset.FINAL_CANDIDATE_VERSION:
        raise BaselineTrainingError("Approval record final candidate version is invalid.")
    if final_candidate_record.get("final_policy_version") != final_dataset.FINAL_POLICY_VERSION:
        raise BaselineTrainingError("Approval record final policy version is invalid.")

    policy = require_mapping(artifacts.get("policy"), "revalidated final candidate policy")
    assignment_fingerprint = require_sha256(
        final_candidate_record.get("assignment_fingerprint"),
        "approval_record final_candidate assignment_fingerprint",
    )
    evidence_fingerprint = require_sha256(
        final_candidate_record.get("evidence_fingerprint"),
        "approval_record final_candidate evidence_fingerprint",
    )
    if assignment_fingerprint != policy.get("assignment_fingerprint"):
        raise BaselineTrainingError("Approval record assignment fingerprint differs from the final candidate.")
    if evidence_fingerprint != policy.get("evidence_fingerprint"):
        raise BaselineTrainingError("Approval record evidence fingerprint differs from the final candidate.")
    validate_recorded_artifact_metadata(
        final_candidate_record.get("artifact_metadata"), artifacts.get("artifact_metadata", {})
    )

    recorded_snapshot = require_mapping(
        approval_verification_record.get("current_source_snapshot"),
        "approval_record current_source_snapshot",
    )
    current_snapshot = require_mapping(
        verification.get("current_source_snapshot"), "current source snapshot"
    )
    if recorded_snapshot != current_snapshot:
        raise BaselineTrainingError("Raw source snapshot differs from the snapshot approved for training.")

    recorded_inputs = require_mapping(
        approval_verification_record.get("current_input_metadata"),
        "approval_record current_input_metadata",
    )
    current_inputs = require_mapping(
        verification.get("current_input_metadata"), "current input metadata"
    )
    if recorded_inputs != current_inputs:
        raise BaselineTrainingError("Approval evidence metadata differs from the approved snapshot.")


def validate_training_inputs() -> ValidatedTrainingInputs:
    """Perform all immutable approval, raw-data, and evidence checks before training."""
    try:
        approval_dir = final_dataset.resolve_reports_artifact_path(
            APPROVAL_DIR, must_exist=True, directory=True
        )
        approval_record_path = final_dataset.resolve_reports_artifact_path(
            approval_dir / APPROVAL_RECORD_FILENAME, must_exist=True
        )
        manifest_path = final_dataset.resolve_reports_artifact_path(
            approval_dir / APPROVED_MANIFEST_FILENAME, must_exist=True
        )
        data_root = final_dataset.resolve_project_path(DATA_ROOT, must_exist=True, directory=True)
    except final_dataset.FinalDatasetError as exception:
        raise fail_from_final_dataset(exception) from exception

    record = read_json_object(approval_record_path, "approval_record.json")
    final_candidate_record, approval_verification_record, file_metadata = validate_approval_record(
        record, approval_record_path, manifest_path
    )
    final_candidate_path = Path(
        require_text(final_candidate_record.get("path"), "approval_record final_candidate path")
    )
    try:
        final_candidate_dir = final_dataset.resolve_reports_artifact_path(
            final_candidate_path, must_exist=True, directory=True
        )
        artifacts, _, verification = final_dataset.validate_candidate_for_approval(
            approval_validation_args(final_candidate_dir)
        )
    except final_dataset.FinalDatasetError as exception:
        raise fail_from_final_dataset(exception) from exception

    validate_record_matches_revalidation(
        final_candidate_record,
        approval_verification_record,
        artifacts,
        verification,
    )
    samples_by_bucket, manifest_rows = parse_approved_manifest(manifest_path, data_root)
    validate_manifest_matches_final_candidate(manifest_rows, artifacts)

    approval_integrity = {
        **file_metadata,
        "approval_status": record["approval_status"],
        "approval_version": record["approval_version"],
        "final_candidate_path": final_dataset.project_relative(final_candidate_dir),
        "final_assignment_fingerprint": artifacts["policy"]["assignment_fingerprint"],
        "evidence_fingerprint": artifacts["policy"]["evidence_fingerprint"],
        "current_source_snapshot": verification["current_source_snapshot"],
        "current_input_metadata": verification["current_input_metadata"],
        "bucket_counts": {
            bucket: len(samples_by_bucket[bucket]) for bucket in SPLITS
        } | {"Excluded": EXPECTED_BUCKET_COUNTS["Excluded"]},
    }
    return ValidatedTrainingInputs(
        approval_dir=approval_dir,
        approval_record_path=approval_record_path,
        approved_manifest_path=manifest_path,
        data_root=data_root,
        samples_by_bucket=samples_by_bucket,
        approval_integrity=approval_integrity,
    )


class ApprovedImageDataset(Dataset[tuple[Tensor, int, str]]):
    """Load only approved canonical images from one immutable assignment bucket."""

    def __init__(
        self,
        data_root: Path,
        samples: Sequence[ManifestSample],
        transform: transforms.Compose,
    ) -> None:
        self.data_root = data_root
        self.samples = tuple(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int, str]:
        sample = self.samples[index]
        image_path = self.data_root / Path(*PurePosixPath(sample.canonical_source_path).parts)
        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, sample.class_index, sample.canonical_source_path


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Build train-only conservative augmentation and deterministic validation transforms."""
    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(p=0.25),
            transforms.RandomRotation(
                degrees=5, interpolation=InterpolationMode.BILINEAR, fill=0
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    validation_transform = transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, validation_transform


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy inside each DataLoader worker deterministically."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def set_seed(seed: int) -> None:
    """Set deterministic seeds for this single-process training run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_data_loaders(
    inputs: ValidatedTrainingInputs, batch_size: int, num_workers: int
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    """Build loaders for Train and Validation only; Test remains untouched."""
    train_transform, validation_transform = build_transforms()
    train_dataset = ApprovedImageDataset(
        inputs.data_root, inputs.samples_by_bucket["Train"], train_transform
    )
    validation_dataset = ApprovedImageDataset(
        inputs.data_root, inputs.samples_by_bucket["Validation"], validation_transform
    )
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": seed_worker,
    }
    train_generator = torch.Generator().manual_seed(SEED)
    validation_generator = torch.Generator().manual_seed(SEED + 1)
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=train_generator,
        **common,
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        generator=validation_generator,
        **common,
    )
    return train_loader, validation_loader


def classification_metrics(targets: Sequence[int], predictions: Sequence[int]) -> dict[str, Any]:
    """Calculate accuracy and fixed-four-class macro F1 without test-set processing."""
    if len(targets) != len(predictions) or not targets:
        raise BaselineTrainingError("Classification metrics require equal non-empty targets and predictions.")
    class_metrics: list[dict[str, Any]] = []
    correct = sum(target == prediction for target, prediction in zip(targets, predictions))
    for class_index in range(len(CLASS_TO_INDEX)):
        true_positive = sum(
            target == class_index and prediction == class_index
            for target, prediction in zip(targets, predictions)
        )
        false_positive = sum(
            target != class_index and prediction == class_index
            for target, prediction in zip(targets, predictions)
        )
        false_negative = sum(
            target == class_index and prediction != class_index
            for target, prediction in zip(targets, predictions)
        )
        support = sum(target == class_index for target in targets)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        class_metrics.append(
            {
                "class_name": INDEX_TO_CLASS[class_index],
                "class_index": class_index,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    return {
        "accuracy": correct / len(targets),
        "macro_f1": sum(metric["f1"] for metric in class_metrics) / len(class_metrics),
        "class_metrics": class_metrics,
    }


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
    """Run one train or validation epoch with CUDA FP16 autocast."""
    is_training = optimizer is not None
    if is_training != (scaler is not None):
        raise BaselineTrainingError("Optimizer and GradScaler must be supplied together for training.")
    model.train(is_training)
    total_loss = 0.0
    total_samples = 0
    targets_all: list[int] = []
    predictions_all: list[int] = []
    prediction_rows: list[dict[str, Any]] = []

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for images, targets, source_paths in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if is_training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                logits = model(images)
                loss = criterion(logits, targets)
            if is_training:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            batch_size = targets.size(0)
            total_loss += loss.detach().item() * batch_size
            total_samples += batch_size
            probabilities = torch.softmax(logits.detach().float(), dim=1)
            predictions = probabilities.argmax(dim=1)
            target_values = targets.detach().cpu().tolist()
            prediction_values = predictions.detach().cpu().tolist()
            targets_all.extend(target_values)
            predictions_all.extend(prediction_values)
            if collect_predictions:
                probability_values = probabilities.detach().cpu().tolist()
                for source_path, target, prediction, probability in zip(
                    source_paths, target_values, prediction_values, probability_values
                ):
                    prediction_rows.append(
                        {
                            "canonical_source_path": source_path,
                            "true_class_name": INDEX_TO_CLASS[target],
                            "true_class_index": target,
                            "predicted_class_name": INDEX_TO_CLASS[prediction],
                            "predicted_class_index": prediction,
                            "is_correct": target == prediction,
                            **{
                                f"probability_{class_index}_{INDEX_TO_CLASS[class_index]}": probability[class_index]
                                for class_index in range(len(CLASS_TO_INDEX))
                            },
                        }
                    )

    if total_samples == 0:
        raise BaselineTrainingError("An epoch received no samples.")
    metrics = classification_metrics(targets_all, predictions_all)
    return {
        "loss": total_loss / total_samples,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "class_metrics": metrics["class_metrics"],
        "targets": targets_all,
        "predictions": predictions_all,
    }, prediction_rows


def build_model(device: torch.device) -> nn.Module:
    """Create ImageNet-pretrained ResNet18 with all layers enabled for fine-tuning."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_TO_INDEX))
    for parameter in model.parameters():
        parameter.requires_grad = True
    return model.to(device)


def checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_epoch: int,
    best_validation_macro_f1: float,
    epoch_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a self-contained checkpoint from the current training state."""
    return {
        "schema_version": "1.0",
        "model_name": "resnet18",
        "pretrained_weights": "ResNet18_Weights.IMAGENET1K_V1",
        "class_to_index": CLASS_TO_INDEX,
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_validation_macro_f1,
        "epoch_metrics": dict(epoch_metrics),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "grad_scaler_state_dict": scaler.state_dict(),
    }


def atomic_torch_save(payload: Mapping[str, Any], destination: Path) -> None:
    """Write a checkpoint atomically within this newly created output directory."""
    temporary = destination.with_name(f".{destination.name}.tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, destination)


def write_history(history: Sequence[Mapping[str, Any]], output_dir: Path) -> None:
    """Publish the complete epoch history atomically after each epoch."""
    final_dataset.csv_write(output_dir / "history.csv", HISTORY_FIELDS, history)


def write_predictions(predictions: Sequence[Mapping[str, Any]], output_dir: Path) -> None:
    """Write best-checkpoint validation predictions with explicit class probabilities."""
    final_dataset.csv_write(
        output_dir / "validation_predictions.csv",
        PREDICTION_FIELDS,
        sorted(predictions, key=lambda row: str(row["canonical_source_path"])),
    )


def plot_learning_curve(
    history: Sequence[Mapping[str, Any]],
    train_field: str,
    validation_field: str,
    title: str,
    y_label: str,
    output_path: Path,
) -> None:
    """Render one deterministic train/validation metric curve."""
    epochs = [int(row["epoch"]) for row in history]
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [float(row[train_field]) for row in history], marker="o", label="Train")
    plt.plot(epochs, [float(row[validation_field]) for row in history], marker="o", label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel(y_label)
    plt.title(title)
    plt.xticks(epochs)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_confusion_matrix(
    targets: Sequence[int], predictions: Sequence[int], output_path: Path
) -> None:
    """Render the best-checkpoint validation confusion matrix."""
    matrix = np.zeros((len(CLASS_TO_INDEX), len(CLASS_TO_INDEX)), dtype=int)
    for target, prediction in zip(targets, predictions):
        matrix[target, prediction] += 1
    labels = [INDEX_TO_CLASS[index] for index in range(len(CLASS_TO_INDEX))]
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Samples")
    axis.set_xticks(range(len(labels)), labels=labels, rotation=30, ha="right")
    axis.set_yticks(range(len(labels)), labels=labels)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title("Validation Confusion Matrix (Best Checkpoint)")
    threshold = matrix.max() / 2 if matrix.max() else 0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                str(matrix[row_index, column_index]),
                ha="center",
                va="center",
                color="white" if matrix[row_index, column_index] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_class_metrics(class_metrics: Sequence[Mapping[str, Any]], output_path: Path) -> None:
    """Render precision, recall, and F1 for the best validation checkpoint."""
    labels = [str(metric["class_name"]) for metric in class_metrics]
    positions = np.arange(len(labels))
    width = 0.24
    figure, axis = plt.subplots(figsize=(10, 5))
    for offset, field, label in (
        (-width, "precision", "Precision"),
        (0.0, "recall", "Recall"),
        (width, "f1", "F1"),
    ):
        axis.bar(positions + offset, [float(metric[field]) for metric in class_metrics], width, label=label)
    axis.set_xticks(positions, labels=labels, rotation=20, ha="right")
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Score")
    axis.set_title("Validation Class Metrics (Best Checkpoint)")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def write_visualizations(
    history: Sequence[Mapping[str, Any]], best_validation: Mapping[str, Any], output_dir: Path
) -> None:
    """Create all requested training and best-validation visual artifacts."""
    plot_learning_curve(
        history,
        "train_loss",
        "validation_loss",
        "Loss Curve",
        "Cross-Entropy Loss",
        output_dir / "loss_curve.png",
    )
    plot_learning_curve(
        history,
        "train_accuracy",
        "validation_accuracy",
        "Accuracy Curve",
        "Accuracy",
        output_dir / "accuracy_curve.png",
    )
    plot_learning_curve(
        history,
        "train_macro_f1",
        "validation_macro_f1",
        "Macro F1 Curve",
        "Macro F1",
        output_dir / "macro_f1_curve.png",
    )
    plot_confusion_matrix(
        best_validation["targets"],
        best_validation["predictions"],
        output_dir / "validation_confusion_matrix.png",
    )
    plot_class_metrics(
        best_validation["class_metrics"], output_dir / "validation_class_metrics.png"
    )


def require_cuda() -> torch.device:
    """Require the approved CUDA execution path rather than silently using CPU."""
    if not torch.cuda.is_available():
        raise BaselineTrainingError("CUDA is required for this FP16 ResNet18 baseline run.")
    return torch.device("cuda")


def resolve_new_output_dir(path: Path) -> Path:
    """Resolve a create-only output directory below reports/ without overwriting a run."""
    try:
        output_dir = final_dataset.resolve_reports_artifact_path(path, must_exist=False, directory=True)
    except final_dataset.FinalDatasetError as exception:
        raise fail_from_final_dataset(exception) from exception
    if output_dir.exists():
        raise BaselineTrainingError(
            f"Refusing to overwrite an existing training result directory: {output_dir}"
        )
    return output_dir


def create_output_dir(output_dir: Path) -> None:
    """Create the already-validated fresh output directory immediately before training."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        output_dir.mkdir()
    except FileExistsError as exception:
        raise BaselineTrainingError(
            f"Refusing to overwrite an existing training result directory: {output_dir}"
        ) from exception


def training_config(
    args: argparse.Namespace,
    inputs: ValidatedTrainingInputs,
    device: torch.device,
) -> dict[str, Any]:
    """Record fixed model, optimizer, transform, and input provenance settings."""
    return {
        "schema_version": "1.0",
        "created_at_utc": utc_now(),
        "seed": SEED,
        "device": {
            "type": device.type,
            "name": torch.cuda.get_device_name(device),
            "amp_dtype": "float16",
            "grad_scaler_enabled": True,
        },
        "model": {
            "architecture": "resnet18",
            "pretrained_weights": "ResNet18_Weights.IMAGENET1K_V1",
            "fine_tuning": "all_layers",
            "class_to_index": CLASS_TO_INDEX,
        },
        "data": {
            "raw_data_root": final_dataset.project_relative(inputs.data_root),
            "approval_directory": final_dataset.project_relative(inputs.approval_dir),
            "approval_integrity": inputs.approval_integrity,
            "image_mode": "RGB",
            "image_size": [224, 224],
            "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
            "train_augmentation": {
                "resize": [224, 224],
                "random_horizontal_flip_probability": 0.25,
                "random_rotation_degrees": 5,
            },
            "validation_transform": "Resize(224x224) + ToTensor + ImageNet normalization",
        },
        "training": {
            "epochs_requested": args.epochs,
            "epochs_maximum": 20,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": 1e-4,
            "optimizer": "AdamW",
            "loss": "CrossEntropyLoss",
            "early_stopping": {"monitor": "validation_macro_f1", "patience": 5},
            "num_workers": args.num_workers,
            "test_inference_or_evaluation_performed": False,
        },
    }


def validate_cli_arguments(args: argparse.Namespace) -> None:
    """Reject invalid training values before immutable input checks begin."""
    if not 1 <= args.epochs <= 20:
        raise BaselineTrainingError("--epochs must be between 1 and 20.")
    if args.batch_size <= 0:
        raise BaselineTrainingError("--batch-size must be positive.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise BaselineTrainingError("--learning-rate must be a positive finite value.")
    if args.num_workers < 0:
        raise BaselineTrainingError("--num-workers must be zero or greater.")


def train(args: argparse.Namespace) -> Path:
    """Run the approved Train/Validation workflow and leave Test untouched."""
    validate_cli_arguments(args)
    final_dataset.ensure_sagemaker_runtime()
    inputs = validate_training_inputs()
    output_dir = resolve_new_output_dir(args.output_dir)
    device = require_cuda()
    set_seed(SEED)
    train_loader, validation_loader = build_data_loaders(
        inputs, args.batch_size, args.num_workers
    )
    model = build_model(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    config = training_config(args, inputs, device)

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
        train_metrics, _ = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
        )
        validation_metrics, _ = run_epoch(model, validation_loader, criterion, device)
        torch.cuda.synchronize(device)
        epoch_duration_seconds = time.perf_counter() - epoch_started
        peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
        learning_rate = float(optimizer.param_groups[0]["lr"])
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
            best_validation_macro_f1 = validation_metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            atomic_torch_save(
                checkpoint_payload(
                    model,
                    optimizer,
                    scaler,
                    epoch,
                    best_epoch,
                    best_validation_macro_f1,
                    row,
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
                epoch,
                best_epoch,
                best_validation_macro_f1,
                row,
            ),
            output_dir / "last_model.pt",
        )
        write_history(history, output_dir)
        LOGGER.info(
            "Epoch %d/%d | train loss %.4f, acc %.4f, macro F1 %.4f | "
            "validation loss %.4f, acc %.4f, macro F1 %.4f | %.1fs | peak %.1f MiB",
            epoch,
            args.epochs,
            train_metrics["loss"],
            train_metrics["accuracy"],
            train_metrics["macro_f1"],
            validation_metrics["loss"],
            validation_metrics["accuracy"],
            validation_metrics["macro_f1"],
            epoch_duration_seconds,
            peak_gpu_memory_mb,
        )
        if epochs_without_improvement >= 5:
            stopped_early = True
            LOGGER.info("Early stopping after epoch %d; validation Macro F1 did not improve for 5 epochs.", epoch)
            break

    best_checkpoint = torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    best_validation, prediction_rows = run_epoch(
        model,
        validation_loader,
        criterion,
        device,
        collect_predictions=True,
    )
    write_predictions(prediction_rows, output_dir)
    write_visualizations(history, best_validation, output_dir)

    summary = {
        "schema_version": "1.0",
        "completed_at_utc": utc_now(),
        "status": "completed",
        "epochs_requested": args.epochs,
        "epochs_completed": len(history),
        "early_stopping": {
            "patience": 5,
            "stopped_early": stopped_early,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_validation_macro_f1,
        },
        "best_validation": {
            "loss": best_validation["loss"],
            "accuracy": best_validation["accuracy"],
            "macro_f1": best_validation["macro_f1"],
            "class_metrics": best_validation["class_metrics"],
        },
        "last_epoch": history[-1],
        "test_evaluation": {
            "performed": False,
            "reason": "Test inference and performance evaluation are outside this baseline training stage.",
        },
        "artifacts": [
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
        ],
    }
    final_dataset.json_write(output_dir / "training_summary.json", summary)
    return output_dir


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the intentionally small training-only CLI surface."""
    parser = argparse.ArgumentParser(
        description="Train an approved NeuroScope-AI ResNet18 baseline without evaluating Test."
    )
    parser.add_argument("--epochs", type=int, default=20, help="Maximum epochs, from 1 through 20.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training and validation batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="AdamW learning rate.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker count.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="New create-only directory below reports/ for this training run.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute exactly one approved Train/Validation baseline run."""
    configure_logging()
    args = parse_arguments(argv)
    try:
        output_dir = train(args)
    except (
        BaselineTrainingError,
        final_dataset.FinalDatasetError,
        OSError,
        ValueError,
        RuntimeError,
        csv.Error,
        json.JSONDecodeError,
    ) as exception:
        LOGGER.error("ResNet18 baseline training did not complete: %s", exception)
        return 2
    LOGGER.info("ResNet18 baseline training completed: %s", output_dir)
    LOGGER.info("Test inference and performance evaluation were not performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
