#!/usr/bin/env python3
"""Download NeuroScope AI MRI datasets from S3 in SageMaker only.

This script is intentionally limited to the SageMaker project directory
``/home/sagemaker-user/NeuroScope-AI``. It uses the SageMaker execution IAM role
through boto3's normal credential chain and never accepts or embeds AWS keys.

Remote S3 operations are limited to ListObjectsV2, HeadObject, and GetObject
through boto3's download_file helper. The script never modifies or deletes S3
objects. Locally, it preserves pre-existing destination entries, never extracts
the segmentation ZIP archive, and writes a JSON summary outside the data tree.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import boto3
from botocore.exceptions import BotoCoreError, ClientError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SAGEMAKER_PROJECT_ROOT = Path("/home/sagemaker-user/NeuroScope-AI")
DATA_ROOT = PROJECT_ROOT / "data" / "raw"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "download_summary.json"
DEFAULT_BUCKET = "aws-say3-dataset1"
DEFAULT_CLASSIFICATION_PREFIX = "brain-tumor-mri-4class/Brain Tumor(MRI)/"
DEFAULT_SEGMENTATION_PREFIX = "brain-tumor-mri-4class/brisc-mask-review/2026-11-21/"
SEGMENTATION_FILENAMES = (
    "verified_pairs.zip",
    "verified_pairs.csv",
    "review_summary.json",
    "README.md",
    "release_checksums.sha256",
)
S3_PAGE_SIZE = 1000
HASH_CHUNK_SIZE = 8 * 1024 * 1024
MAX_DOWNLOAD_ATTEMPTS = 3
DISK_SAFETY_BUFFER_BYTES = 1024 * 1024 * 1024
SHA256_MANIFEST_LINE = re.compile(r"^\s*([A-Fa-f0-9]{64})\s+\*?(.+?)\s*$")
SIMPLE_MD5_ETAG = re.compile(r"^[A-Fa-f0-9]{32}$")
SAGEMAKER_ENVIRONMENT_MARKERS = (
    "SAGEMAKER_APP_TYPE",
    "SAGEMAKER_INTERNAL_IMAGE_URI",
    "SAGEMAKER_SPACE_NAME",
    "SAGEMAKER_DOMAIN_ID",
    "SAGEMAKER_REGION",
    "SM_CURRENT_HOST",
)
READY_STATES = {
    "downloaded_verified",
    "downloaded_size_only",
    "skipped_existing_verified",
    "skipped_existing_size_only",
}
EXISTING_SKIP_STATES = {
    "skipped_existing_verified",
    "skipped_existing_size_only",
}
LOGGER = logging.getLogger("neuroscope.dataset_download")

JsonDict = dict[str, Any]


@dataclass
class DownloadItem:
    """One safe remote-object-to-local-file download mapping."""

    dataset: str
    key: str
    relative_key: str
    destination: Path
    size_bytes: int
    etag: str | None
    checksum_sha256: str | None = None
    server_side_encryption: str | None = None
    head_checked: bool = False
    manifest_sha256: str | None = None
    state: str = "pending"
    verification: str = "not_checked"
    attempts: int = 0
    bytes_written: int = 0
    temporary_path: Path | None = None
    error: JsonDict | None = None


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse local arguments only. No network operation occurs here."""
    parser = argparse.ArgumentParser(
        description=(
            "Download NeuroScope AI MRI datasets in SageMaker only. "
            "Existing data files are preserved and S3 is read-only."
        )
    )
    parser.add_argument("--bucket", default=DEFAULT_BUCKET, help="Source S3 bucket.")
    parser.add_argument(
        "--classification-prefix",
        default=DEFAULT_CLASSIFICATION_PREFIX,
        help="Classification dataset S3 prefix.",
    )
    parser.add_argument(
        "--segmentation-prefix",
        default=DEFAULT_SEGMENTATION_PREFIX,
        help="Segmentation validation S3 prefix.",
    )
    parser.add_argument(
        "--region",
        default=None,
        help="Optional AWS Region. Defaults to SageMaker/boto3 region resolution.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"Local JSON summary path (default: {DEFAULT_REPORT_PATH}).",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Console log level (default: INFO).",
    )
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    """Configure concise terminal logs without writing any log file."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def normalize_bucket(bucket: str) -> str:
    """Reject an empty bucket name before any AWS operation."""
    normalized = bucket.strip()
    if not normalized:
        raise ValueError("S3 bucket name must not be empty.")
    return normalized


def normalize_prefix(prefix: str) -> str:
    """Normalize one non-empty S3 prefix while preserving internal spaces."""
    normalized = prefix.strip().lstrip("/")
    if not normalized:
        raise ValueError("S3 prefix must not be empty.")
    return normalized if normalized.endswith("/") else f"{normalized}/"


def utc_now() -> str:
    """Return a JSON-safe UTC timestamp."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def format_bytes(size_bytes: int) -> str:
    """Format a byte count for reports and terminal summaries."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    value = float(size_bytes)
    for unit in ("KiB", "MiB", "GiB", "TiB", "PiB"):
        value /= 1024
        if value < 1024 or unit == "PiB":
            return f"{value:.2f} {unit}"
    return f"{size_bytes} B"


def project_relative(path: Path) -> str:
    """Return a report-safe path relative to this project whenever possible."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def is_within(root: Path, candidate: Path) -> bool:
    """Test whether a resolved path remains below a resolved root."""
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    return resolved_candidate == resolved_root or resolved_root in resolved_candidate.parents


def ensure_sagemaker_runtime() -> None:
    """Refuse to run from an unexpected project directory or non-SageMaker host."""
    actual_root = PROJECT_ROOT.resolve()
    expected_root = EXPECTED_SAGEMAKER_PROJECT_ROOT.resolve()
    if actual_root != expected_root:
        raise RuntimeError(
            "This downloader may only run from "
            f"{EXPECTED_SAGEMAKER_PROJECT_ROOT}; detected {actual_root}."
        )

    has_environment_marker = any(os.environ.get(name) for name in SAGEMAKER_ENVIRONMENT_MARKERS)
    if not has_environment_marker and not Path("/opt/ml").exists():
        raise RuntimeError(
            "SageMaker runtime markers were not found. Run this script from a "
            "SageMaker JupyterLab environment with its execution IAM role."
        )


def resolve_report_path(output_path: Path) -> Path:
    """Keep reports inside the project instead of allowing arbitrary local writes."""
    candidate = output_path.expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if not is_within(PROJECT_ROOT, resolved):
        raise ValueError("The report path must be inside the NeuroScope AI project.")
    return resolved


def safe_destination(dataset_root: Path, relative_key: str) -> Path:
    """Map a prefix-relative S3 key to a safe path below one dataset root."""
    remote_path = PurePosixPath(relative_key)
    parts = remote_path.parts
    if (
        not parts
        or remote_path.is_absolute()
        or any(part in {"", ".", ".."} for part in parts)
    ):
        raise ValueError(f"Unsafe prefix-relative S3 key: {relative_key!r}")

    destination = dataset_root.joinpath(*parts)
    if not is_within(dataset_root, destination):
        raise ValueError(f"S3 key escapes the local dataset root: {relative_key!r}")
    return destination


def assert_dataset_root_has_no_symlink(dataset_root: Path) -> None:
    """Prevent existing root components from redirecting a data download."""
    project_root = PROJECT_ROOT.resolve()
    if not is_within(project_root, dataset_root):
        raise ValueError("Dataset root must be inside the project root.")

    current = project_root
    for component in dataset_root.relative_to(project_root).parts:
        current /= component
        if current.is_symlink():
            raise RuntimeError(f"Refusing to write through symlinked path: {current}")


def assert_safe_destination_components(dataset_root: Path, destination: Path) -> None:
    """Reject symlinks in existing parent directories below the dataset root."""
    assert_dataset_root_has_no_symlink(dataset_root)
    if not is_within(dataset_root, destination):
        raise ValueError("Destination is outside the dataset root.")

    current = dataset_root
    for component in destination.parent.relative_to(dataset_root).parts:
        current /= component
        if current.is_symlink():
            raise RuntimeError(f"Refusing to write through symlinked path: {current}")


def prepare_destination_parent(dataset_root: Path, destination: Path) -> None:
    """Create only needed local directories after validating their containment."""
    assert_safe_destination_components(dataset_root, destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    assert_safe_destination_components(dataset_root, destination)


def local_entry_type(path: Path) -> str:
    """Classify a path without following a symlink, including dangling symlinks."""
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return "missing"
    if stat.S_ISLNK(mode):
        return "symlink"
    if stat.S_ISREG(mode):
        return "regular_file"
    if stat.S_ISDIR(mode):
        return "directory"
    return "other"


def file_size(path: Path) -> int:
    """Read the size of a known regular file without resolving it elsewhere."""
    return os.lstat(path).st_size


def hash_file(path: Path, algorithm: str) -> str:
    """Hash a local regular file incrementally instead of loading it into memory."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as source:
        while chunk := source.read(HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest().lower()


def exception_details(exception: Exception) -> JsonDict:
    """Extract non-secret diagnostics for reports and terminal logs."""
    details: JsonDict = {
        "error_type": exception.__class__.__name__,
        "message": str(exception),
    }
    if isinstance(exception, ClientError):
        error = exception.response.get("Error", {})
        metadata = exception.response.get("ResponseMetadata", {})
        details["aws_error_code"] = error.get("Code")
        details["request_id"] = metadata.get("RequestId")
    return details


def add_error(
    report: JsonDict,
    dataset: str,
    operation: str,
    message: str,
    *,
    exception: Exception | None = None,
    key: str | None = None,
) -> JsonDict:
    """Record an actionable error without including credentials or object content."""
    details: JsonDict = {
        "dataset": dataset,
        "operation": operation,
        "message": message,
    }
    if key is not None:
        details["key"] = key
    if exception is not None:
        details.update(exception_details(exception))
    report["errors"].append(details)
    LOGGER.error("%s [%s]: %s", operation, dataset, details["message"])
    return details


def add_anomaly(dataset_result: JsonDict, code: str, message: str, **details: Any) -> None:
    """Record a non-fatal condition that should be reviewed after the run."""
    anomaly: JsonDict = {"code": code, "message": message}
    if details:
        anomaly["details"] = details
    dataset_result["anomalies"].append(anomaly)


def new_dataset_result(name: str, prefix: str, destination_root: Path) -> JsonDict:
    """Create a consistent report container for one download target."""
    return {
        "name": name,
        "prefix": prefix,
        "destination_root": project_relative(destination_root),
        "source_listing": {
            "status": "not_started",
            "listing_complete": False,
            "pages_scanned": 0,
            "objects_listed": 0,
            "file_count": 0,
            "total_size_bytes": 0,
            "total_size_human_readable": "0 B",
        },
        "anomalies": [],
        "invalid_source_keys": [],
        "source_selection": {
            "requested_file_count": 0,
            "selected_file_count": 0,
            "selected_total_size_bytes": 0,
            "selected_total_size_human_readable": "0 B",
            "complete": False,
        },
        "items": [],
    }


def list_prefix(
    s3_client: Any,
    bucket: str,
    prefix: str,
    dataset_name: str,
    dataset_result: JsonDict,
    report: JsonDict,
) -> tuple[list[JsonDict], bool]:
    """Fully enumerate a prefix with ListObjectsV2 pagination before downloading."""
    records: list[JsonDict] = []
    pages_scanned = 0
    listing_exception: Exception | None = None

    try:
        paginator = s3_client.get_paginator("list_objects_v2")
        for page in paginator.paginate(
            Bucket=bucket,
            Prefix=prefix,
            PaginationConfig={"PageSize": S3_PAGE_SIZE},
        ):
            pages_scanned += 1
            for source in page.get("Contents", []):
                key = str(source.get("Key", ""))
                records.append(
                    {
                        "key": key,
                        "relative_key": key[len(prefix) :] if key.startswith(prefix) else key,
                        "size_bytes": int(source.get("Size", 0) or 0),
                        "etag": str(source.get("ETag", "")).strip('"') or None,
                        "is_directory_marker": key.endswith("/"),
                    }
                )
    except (ClientError, BotoCoreError) as exception:
        listing_exception = exception
    except Exception as exception:  # Preserve unexpected listing failures in the report.
        listing_exception = exception

    complete = listing_exception is None
    files = [record for record in records if not record["is_directory_marker"]]
    total_size_bytes = sum(record["size_bytes"] for record in files)
    dataset_result["source_listing"] = {
        "status": "success" if complete else ("partial" if pages_scanned else "failed"),
        "listing_complete": complete,
        "pages_scanned": pages_scanned,
        "objects_listed": len(records),
        "directory_markers_skipped": len(records) - len(files),
        "file_count": len(files),
        "total_size_bytes": total_size_bytes,
        "total_size_human_readable": format_bytes(total_size_bytes),
        "operation": "ListObjectsV2",
    }

    if listing_exception is not None:
        add_error(
            report,
            dataset_name,
            "ListObjectsV2 pagination",
            "The dataset prefix could not be listed completely; no files from this prefix will be downloaded.",
            exception=listing_exception,
        )
        add_anomaly(
            dataset_result,
            "incomplete_source_listing",
            "Download was skipped because the complete source inventory is unavailable.",
            pages_scanned=pages_scanned,
        )
    elif not files:
        add_anomaly(
            dataset_result,
            "no_source_files_found",
            "The prefix was accessible but did not contain non-directory objects.",
        )

    return files, complete


def make_item(
    dataset: str,
    source: JsonDict,
    destination_root: Path,
    dataset_result: JsonDict,
    report: JsonDict,
) -> DownloadItem | None:
    """Create one safe local mapping or report an unsafe remote key."""
    try:
        destination = safe_destination(destination_root, source["relative_key"])
    except ValueError as exception:
        dataset_result["invalid_source_keys"].append(source["key"])
        add_error(
            report,
            dataset,
            "Validate destination path",
            "The S3 key was rejected because it cannot map safely below the dataset root.",
            exception=exception,
            key=source["key"],
        )
        return None

    return DownloadItem(
        dataset=dataset,
        key=source["key"],
        relative_key=source["relative_key"],
        destination=destination,
        size_bytes=source["size_bytes"],
        etag=source["etag"],
    )


def build_classification_items(
    source_files: Iterable[JsonDict],
    dataset_result: JsonDict,
    report: JsonDict,
) -> list[DownloadItem]:
    """Map all classification files below Training/Testing without changing paths."""
    destination_root = DATA_ROOT / "classification"
    items: list[DownloadItem] = []
    for source in source_files:
        item = make_item(
            dataset="classification",
            source=source,
            destination_root=destination_root,
            dataset_result=dataset_result,
            report=report,
        )
        if item is not None:
            items.append(item)
    return items


def build_segmentation_items(
    source_files: Iterable[JsonDict],
    dataset_result: JsonDict,
    report: JsonDict,
) -> list[DownloadItem]:
    """Select only the requested ZIP archive and validation metadata files."""
    destination_root = DATA_ROOT / "segmentation"
    by_relative_key = {source["relative_key"]: source for source in source_files}
    requested = set(SEGMENTATION_FILENAMES)
    unexpected = sorted(key for key in by_relative_key if key not in requested)
    dataset_result["unselected_source_objects"] = unexpected
    if unexpected:
        add_anomaly(
            dataset_result,
            "unselected_segmentation_objects",
            "Objects outside the requested segmentation download set were not downloaded.",
            object_count=len(unexpected),
        )

    items: list[DownloadItem] = []
    for filename in SEGMENTATION_FILENAMES:
        source = by_relative_key.get(filename)
        if source is None:
            add_error(
                report,
                "segmentation",
                "Locate required source object",
                f"Required segmentation object is missing from the prefix: {filename}",
                key=filename,
            )
            continue
        item = make_item(
            dataset="segmentation",
            source=source,
            destination_root=destination_root,
            dataset_result=dataset_result,
            report=report,
        )
        if item is not None:
            items.append(item)
    return items


def set_source_selection(
    dataset_result: JsonDict,
    items: Iterable[DownloadItem],
    requested_file_count: int,
    complete: bool,
) -> None:
    """Record the subset of listed source files that this pipeline is expected to copy."""
    item_list = list(items)
    selected_total_size_bytes = sum(item.size_bytes for item in item_list)
    dataset_result["source_selection"] = {
        "requested_file_count": requested_file_count,
        "selected_file_count": len(item_list),
        "selected_total_size_bytes": selected_total_size_bytes,
        "selected_total_size_human_readable": format_bytes(selected_total_size_bytes),
        "complete": complete,
    }


def populate_remote_metadata(
    s3_client: Any,
    bucket: str,
    item: DownloadItem,
    report: JsonDict,
    dataset_result: JsonDict,
) -> None:
    """Read remote size and optional checksums with HeadObject before local writes."""
    response: JsonDict | None = None
    try:
        response = s3_client.head_object(
            Bucket=bucket,
            Key=item.key,
            ChecksumMode="ENABLED",
        )
    except ClientError as checksum_exception:
        try:
            response = s3_client.head_object(Bucket=bucket, Key=item.key)
        except (ClientError, BotoCoreError) as fallback_exception:
            item.state = "failed_remote_metadata"
            item.error = add_error(
                report,
                item.dataset,
                "HeadObject",
                "Remote metadata could not be read; the object will not be downloaded.",
                exception=fallback_exception,
                key=item.key,
            )
            return
        except Exception as fallback_exception:
            item.state = "failed_remote_metadata"
            item.error = add_error(
                report,
                item.dataset,
                "HeadObject",
                "Remote metadata could not be read; the object will not be downloaded.",
                exception=fallback_exception,
                key=item.key,
            )
            return
        add_anomaly(
            dataset_result,
            "checksum_mode_unavailable",
            "HeadObject succeeded without ChecksumMode; S3 checksum metadata may be unavailable.",
            key=item.key,
            initial_error_code=checksum_exception.response.get("Error", {}).get("Code"),
        )
    except Exception as exception:
        item.state = "failed_remote_metadata"
        item.error = add_error(
            report,
            item.dataset,
            "HeadObject",
            "Remote metadata could not be read; the object will not be downloaded.",
            exception=exception,
            key=item.key,
        )
        return

    assert response is not None
    remote_size_bytes = int(response.get("ContentLength", -1))
    if remote_size_bytes != item.size_bytes:
        item.state = "failed_source_changed"
        item.error = add_error(
            report,
            item.dataset,
            "Compare ListObjectsV2 and HeadObject metadata",
            "The remote object size changed during preflight; the object will not be downloaded.",
            key=item.key,
        )
        return

    item.head_checked = True
    item.etag = str(response.get("ETag", item.etag or "")).strip('"') or None
    item.server_side_encryption = response.get("ServerSideEncryption")
    checksum_sha256 = response.get("ChecksumSHA256")
    if checksum_sha256:
        try:
            base64.b64decode(str(checksum_sha256), validate=True)
        except (ValueError, binascii.Error) as exception:
            add_anomaly(
                dataset_result,
                "invalid_s3_checksum",
                "HeadObject returned an invalid ChecksumSHA256 value; it will not be used.",
                key=item.key,
                error_type=exception.__class__.__name__,
            )
        else:
            item.checksum_sha256 = str(checksum_sha256)


def integrity_reference(item: DownloadItem) -> tuple[str, str, str] | None:
    """Choose the strongest available checksum source for one object."""
    if item.manifest_sha256:
        return ("sha256", item.manifest_sha256.lower(), "release_checksums.sha256")

    if item.checksum_sha256:
        try:
            checksum = base64.b64decode(item.checksum_sha256, validate=True).hex()
        except (ValueError, binascii.Error):
            checksum = ""
        if checksum:
            return ("sha256", checksum.lower(), "S3 ChecksumSHA256")

    # ETags are not universal checksums. Use one only for an unencrypted,
    # single-part-looking object, and label the result accordingly.
    if (
        item.head_checked
        and item.server_side_encryption is None
        and item.etag
        and SIMPLE_MD5_ETAG.fullmatch(item.etag)
    ):
        return ("md5", item.etag.lower(), "single-part S3 ETag")
    return None


def evaluate_existing_file(item: DownloadItem, report: JsonDict) -> None:
    """Protect an existing destination and validate it before deciding to skip it."""
    entry_type = local_entry_type(item.destination)
    if entry_type == "missing":
        item.state = "pending_download"
        item.verification = "destination_missing"
        return

    if entry_type != "regular_file":
        item.state = "conflict_existing_non_regular"
        item.error = add_error(
            report,
            item.dataset,
            "Inspect existing destination",
            f"Destination exists as {entry_type}; it will not be replaced.",
            key=item.key,
        )
        return

    local_size_bytes = file_size(item.destination)
    if local_size_bytes != item.size_bytes:
        item.state = "conflict_existing_size_mismatch"
        item.error = add_error(
            report,
            item.dataset,
            "Verify existing destination size",
            "Destination size differs from the S3 object; it will not be replaced.",
            key=item.key,
        )
        return

    reference = integrity_reference(item)
    if reference is None:
        item.state = "skipped_existing_size_only"
        item.verification = "size_match_checksum_unavailable"
        return

    algorithm, expected_digest, source = reference
    try:
        actual_digest = hash_file(item.destination, algorithm)
    except OSError as exception:
        item.state = "failed_existing_hash"
        item.error = add_error(
            report,
            item.dataset,
            "Hash existing destination",
            "Existing destination could not be hashed; it will not be replaced.",
            exception=exception,
            key=item.key,
        )
        return

    if actual_digest != expected_digest:
        item.state = "conflict_existing_checksum_mismatch"
        item.error = add_error(
            report,
            item.dataset,
            "Verify existing destination checksum",
            f"Destination checksum differs from {source}; it will not be replaced.",
            key=item.key,
        )
        return

    item.state = "skipped_existing_verified"
    item.verification = f"verified_with_{source}_{algorithm}"


def verify_downloaded_file(item: DownloadItem, temporary_path: Path) -> tuple[bool, str]:
    """Verify a newly downloaded temporary file before it becomes a destination file."""
    if local_entry_type(temporary_path) != "regular_file":
        return False, "temporary_download_file_is_missing_or_not_regular"
    if file_size(temporary_path) != item.size_bytes:
        return False, "downloaded_size_does_not_match_source"

    reference = integrity_reference(item)
    if reference is None:
        return True, "size_verified_only_checksum_unavailable"

    algorithm, expected_digest, source = reference
    try:
        actual_digest = hash_file(temporary_path, algorithm)
    except OSError as exception:
        return False, f"unable_to_hash_temporary_download:{exception.__class__.__name__}"
    if actual_digest != expected_digest:
        return False, f"checksum_mismatch_against_{source}_{algorithm}"
    return True, f"verified_with_{source}_{algorithm}"


class FileProgress:
    """Print bounded per-file progress from boto3 transfer callbacks."""

    def __init__(self, label: str, total_size_bytes: int) -> None:
        self.label = label
        self.total_size_bytes = total_size_bytes
        self.transferred_bytes = 0
        self.next_percentage = 0
        self.lock = threading.Lock()

    def __call__(self, bytes_amount: int) -> None:
        with self.lock:
            self.transferred_bytes += bytes_amount
            if self.total_size_bytes <= 0:
                return
            percentage = min(100, int(self.transferred_bytes * 100 / self.total_size_bytes))
            if percentage < self.next_percentage and percentage != 100:
                return
            print(
                f"  {self.label}: {percentage}% "
                f"({format_bytes(min(self.transferred_bytes, self.total_size_bytes))}/"
                f"{format_bytes(self.total_size_bytes)})",
                flush=True,
            )
            self.next_percentage = (
                101 if percentage == 100 else ((percentage // 25) + 1) * 25
            )

    def finish(self) -> None:
        if self.total_size_bytes == 0:
            print(f"  {self.label}: 100% (0 B)", flush=True)


def transfer_item(
    s3_client: Any,
    bucket: str,
    item: DownloadItem,
    dataset_root: Path,
    report: JsonDict,
) -> None:
    """Download an absent file to a run-owned temp path, then publish without overwrite."""
    if item.state != "pending_download":
        return

    try:
        prepare_destination_parent(dataset_root, item.destination)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{item.destination.name}.",
            suffix=".part",
            dir=item.destination.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
    except OSError as exception:
        item.state = "failed_prepare_destination"
        item.error = add_error(
            report,
            item.dataset,
            "Prepare local destination",
            "A protected local destination directory could not be prepared.",
            exception=exception,
            key=item.key,
        )
        return
    except (RuntimeError, ValueError) as exception:
        item.state = "failed_prepare_destination"
        item.error = add_error(
            report,
            item.dataset,
            "Prepare local destination",
            "The local destination failed the safe-path checks.",
            exception=exception,
            key=item.key,
        )
        return

    item.temporary_path = temporary_path
    label = f"{item.dataset}: {item.relative_key}"
    for attempt in range(1, MAX_DOWNLOAD_ATTEMPTS + 1):
        item.attempts = attempt
        LOGGER.info("Downloading %s (attempt %s/%s)", label, attempt, MAX_DOWNLOAD_ATTEMPTS)
        progress = FileProgress(label, item.size_bytes)
        try:
            # boto3 download_file issues read-only GetObject requests to S3.
            s3_client.download_file(
                Bucket=bucket,
                Key=item.key,
                Filename=str(temporary_path),
                Callback=progress,
            )
            progress.finish()
        except (ClientError, BotoCoreError, OSError) as exception:
            if attempt < MAX_DOWNLOAD_ATTEMPTS:
                delay_seconds = 2 ** (attempt - 1)
                LOGGER.warning(
                    "Download attempt %s for %s failed; retrying in %s seconds.",
                    attempt,
                    item.key,
                    delay_seconds,
                )
                time.sleep(delay_seconds)
                continue
            item.state = "failed_download"
            item.error = add_error(
                report,
                item.dataset,
                "Download S3 object",
                "All download attempts failed; the partial temporary file was preserved.",
                exception=exception,
                key=item.key,
            )
            return
        except Exception as exception:  # Preserve unexpected transfer failures.
            if attempt < MAX_DOWNLOAD_ATTEMPTS:
                delay_seconds = 2 ** (attempt - 1)
                LOGGER.warning(
                    "Unexpected transfer failure for %s; retrying in %s seconds.",
                    item.key,
                    delay_seconds,
                )
                time.sleep(delay_seconds)
                continue
            item.state = "failed_download"
            item.error = add_error(
                report,
                item.dataset,
                "Download S3 object",
                "All download attempts failed; the partial temporary file was preserved.",
                exception=exception,
                key=item.key,
            )
            return

        try:
            item.bytes_written = file_size(temporary_path)
        except OSError as exception:
            item.state = "failed_download_validation"
            item.error = add_error(
                report,
                item.dataset,
                "Inspect temporary download",
                "The temporary download could not be inspected and was preserved.",
                exception=exception,
                key=item.key,
            )
            return

        is_valid, verification = verify_downloaded_file(item, temporary_path)
        if not is_valid:
            item.state = "failed_integrity_validation"
            item.verification = verification
            item.error = add_error(
                report,
                item.dataset,
                "Verify downloaded file",
                "The temporary download failed integrity validation and was preserved.",
                key=item.key,
            )
            return

        try:
            # Recheck before publishing. link() fails if a destination appeared
            # after preflight, so no pre-existing user file is replaced.
            assert_safe_destination_components(dataset_root, item.destination)
            os.link(temporary_path, item.destination)
        except FileExistsError as exception:
            item.state = "conflict_destination_appeared"
            item.error = add_error(
                report,
                item.dataset,
                "Publish verified download",
                "A destination appeared during transfer; neither file was overwritten.",
                exception=exception,
                key=item.key,
            )
            return
        except (OSError, RuntimeError, ValueError) as exception:
            item.state = "failed_publish_download"
            item.error = add_error(
                report,
                item.dataset,
                "Publish verified download",
                "The verified temporary download could not be published and was preserved.",
                exception=exception,
                key=item.key,
            )
            return

        try:
            temporary_path.unlink()
            item.temporary_path = None
        except OSError as exception:
            add_error(
                report,
                item.dataset,
                "Remove run-owned temporary download",
                "The verified destination was published, but its run-owned temporary hard link remains.",
                exception=exception,
                key=item.key,
            )

        item.state = (
            "downloaded_size_only"
            if verification == "size_verified_only_checksum_unavailable"
            else "downloaded_verified"
        )
        item.verification = verification
        return


def parse_checksum_manifest(path: Path) -> tuple[dict[str, str], dict[str, str], int]:
    """Parse standard sha256sum-style lines without following any manifest paths."""
    exact_entries: dict[str, str] = {}
    basename_entries: dict[str, str | None] = {}
    ignored_lines = 0

    with path.open("r", encoding="utf-8-sig") as manifest_file:
        for raw_line in manifest_file:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            match = SHA256_MANIFEST_LINE.match(line)
            if match is None:
                ignored_lines += 1
                continue

            digest, raw_name = match.groups()
            raw_name = raw_name.strip()
            if raw_name.startswith("./"):
                raw_name = raw_name[2:]
            manifest_path = PurePosixPath(raw_name)
            if (
                not manifest_path.parts
                or manifest_path.is_absolute()
                or any(part in {"", ".", ".."} for part in manifest_path.parts)
            ):
                ignored_lines += 1
                continue

            normalized_name = manifest_path.as_posix()
            normalized_digest = digest.lower()
            exact_entries[normalized_name] = normalized_digest
            basename = manifest_path.name
            if basename not in basename_entries:
                basename_entries[basename] = normalized_digest
            elif basename_entries[basename] != normalized_digest:
                basename_entries[basename] = None

    return exact_entries, {
        basename: digest
        for basename, digest in basename_entries.items()
        if digest is not None
    }, ignored_lines


def apply_manifest_checksums(
    items: Iterable[DownloadItem],
    exact_entries: dict[str, str],
    basename_entries: dict[str, str],
) -> int:
    """Attach expected SHA-256 values from the local release manifest to target files."""
    attached = 0
    for item in items:
        digest = exact_entries.get(item.relative_key)
        if digest is None:
            digest = basename_entries.get(PurePosixPath(item.relative_key).name)
        if digest is not None:
            item.manifest_sha256 = digest
            attached += 1
    return attached


def item_is_ready_for_manifest(path: Path, state: str) -> bool:
    """Ensure the local checksum manifest is a regular file before reading it."""
    return state in READY_STATES and local_entry_type(path) == "regular_file"


def load_release_checksums(
    manifest_item: DownloadItem | None,
    segmentation_items: Iterable[DownloadItem],
    report: JsonDict,
    segmentation_result: JsonDict,
) -> None:
    """Read and apply release checksums after the manifest is safely present locally."""
    manifest_report: JsonDict = {
        "filename": "release_checksums.sha256",
        "status": "not_available",
        "entries": 0,
        "checksums_attached": 0,
    }
    segmentation_result["checksum_manifest"] = manifest_report

    if manifest_item is None:
        manifest_report["status"] = "missing_from_source"
        return
    if not item_is_ready_for_manifest(manifest_item.destination, manifest_item.state):
        manifest_report["status"] = "not_available_after_download"
        return

    try:
        exact_entries, basename_entries, ignored_lines = parse_checksum_manifest(
            manifest_item.destination
        )
    except (OSError, UnicodeDecodeError) as exception:
        manifest_report["status"] = "parse_failed"
        add_error(
            report,
            "segmentation",
            "Parse release_checksums.sha256",
            "The checksum manifest could not be parsed.",
            exception=exception,
            key=manifest_item.key,
        )
        return

    attached = apply_manifest_checksums(segmentation_items, exact_entries, basename_entries)
    manifest_report.update(
        {
            "status": "parsed",
            "entries": len(exact_entries),
            "ignored_lines": ignored_lines,
            "checksums_attached": attached,
        }
    )
    if ignored_lines:
        add_anomaly(
            segmentation_result,
            "ignored_checksum_manifest_lines",
            "Some checksum-manifest lines did not use the expected sha256sum format.",
            line_count=ignored_lines,
        )

    # Re-check pre-existing segmentation files against a stronger manifest hash.
    for item in segmentation_items:
        if item is manifest_item or item.manifest_sha256 is None:
            continue
        if item.state in EXISTING_SKIP_STATES:
            item.state = "pending"
            evaluate_existing_file(item, report)


def item_to_report(item: DownloadItem) -> JsonDict:
    """Serialize an item without recording file content or credentials."""
    return {
        "key": item.key,
        "relative_key": item.relative_key,
        "local_path": project_relative(item.destination),
        "source_size_bytes": item.size_bytes,
        "source_size_human_readable": format_bytes(item.size_bytes),
        "state": item.state,
        "verification": item.verification,
        "attempts": item.attempts,
        "bytes_written": item.bytes_written,
        "temporary_path": (
            project_relative(item.temporary_path) if item.temporary_path is not None else None
        ),
        "error": item.error,
    }


def summarize_dataset(
    dataset_result: JsonDict,
    items: Iterable[DownloadItem],
    report: JsonDict,
) -> None:
    """Verify final file counts and byte totals for successfully ready destinations."""
    item_list = list(items)
    ready_items: list[DownloadItem] = []
    post_transfer_mismatches: list[str] = []

    for item in item_list:
        if item.state not in READY_STATES:
            continue
        if local_entry_type(item.destination) != "regular_file" or file_size(item.destination) != item.size_bytes:
            post_transfer_mismatches.append(item.key)
            add_error(
                report,
                item.dataset,
                "Final destination size verification",
                "A completed or skipped destination is no longer a regular file with the expected size.",
                key=item.key,
            )
            continue
        ready_items.append(item)

    outcome_counts: dict[str, int] = {}
    outcome_bytes: dict[str, int] = {}
    for item in item_list:
        outcome_counts[item.state] = outcome_counts.get(item.state, 0) + 1
        outcome_bytes[item.state] = outcome_bytes.get(item.state, 0) + item.size_bytes

    source_listing = dataset_result["source_listing"]
    source_selection = dataset_result["source_selection"]
    verified_bytes = sum(item.size_bytes for item in ready_items)
    requested_file_count = int(source_selection["requested_file_count"])
    selected_file_count = int(source_selection["selected_file_count"])
    selected_total_bytes = int(source_selection["selected_total_size_bytes"])
    all_expected_ready = (
        source_listing["listing_complete"]
        and source_selection["complete"]
        and not dataset_result["invalid_source_keys"]
        and len(item_list) == requested_file_count
        and len(ready_items) == requested_file_count
        and verified_bytes == selected_total_bytes
        and not post_transfer_mismatches
    )

    dataset_result["transfer_summary"] = {
        "requested_source_file_count": requested_file_count,
        "selected_source_file_count": selected_file_count,
        "selected_source_size_bytes": selected_total_bytes,
        "selected_source_size_human_readable": format_bytes(selected_total_bytes),
        "ready_destination_file_count": len(ready_items),
        "ready_destination_size_bytes": verified_bytes,
        "ready_destination_size_human_readable": format_bytes(verified_bytes),
        "downloaded_file_count": sum(
            1 for item in item_list if item.state.startswith("downloaded_")
        ),
        "skipped_existing_file_count": sum(
            1 for item in item_list if item.state.startswith("skipped_existing_")
        ),
        "checksum_verified_file_count": sum(
            1 for item in item_list if item.state.endswith("_verified")
        ),
        "size_only_verified_file_count": sum(
            1 for item in item_list if item.state.endswith("_size_only")
        ),
        "outcome_counts": outcome_counts,
        "outcome_size_bytes": outcome_bytes,
        "all_expected_files_present_with_expected_size": all_expected_ready,
    }
    dataset_result["items"] = [item_to_report(item) for item in item_list]


def collect_anomalies(datasets: dict[str, JsonDict]) -> list[JsonDict]:
    """Create a top-level view of all non-fatal findings by dataset."""
    findings: list[JsonDict] = []
    for dataset_name, dataset_result in datasets.items():
        for anomaly in dataset_result["anomalies"]:
            findings.append({"dataset": dataset_name, **anomaly})
    return findings


def evaluate_disk_capacity(items: Iterable[DownloadItem], report: JsonDict) -> bool:
    """Ensure the missing-file transfer plan fits before any new data is written."""
    pending_items = [item for item in items if item.state == "pending_download"]
    required_bytes = sum(item.size_bytes for item in pending_items)
    free_bytes = shutil.disk_usage(PROJECT_ROOT).free
    required_with_buffer = required_bytes + (DISK_SAFETY_BUFFER_BYTES if required_bytes else 0)
    report["disk_preflight"] = {
        "free_bytes": free_bytes,
        "free_human_readable": format_bytes(free_bytes),
        "planned_download_bytes": required_bytes,
        "planned_download_human_readable": format_bytes(required_bytes),
        "safety_buffer_bytes": DISK_SAFETY_BUFFER_BYTES if required_bytes else 0,
        "safety_buffer_human_readable": format_bytes(
            DISK_SAFETY_BUFFER_BYTES if required_bytes else 0
        ),
        "sufficient": free_bytes >= required_with_buffer,
    }
    if free_bytes >= required_with_buffer:
        return True

    add_error(
        report,
        "local_storage",
        "Disk capacity preflight",
        "Insufficient free space for the planned downloads plus the safety buffer; no pending files were downloaded.",
    )
    for item in pending_items:
        item.state = "not_started_insufficient_space"
        item.verification = "not_started_due_to_disk_capacity"
    return False


def create_report(args: argparse.Namespace, report_path: Path) -> JsonDict:
    """Build and execute the download plan after local SageMaker safety checks."""
    bucket = normalize_bucket(args.bucket)
    classification_prefix = normalize_prefix(args.classification_prefix)
    segmentation_prefix = normalize_prefix(args.segmentation_prefix)
    classification_root = DATA_ROOT / "classification"
    segmentation_root = DATA_ROOT / "segmentation"
    classification_result = new_dataset_result(
        "classification", classification_prefix, classification_root
    )
    segmentation_result = new_dataset_result(
        "segmentation", segmentation_prefix, segmentation_root
    )
    report: JsonDict = {
        "schema_version": "1.0",
        "generated_at_utc": utc_now(),
        "inputs": {
            "bucket": bucket,
            "classification_prefix": classification_prefix,
            "segmentation_prefix": segmentation_prefix,
            "region": args.region,
            "classification_destination": project_relative(classification_root),
            "segmentation_destination": project_relative(segmentation_root),
            "report_path": project_relative(report_path),
        },
        "execution_scope": {
            "sagemaker_only": True,
            "expected_project_root": str(EXPECTED_SAGEMAKER_PROJECT_ROOT),
            "credential_expectation": (
                "boto3 default credential resolution in SageMaker using the execution IAM role; "
                "no access key, secret key, session token, or local profile is configured by this script."
            ),
            "s3_operations": ["ListObjectsV2", "HeadObject", "GetObject via download_file"],
            "s3_write_or_delete_operation_performed": False,
            "zip_extraction_performed": False,
            "image_preprocessing_performed": False,
            "model_training_performed": False,
        },
        "datasets": {
            "classification": classification_result,
            "segmentation": segmentation_result,
        },
        "errors": [],
        "anomalies": [],
        "disk_preflight": None,
    }

    try:
        # No profile or credential arguments are supplied. In the intended
        # SageMaker runtime, boto3 receives temporary execution-role credentials.
        session = boto3.Session()
        s3_client = session.client("s3", region_name=args.region)
    except Exception as exception:
        add_error(
            report,
            "connection",
            "Create S3 client",
            "The S3 client could not be created; no dataset files were downloaded.",
            exception=exception,
        )
        report["anomalies"] = collect_anomalies(report["datasets"])
        report["completed_at_utc"] = utc_now()
        return report

    classification_source, classification_complete = list_prefix(
        s3_client,
        bucket,
        classification_prefix,
        "classification",
        classification_result,
        report,
    )
    segmentation_source, segmentation_complete = list_prefix(
        s3_client,
        bucket,
        segmentation_prefix,
        "segmentation",
        segmentation_result,
        report,
    )

    classification_items = (
        build_classification_items(classification_source, classification_result, report)
        if classification_complete
        else []
    )
    segmentation_items = (
        build_segmentation_items(segmentation_source, segmentation_result, report)
        if segmentation_complete
        else []
    )
    set_source_selection(
        classification_result,
        classification_items,
        requested_file_count=classification_result["source_listing"]["file_count"],
        complete=(
            classification_complete
            and len(classification_items) == classification_result["source_listing"]["file_count"]
            and not classification_result["invalid_source_keys"]
        ),
    )
    set_source_selection(
        segmentation_result,
        segmentation_items,
        requested_file_count=len(SEGMENTATION_FILENAMES),
        complete=(
            segmentation_complete
            and len(segmentation_items) == len(SEGMENTATION_FILENAMES)
            and not segmentation_result["invalid_source_keys"]
        ),
    )
    all_items = classification_items + segmentation_items

    for item in all_items:
        result = classification_result if item.dataset == "classification" else segmentation_result
        populate_remote_metadata(s3_client, bucket, item, report, result)
        if item.state == "pending":
            evaluate_existing_file(item, report)

    can_download = evaluate_disk_capacity(all_items, report)
    manifest_item = next(
        (item for item in segmentation_items if item.relative_key == "release_checksums.sha256"),
        None,
    )

    if can_download:
        if manifest_item is not None:
            transfer_item(s3_client, bucket, manifest_item, segmentation_root, report)
        load_release_checksums(manifest_item, segmentation_items, report, segmentation_result)

        # A manifest can reveal that an existing same-size segmentation file is
        # corrupted. Recalculate capacity if a concurrent change created new work.
        can_download = evaluate_disk_capacity(all_items, report)
        if can_download:
            for item in classification_items:
                transfer_item(s3_client, bucket, item, classification_root, report)
            for item in segmentation_items:
                if item is manifest_item:
                    continue
                transfer_item(s3_client, bucket, item, segmentation_root, report)

    summarize_dataset(classification_result, classification_items, report)
    summarize_dataset(segmentation_result, segmentation_items, report)
    report["anomalies"] = collect_anomalies(report["datasets"])
    report["completed_at_utc"] = utc_now()
    return report


def write_report(report: JsonDict, report_path: Path) -> Path:
    """Write the local download summary atomically using a report-specific temp file."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = report_path.with_name(f"{report_path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, ensure_ascii=False, indent=2)
        report_file.write("\n")
    temporary_path.replace(report_path)
    return report_path


def print_terminal_summary(report: JsonDict, report_path: Path) -> None:
    """Print primary download outcomes without dumping data or checksum contents."""
    print("NeuroScope AI MRI Dataset Download")
    print(f"Bucket: {report['inputs']['bucket']}")
    print("Mode: SageMaker-only download; S3 source objects are never modified or deleted.")

    for label, dataset_name in (("Classification", "classification"), ("Segmentation", "segmentation")):
        dataset = report["datasets"][dataset_name]
        listing = dataset["source_listing"]
        summary = dataset.get("transfer_summary", {})
        print(f"\n{label}")
        print(
            f"  Source listing: {listing['status']} "
            f"(files={listing['file_count']}, size={listing['total_size_human_readable']})"
        )
        print(
            f"  Ready locally: {summary.get('ready_destination_file_count', 0)} files, "
            f"{summary.get('ready_destination_size_human_readable', '0 B')}"
        )
        print(
            "  Complete by source count and size: "
            f"{summary.get('all_expected_files_present_with_expected_size', False)}"
        )

    disk = report.get("disk_preflight")
    if disk:
        print(
            f"\nDisk preflight: sufficient={disk['sufficient']} "
            f"(planned={disk['planned_download_human_readable']}, "
            f"free={disk['free_human_readable']})"
        )

    if report["anomalies"]:
        print(f"\nAnomalies requiring review: {len(report['anomalies'])}")
    if report["errors"]:
        print(f"Errors: {len(report['errors'])}")
    print(f"JSON report: {report_path}")


def main(argv: list[str] | None = None) -> int:
    """Run the SageMaker-only download workflow when invoked as a script."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)

    try:
        ensure_sagemaker_runtime()
        report_path = resolve_report_path(args.output)
        report = create_report(args, report_path)
    except (RuntimeError, ValueError) as exception:
        LOGGER.error("Local safety check failed: %s", exception)
        return 2

    try:
        written_report_path = write_report(report, report_path)
    except OSError as exception:
        LOGGER.error("Could not write download summary: %s", exception)
        return 2

    print_terminal_summary(report, written_report_path)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
