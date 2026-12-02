"""Read-only sample and Phase 12--14 artifact catalogs."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

from .errors import CatalogUnavailableError, SampleNotFoundError
from .inference_imports import phase12_module, segmentation_eda
from .schemas import SCHEMA_VERSION
from .settings import BackendSettings


@dataclass(frozen=True)
class SampleRecord:
    sample: Any
    image_path: Path | None
    mask_path: Path | None

    @property
    def sample_id(self) -> str:
        return str(self.sample.sample_id)

    @property
    def image_available(self) -> bool:
        return self.image_path is not None

    @property
    def mask_available(self) -> bool:
        return self.mask_path is not None

    def public(self) -> dict[str, Any]:
        split = str(self.sample.split)
        return {
            "sample_id": self.sample_id,
            "class_label": str(self.sample.class_label),
            "split": split,
            "width": int(self.sample.width),
            "height": int(self.sample.height),
            "foreground_pixels": int(self.sample.foreground_pixels),
            "foreground_fraction": float(self.sample.foreground_fraction),
            "ground_truth_available": bool(self.mask_available),
            "image_available": bool(self.image_available),
            "mask_available": bool(self.mask_available),
            "inference_supported": split == "Test" and bool(self.image_available),
        }


class SampleCatalog:
    """Load the approved segmentation manifest only when a sample is requested."""

    def __init__(self, settings: BackendSettings) -> None:
        self.settings = settings
        self._records: dict[str, SampleRecord] = {}
        self._loaded = False
        self._error: str | None = None

    @property
    def available(self) -> bool:
        self._ensure_loaded()
        return self._loaded and not self._error

    @property
    def error(self) -> str | None:
        self._ensure_loaded()
        return self._error

    def _ensure_loaded(self) -> None:
        if self._loaded or self._error is not None:
            return
        try:
            context = phase12_module.load_manifest_context(self.settings.manifest_dir)
            records: dict[str, SampleRecord] = {}
            for split in ("Train", "Validation", "Test"):
                for sample in context.samples_by_split.get(split, ()):
                    if sample.sample_id in records:
                        raise ValueError("manifest repeats a sample_id")
                    image_path: Path | None = None
                    mask_path: Path | None = None
                    try:
                        image_candidate = segmentation_eda.resolve_pair_asset(
                            self.settings.pairs_dir, sample.image_path, "segmentation_image_path"
                        )
                        mask_candidate = segmentation_eda.resolve_pair_asset(
                            self.settings.pairs_dir, sample.mask_path, "segmentation_mask_path"
                        )
                        if image_candidate.is_file() and not image_candidate.is_symlink():
                            image_path = image_candidate
                        if mask_candidate.is_file() and not mask_candidate.is_symlink():
                            mask_path = mask_candidate
                    except Exception:
                        # The manifest remains useful for listing metadata even
                        # when the ignored dataset is not mounted locally.
                        image_path = None
                        mask_path = None
                    records[str(sample.sample_id)] = SampleRecord(sample, image_path, mask_path)
            if not records:
                raise ValueError("approved manifest contains no samples")
            self._records = dict(sorted(records.items()))
            self._loaded = True
        except Exception as exception:
            self._error = f"approved segmentation manifest unavailable ({exception.__class__.__name__})"

    def list(self, *, split: str = "Test", offset: int = 0, limit: int = 50) -> tuple[list[SampleRecord], int]:
        self._ensure_loaded()
        if self._error is not None:
            return [], 0
        normalized = str(split).strip().casefold()
        if normalized not in {"all", "train", "validation", "test"}:
            return [], 0
        rows = list(self._records.values())
        if normalized != "all":
            rows = [row for row in rows if str(row.sample.split).casefold() == normalized]
        total = len(rows)
        return rows[offset : offset + limit], total

    def get(self, sample_id: str) -> SampleRecord:
        if not isinstance(sample_id, str) or not sample_id.strip() or "\x00" in sample_id or "/" in sample_id or "\\" in sample_id or ".." in sample_id:
            raise SampleNotFoundError("invalid sample_id", code="invalid_sample_id")
        self._ensure_loaded()
        if self._error is not None:
            raise CatalogUnavailableError(
                "Approved segmentation samples are unavailable. Mount the Phase 15 manifest and processed pairs.",
                details={"catalog_error": self._error},
            )
        record = self._records.get(sample_id)
        if record is None:
            raise SampleNotFoundError(f"Unknown sample_id: {sample_id}")
        return record


@dataclass(frozen=True)
class _ArtifactSpec:
    artifact_id: str
    phase: str
    root: Path
    summary_filename: str
    integrity_filename: str = "evaluation_integrity_checks.json"
    capabilities: Mapping[str, tuple[str, ...]] = ()


class ResearchArtifactsCatalog:
    """Validate and describe existing reports without copying or mutating them."""

    _CAPABILITIES: Mapping[str, Mapping[str, tuple[str, ...]]] = {
        "final_segmentation": {
            "final_segmentation_performance": (
                "final_test_summary.json",
                "overall_metrics.csv",
                "per_image_metrics.csv",
            ),
            "classwise_performance": ("classwise_metrics.csv",),
            "sizewise_performance": ("sizewise_metrics.csv",),
            "failure_cases": ("failure_cases.csv",),
            "mri_galleries": ("galleries/",),
        },
        "uncertainty": {
            "uncertainty_analysis": ("web_assets/uncertainty_summary.json", "per_image_uncertainty.csv"),
            "calibration_analysis": ("web_assets/calibration.json", "calibration_metrics.csv", "calibration_bins.csv"),
            "risk_coverage_analysis": ("web_assets/risk_coverage.json", "risk_coverage.csv"),
            "mri_galleries": ("web_assets/gallery_manifest.json", "galleries/"),
        },
        "robustness": {
            "robustness_analysis": ("web_assets/robustness_summary.json", "corruption_severity_metrics.csv"),
            "classwise_robustness": ("web_assets/classwise_results.json", "classwise_robustness.csv"),
            "sizewise_robustness": ("web_assets/sizewise_results.json", "sizewise_robustness.csv"),
            "failure_cases": ("web_assets/gallery_manifest.json", "robustness_failure_cases.csv"),
            "mri_galleries": ("web_assets/gallery_manifest.json", "galleries/"),
        },
    }

    _RESOURCE_FILES: Mapping[str, tuple[str, ...]] = {
        "final_segmentation": (
            "final_test_config.json",
            "final_test_summary.json",
            "overall_metrics.csv",
            "classwise_metrics.csv",
            "sizewise_metrics.csv",
            "per_image_metrics.csv",
            "boundary_metrics.csv",
            "bootstrap_confidence_intervals.csv",
            "validation_test_comparison.csv",
            "failure_cases.csv",
            "galleries/gallery_manifest.csv",
        ),
        "uncertainty": (
            "uncertainty_config.json",
            "uncertainty_summary.json",
            "per_image_uncertainty.csv",
            "classwise_uncertainty.csv",
            "sizewise_uncertainty.csv",
            "class_size_uncertainty.csv",
            "calibration_metrics.csv",
            "calibration_bins.csv",
            "uncertainty_performance_correlations.csv",
            "risk_coverage.csv",
            "error_detection_metrics.csv",
        ),
        "robustness": (
            "robustness_config.json",
            "robustness_summary.json",
            "corruption_protocol.json",
            "per_image_robustness.csv",
            "corruption_severity_metrics.csv",
            "classwise_robustness.csv",
            "sizewise_robustness.csv",
            "class_corruption_metrics.csv",
            "size_corruption_metrics.csv",
            "prediction_stability.csv",
            "uncertainty_degradation.csv",
            "robustness_failure_cases.csv",
        ),
    }

    def __init__(self, settings: BackendSettings) -> None:
        self.settings = settings
        self._specs = (
            _ArtifactSpec(
                "final_segmentation",
                "Phase 12",
                settings.phase12_output_dir,
                "final_test_summary.json",
                capabilities=self._CAPABILITIES["final_segmentation"],
            ),
            _ArtifactSpec(
                "uncertainty",
                "Phase 13",
                settings.phase13_output_dir,
                "uncertainty_summary.json",
                capabilities=self._CAPABILITIES["uncertainty"],
            ),
            _ArtifactSpec(
                "robustness",
                "Phase 14",
                settings.phase14_output_dir,
                "robustness_summary.json",
                capabilities=self._CAPABILITIES["robustness"],
            ),
        )

    @staticmethod
    def _safe_relative(reference: str) -> str:
        raw = PurePosixPath(reference)
        if raw.is_absolute() or not raw.parts or any(part in {"", ".", ".."} for part in raw.parts):
            raise ValueError("unsafe artifact reference")
        return raw.as_posix()

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        text = path.read_text(encoding="utf-8")
        payload = json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        if not isinstance(payload, dict):
            raise ValueError("artifact JSON must be an object")
        return payload

    @classmethod
    def _artifact_file_available(cls, root: Path, reference: str) -> bool:
        normalized = cls._safe_relative(reference.rstrip("/"))
        candidate = (root / Path(*PurePosixPath(normalized).parts)).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            return False
        if reference.endswith("/"):
            return candidate.is_dir() and not candidate.is_symlink()
        return candidate.is_file() and not candidate.is_symlink()

    def _describe(self, spec: _ArtifactSpec) -> dict[str, Any]:
        base: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "artifact_id": spec.artifact_id,
            "phase": spec.phase,
            "report_version": None,
            "status": None,
            "available": False,
            "integrity_pass": None,
            "capabilities": {name: list(refs) for name, refs in spec.capabilities.items()},
            "asset_manifest": None,
            "limitations": [
                "Research artifacts are exposed read-only and are not recomputed by an API request.",
                "Missing bundles remain unavailable; no metric or image is synthesized.",
            ],
            "error": None,
        }
        root = spec.root
        if root.is_symlink() or not root.is_dir():
            base["error"] = "configured research bundle is unavailable"
            return base
        try:
            summary = self._read_json(root / spec.summary_filename)
            integrity_path = root / spec.integrity_filename
            integrity = self._read_json(integrity_path) if integrity_path.is_file() and not integrity_path.is_symlink() else {}
            base["report_version"] = summary.get("report_version")
            base["status"] = summary.get("status")
            base["integrity_pass"] = integrity.get("overall_pass") if "overall_pass" in integrity else summary.get("integrity_checks_pass")
            asset_path = root / "web_assets" / "asset_manifest.json"
            if asset_path.is_file() and not asset_path.is_symlink():
                asset_manifest = self._read_json(asset_path)
                assets = asset_manifest.get("assets", [])
                if not isinstance(assets, list) or any(not isinstance(item, str) for item in assets):
                    raise ValueError("asset manifest assets must be text references")
                for item in assets:
                    self._safe_relative(item)
                    if not self._artifact_file_available(root / "web_assets", item):
                        raise ValueError("asset manifest references a missing file")
                base["asset_manifest"] = asset_manifest
            missing = [
                ref
                for refs in spec.capabilities.values()
                for ref in refs
                if not self._artifact_file_available(root, ref)
            ]
            base["available"] = not missing and base["integrity_pass"] is not False
            if missing:
                base["error"] = "research bundle is incomplete"
        except (OSError, ValueError, json.JSONDecodeError):
            base["error"] = "research bundle is missing, malformed, or unsafe"
        return base

    def resource_path(self, artifact_id: str, reference: str) -> Path:
        """Resolve one allowlisted read-only bundle resource.

        The endpoint deliberately exposes data tables and approved figure/gallery
        directories only. Checkpoint, prediction archive, and arbitrary path
        access are never part of this allowlist.
        """
        spec = next((item for item in self._specs if item.artifact_id == artifact_id), None)
        if spec is None:
            raise SampleNotFoundError(f"Unknown research artifact_id: {artifact_id}", code="artifact_not_found")
        if spec.root.is_symlink() or not spec.root.is_dir():
            raise CatalogUnavailableError("configured research bundle is unavailable", code="artifact_unavailable")
        try:
            normalized = self._safe_relative(reference)
        except ValueError as exception:
            raise SampleNotFoundError("invalid artifact resource", code="artifact_resource_not_found") from exception

        allowed = set(self._RESOURCE_FILES.get(artifact_id, ()))
        allowed.add(spec.summary_filename)
        allowed.add(spec.integrity_filename)
        for refs in spec.capabilities.values():
            allowed.update(ref for ref in refs if not ref.endswith("/"))

        permitted = normalized in allowed
        if normalized.startswith("figures/") or normalized.startswith("galleries/"):
            permitted = Path(normalized).suffix.casefold() in {".png", ".jpg", ".jpeg", ".webp", ".svg", ".csv", ".json"}
        if normalized.startswith("web_assets/"):
            relative_web = normalized.removeprefix("web_assets/")
            if relative_web == "asset_manifest.json":
                permitted = True
            else:
                manifest_path = spec.root / "web_assets" / "asset_manifest.json"
                if manifest_path.is_file() and not manifest_path.is_symlink():
                    try:
                        manifest = self._read_json(manifest_path)
                        manifest_assets = manifest.get("assets", [])
                        permitted = isinstance(manifest_assets, list) and relative_web in manifest_assets
                    except (OSError, ValueError, json.JSONDecodeError):
                        permitted = False

        if not permitted:
            raise SampleNotFoundError("artifact resource is not allowlisted", code="artifact_resource_not_found")
        candidate = spec.root.joinpath(*PurePosixPath(normalized).parts)
        if candidate.is_symlink():
            raise SampleNotFoundError("artifact resource is unavailable", code="artifact_resource_not_found")
        try:
            resolved = candidate.resolve()
            resolved.relative_to(spec.root.resolve())
        except (OSError, ValueError) as exception:
            raise SampleNotFoundError("artifact resource is outside the configured bundle", code="artifact_resource_not_found") from exception
        if not resolved.is_file() or resolved.is_symlink():
            raise SampleNotFoundError("artifact resource is unavailable", code="artifact_resource_not_found")
        return resolved

    def list(self) -> list[dict[str, Any]]:
        return [self._describe(spec) for spec in self._specs]

    def get(self, artifact_id: str) -> dict[str, Any]:
        for spec in self._specs:
            if spec.artifact_id == artifact_id:
                return self._describe(spec)
        raise SampleNotFoundError(f"Unknown research artifact_id: {artifact_id}", code="artifact_not_found")


__all__ = ["SampleRecord", "SampleCatalog", "ResearchArtifactsCatalog"]
