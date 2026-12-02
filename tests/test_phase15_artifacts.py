"""Read-only Phase 12--14 web_assets catalog contracts."""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import create_app
from backend.catalog import ResearchArtifactsCatalog
from backend.settings import BackendSettings


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("synthetic\n", encoding="utf-8")


class Phase15ArtifactCatalogTests(unittest.TestCase):
    def _bundle(self, root: Path, name: str, summary_filename: str, phase: str, capabilities: list[str], web_assets: list[str] | None = None) -> None:
        bundle = root / name
        write_json(bundle / summary_filename, {"phase": phase, "report_version": f"{phase.lower()}-synthetic", "status": "completed", "integrity_checks_pass": True})
        write_json(bundle / "evaluation_integrity_checks.json", {"overall_pass": True})
        for reference in capabilities:
            if reference.endswith("/"):
                (bundle / reference.rstrip("/")).mkdir(parents=True, exist_ok=True)
            else:
                touch(bundle / reference)
        if web_assets is not None:
            web = bundle / "web_assets"
            for reference in web_assets:
                touch(web / reference)
            write_json(web / "asset_manifest.json", {"schema_version": "1.0", "phase": phase, "assets": web_assets})

    def test_existing_phase12_13_14_shapes_are_cataloged_read_only(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            segmentation = root / "reports" / "segmentation"
            self._bundle(
                segmentation / "final_test_evaluation" / "final_test_evaluation_v1",
                "",
                "final_test_summary.json",
                "Phase 12",
                ["overall_metrics.csv", "per_image_metrics.csv", "classwise_metrics.csv", "sizewise_metrics.csv", "failure_cases.csv", "galleries/"],
            )
            self._bundle(
                segmentation / "uncertainty_analysis" / "uncertainty_analysis_v1",
                "",
                "uncertainty_summary.json",
                "Phase 13",
                ["per_image_uncertainty.csv", "calibration_metrics.csv", "calibration_bins.csv", "risk_coverage.csv", "galleries/"],
                ["uncertainty_summary.json", "calibration.json", "risk_coverage.json", "gallery_manifest.json"],
            )
            self._bundle(
                segmentation / "robustness_analysis" / "robustness_analysis_v1",
                "",
                "robustness_summary.json",
                "Phase 14",
                ["corruption_severity_metrics.csv", "classwise_robustness.csv", "sizewise_robustness.csv", "robustness_failure_cases.csv", "galleries/"],
                ["robustness_summary.json", "classwise_results.json", "sizewise_results.json", "gallery_manifest.json"],
            )
            settings = BackendSettings.from_env(project_root=root)
            catalog = ResearchArtifactsCatalog(settings)
            before = sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
            rows = catalog.list()
            after = sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
            self.assertEqual(before, after)
            self.assertTrue(all(row["available"] for row in rows))
            self.assertTrue(all(row["integrity_pass"] is True for row in rows))
            self.assertIsNotNone(rows[1]["asset_manifest"])
            app = create_app(settings, artifacts_catalog=catalog)

            async def call() -> httpx.Response:
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://phase15.test") as client:
                    return await client.get("/api/research/artifacts")

            response = asyncio.run(call())
            self.assertEqual(response.status_code, 200)
            self.assertTrue(all(row["available"] for row in response.json()["artifacts"]))


if __name__ == "__main__":
    unittest.main()
