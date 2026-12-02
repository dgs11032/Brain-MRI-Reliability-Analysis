"""Phase 16 read-only platform boundary contracts."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import create_app
from backend.catalog import ResearchArtifactsCatalog, SampleRecord
from backend.inference import InferenceEngine
from backend.settings import BackendSettings


class StubCatalog:
    available = True
    error = None

    def __init__(self, record: SampleRecord | None = None) -> None:
        self.record = record

    def list(self, *, split: str, offset: int, limit: int):
        return [], 0

    def get(self, sample_id: str) -> SampleRecord:
        if self.record is None or sample_id != self.record.sample_id:
            from backend.errors import SampleNotFoundError

            raise SampleNotFoundError(f"Unknown sample_id: {sample_id}")
        return self.record


def request(app: object, method: str, path: str, **kwargs) -> httpx.Response:
    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://phase16.test") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(run())


class Phase16PlatformTests(unittest.TestCase):
    def test_allowlisted_artifact_resource_is_read_only(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "reports" / "segmentation" / "final_test_evaluation" / "final_test_evaluation_v1"
            (bundle / "galleries").mkdir(parents=True)
            (bundle / "final_test_summary.json").write_text(json.dumps({"phase": "Phase 12", "status": "completed"}), encoding="utf-8")
            (bundle / "evaluation_integrity_checks.json").write_text(json.dumps({"overall_pass": True}), encoding="utf-8")
            for name in ("overall_metrics.csv", "per_image_metrics.csv", "classwise_metrics.csv", "sizewise_metrics.csv", "failure_cases.csv"):
                (bundle / name).write_text("sample_id,dice\nS01,0.8\n", encoding="utf-8")
            settings = BackendSettings.from_env(root)
            catalog = ResearchArtifactsCatalog(settings)
            app = create_app(settings, artifacts_catalog=catalog)

            allowed = request(app, "GET", "/api/research/artifacts/final_segmentation/resource/overall_metrics.csv")
            self.assertEqual(allowed.status_code, 200)
            self.assertIn("sample_id", allowed.text)

            checkpoint = request(app, "GET", "/api/research/artifacts/final_segmentation/resource/predictions/test_predictions.npz")
            self.assertEqual(checkpoint.status_code, 404)
            traversal = request(app, "GET", "/api/research/artifacts/final_segmentation/resource/%2E%2E%2Ffinal_test_summary.json")
            self.assertEqual(traversal.status_code, 404)

    def test_approved_sample_image_uses_locked_preprocessing(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "approved.png"
            buffer = io.BytesIO()
            Image.fromarray(np.full((11, 13), 128, dtype=np.uint8), mode="L").save(buffer, format="PNG")
            source.write_bytes(buffer.getvalue())
            sample = SimpleNamespace(
                sample_id="S01",
                class_label="glioma_tumor",
                split="Test",
                width=13,
                height=11,
                foreground_pixels=12,
                foreground_fraction=0.08,
            )
            record = SampleRecord(sample=sample, image_path=source, mask_path=None)
            catalog = StubCatalog(record)
            settings = BackendSettings.from_env(root)
            app = create_app(settings, sample_catalog=catalog, engine=InferenceEngine(settings, sample_catalog=catalog))
            response = request(app, "GET", "/api/samples/S01/image")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "image/png")
            with Image.open(io.BytesIO(response.content)) as decoded:
                self.assertEqual(decoded.size, (256, 256))


if __name__ == "__main__":
    unittest.main()
