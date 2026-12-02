"""Offline FastAPI contract tests for Phase 15."""

from __future__ import annotations

import asyncio
import base64
import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import create_app
from backend.catalog import ResearchArtifactsCatalog
from backend.errors import SampleNotFoundError
from backend.inference import InferenceEngine
from backend.settings import BackendSettings


class DummyModel(torch.nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return (images[:, :1] - 0.5) * 8.0


def image_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.full((12, 10), 128, dtype=np.uint8), mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


class StubCatalog:
    available = True
    error = None

    def list(self, *, split: str, offset: int, limit: int):
        return [], 0

    def get(self, sample_id: str):
        raise SampleNotFoundError(f"Unknown sample_id: {sample_id}")


class Phase15ApiTests(unittest.TestCase):
    @staticmethod
    def _request(app, method: str, path: str, **kwargs) -> httpx.Response:
        async def run() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://phase15.test") as client:
                return await client.request(method, path, **kwargs)

        return asyncio.run(run())

    def _app(self, root: Path) -> tuple[object, InferenceEngine]:
        settings = BackendSettings.from_env(root)
        catalog = StubCatalog()
        engine = InferenceEngine(settings, sample_catalog=catalog, model_loader=lambda device: DummyModel())
        return create_app(settings, engine=engine, sample_catalog=catalog), engine

    def test_health_model_info_and_corruption_protocol_contract(self) -> None:
        with TemporaryDirectory() as temporary:
            app, _ = self._app(Path(temporary))
            health = self._request(app, "GET", "/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["schema_version"], "phase15.v1")
            info = self._request(app, "GET", "/api/model/info")
            self.assertEqual(info.status_code, 200)
            self.assertEqual(info.json()["model_id"], "S06")
            self.assertEqual(info.json()["threshold"], 0.5)
            protocol = self._request(app, "GET", "/api/corruptions")
            self.assertEqual(protocol.status_code, 200)
            self.assertEqual(len(protocol.json()["protocol"]["corruptions"]), 6)

    def test_json_upload_inference_and_multipart_robustness_schema(self) -> None:
        with TemporaryDirectory() as temporary:
            app, engine = self._app(Path(temporary))
            encoded = base64.b64encode(image_bytes()).decode("ascii")
            inference = self._request(
                app,
                "POST",
                "/api/inference",
                json={"image_base64": encoded, "filename": "scan.png", "include_assets": False},
            )
            self.assertEqual(inference.status_code, 200, inference.text)
            body = inference.json()
            self.assertEqual(body["schema_version"], "phase15.v1")
            self.assertEqual(body["model_id"], "S06")
            self.assertEqual(body["original"]["ground_truth_available"], False)
            self.assertIsNone(body["comparison"])
            self.assertEqual(body["assets"], [])
            robustness = self._request(
                app,
                "POST",
                "/api/robustness/simulate",
                files={"file": ("scan.png", image_bytes(), "image/png")},
                data={"corruption": "gaussian_noise", "value": "0.05", "include_assets": "false"},
            )
            self.assertEqual(robustness.status_code, 200, robustness.text)
            robust_body = robustness.json()
            self.assertEqual(robust_body["corruption"]["corruption"], "gaussian_noise")
            self.assertIn("prediction_mask_dice", robust_body["comparison"])
            self.assertFalse(robust_body["comparison"]["ground_truth_available"])
            self.assertIsNone(robust_body["comparison"]["ground_truth_metrics"])
            self.assertEqual(engine.model_info()["load_count"], 1)

    def test_invalid_upload_sample_and_parameter_errors_use_documented_schema(self) -> None:
        with TemporaryDirectory() as temporary:
            app, _ = self._app(Path(temporary))
            invalid_base64 = self._request(app, "POST", "/api/inference", json={"image_base64": "%%%", "filename": "scan.png"})
            self.assertEqual(invalid_base64.status_code, 400)
            self.assertEqual(invalid_base64.json()["error"], "invalid_input")
            traversal_filename = self._request(
                app,
                "POST",
                "/api/inference",
                files={"file": ("../scan.png", image_bytes(), "image/png")},
            )
            self.assertEqual(traversal_filename.status_code, 400)
            unknown_sample = self._request(app, "GET", "/api/samples/not-known")
            self.assertEqual(unknown_sample.status_code, 404)
            invalid_slider = self._request(
                app,
                "POST",
                "/api/robustness/simulate",
                json={"image_base64": base64.b64encode(image_bytes()).decode("ascii"), "filename": "scan.png", "corruption": "brightness", "value": 1.2},
            )
            self.assertEqual(invalid_slider.status_code, 400)
            self.assertEqual(invalid_slider.json()["error"], "invalid_corruption_parameter")

    def test_missing_checkpoint_returns_clear_503_without_mock_prediction(self) -> None:
        with TemporaryDirectory() as temporary:
            settings = BackendSettings.from_env(Path(temporary))
            app = create_app(settings)
            response = self._request(
                app,
                "POST",
                "/api/inference",
                json={"image_base64": base64.b64encode(image_bytes()).decode("ascii"), "filename": "scan.png", "include_assets": False},
            )
            self.assertEqual(response.status_code, 503)
            payload = response.json()
            self.assertEqual(payload["error"], "model_artifact_unavailable")
            self.assertIn("no mock prediction", payload["message"])

    def test_research_artifact_catalog_is_read_only_and_explicit_when_missing(self) -> None:
        with TemporaryDirectory() as temporary:
            settings = BackendSettings.from_env(Path(temporary))
            app = create_app(settings)
            before = sorted(path.relative_to(Path(temporary)).as_posix() for path in Path(temporary).rglob("*"))
            response = self._request(app, "GET", "/api/research/artifacts")
            after = sorted(path.relative_to(Path(temporary)).as_posix() for path in Path(temporary).rglob("*"))
            self.assertEqual(response.status_code, 200)
            self.assertTrue(all(not item["available"] for item in response.json()["artifacts"]))
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
