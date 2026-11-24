"""Tests for bounded, read-only Data-URI dashboard asset embedding."""

from __future__ import annotations

import base64
import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import dashboard_asset_embedding as embedding


class DashboardAssetEmbeddingTests(unittest.TestCase):
    """Exercise local trust boundaries, thumbnails, budgets, and source immutability."""

    def make_fixture_roots(self, directory: Path) -> tuple[Path, Path, str, str, Path]:
        """Create one disposable source JPEG and figure PNG beneath trusted roots."""
        data_root = directory / "data" / "raw" / "classification"
        figures_root = directory / "reports" / "figures"
        image_relative = "Training/glioma_tumor/gg (152).jpg"
        figure_reference = "figures/component.png"
        image_path = data_root / "Training" / "glioma_tumor" / "gg (152).jpg"
        figure_path = figures_root / "component.png"
        image_path.parent.mkdir(parents=True)
        figures_root.mkdir(parents=True)
        Image.new("RGB", (800, 400), color=(32, 96, 160)).save(image_path, format="JPEG")
        Image.new("RGB", (48, 24), color=(240, 120, 20)).save(figure_path, format="PNG")
        return data_root, figures_root, image_relative, figure_reference, image_path

    def test_embeds_deduplicated_bounded_thumbnails_and_figures(self) -> None:
        """One unique source creates one aspect-preserving JPEG Data URI without mutation."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            data_root, figures_root, image_relative, figure_reference, image_path = (
                self.make_fixture_roots(directory)
            )
            before = image_path.read_bytes()
            assets = embedding.prepare_embedded_assets(
                data_root=data_root,
                figures_root=figures_root,
                image_paths=[image_relative, image_relative],
                figure_references=[figure_reference],
                options=embedding.EmbeddingOptions(
                    thumbnail_max_width=160,
                    thumbnail_max_height=120,
                    thumbnail_jpeg_quality=70,
                    max_thumbnail_bytes=20_000,
                    max_figure_bytes=20_000,
                    max_total_bytes=100_000,
                ),
            )

            image_asset = assets["images"][image_relative]
            figure_asset = assets["figures"][figure_reference]
            self.assertEqual(image_asset["status"], "embedded")
            self.assertEqual(figure_asset["status"], "embedded")
            self.assertTrue(image_asset["data_uri"].startswith("data:image/jpeg;base64,"))
            self.assertTrue(figure_asset["data_uri"].startswith("data:image/png;base64,"))
            self.assertLessEqual(image_asset["byte_count"], 20_000)
            self.assertLessEqual(image_asset["width"], 160)
            self.assertLessEqual(image_asset["height"], 120)
            self.assertAlmostEqual(image_asset["width"] / image_asset["height"], 2.0, places=1)
            thumbnail_bytes = base64.b64decode(image_asset["data_uri"].split(",", 1)[1])
            with Image.open(io.BytesIO(thumbnail_bytes)) as thumbnail:
                self.assertEqual(thumbnail.format, "JPEG")
                self.assertEqual(thumbnail.size, (image_asset["width"], image_asset["height"]))
            self.assertEqual(image_path.read_bytes(), before)
            self.assertEqual(assets["metrics"]["thumbnail_requested_count"], 1)
            self.assertEqual(assets["metrics"]["thumbnail_embedded_count"], 1)
            self.assertEqual(assets["metrics"]["figure_embedded_count"], 1)

    def test_embedding_budget_uses_placeholders_instead_of_unbounded_html(self) -> None:
        """A small aggregate budget leaves excess image content as an explicit placeholder."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            data_root, figures_root, image_relative, figure_reference, _ = self.make_fixture_roots(
                directory
            )
            extra_images = []
            for index in range(4):
                relative_path = f"Training/glioma_tumor/extra_{index}.jpg"
                image_path = data_root / relative_path
                Image.new("RGB", (800, 400), color=(20 + index, 80, 140)).save(
                    image_path, format="JPEG"
                )
                extra_images.append(relative_path)
            assets = embedding.prepare_embedded_assets(
                data_root=data_root,
                figures_root=figures_root,
                image_paths=[image_relative, *extra_images],
                figure_references=[figure_reference],
                options=embedding.EmbeddingOptions(
                    thumbnail_max_width=160,
                    thumbnail_max_height=120,
                    thumbnail_jpeg_quality=70,
                    max_thumbnail_bytes=1_024,
                    max_figure_bytes=20_000,
                    max_total_bytes=1_024,
                ),
            )

            self.assertEqual(assets["figures"][figure_reference]["status"], "embedded")
            self.assertTrue(
                any(
                    asset.get("reason") == "embedding_budget_exceeded"
                    for asset in assets["images"].values()
                )
            )
            self.assertLessEqual(assets["metrics"]["total_binary_bytes"], 1_024)

    def test_missing_and_unsafe_assets_never_produce_data_uris(self) -> None:
        """Only regular in-root local files can become embedded image content."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            data_root, figures_root, _, _, _ = self.make_fixture_roots(directory)
            with self.assertRaises(embedding.AssetEmbeddingError):
                embedding.prepare_embedded_assets(
                    data_root=data_root,
                    figures_root=figures_root,
                    image_paths=["../outside.jpg"],
                    figure_references=["figures/component.png"],
                    options=embedding.EmbeddingOptions(),
                )
            assets = embedding.prepare_embedded_assets(
                data_root=data_root,
                figures_root=figures_root,
                image_paths=["Training/glioma_tumor/missing.jpg"],
                figure_references=["figures/missing.png"],
                options=embedding.EmbeddingOptions(),
            )
            self.assertEqual(
                assets["images"]["Training/glioma_tumor/missing.jpg"]["status"],
                "unavailable",
            )
            self.assertEqual(assets["figures"]["figures/missing.png"]["status"], "unavailable")
            self.assertNotIn(
                "data_uri", assets["images"]["Training/glioma_tumor/missing.jpg"]
            )

    def test_figure_reference_rejects_non_png_and_path_traversal(self) -> None:
        """Figure embedding cannot read arbitrary report content as a Data URI."""
        for reference in ("figures/report.json", "../figures/chart.png", "chart.png"):
            with self.assertRaises(embedding.AssetEmbeddingError):
                embedding.figure_reference_path(reference)
    def test_figure_embedding_rejects_malformed_or_oversized_decoded_pngs(self) -> None:
        """Compressed or malformed figure files cannot bypass the decoded-pixel browser bound."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            data_root, figures_root, _, _, _ = self.make_fixture_roots(directory)
            (figures_root / "malformed.png").write_bytes(b"not a png")
            Image.new("RGB", (120, 120), color="purple").save(
                figures_root / "oversized.png", format="PNG", optimize=True
            )
            assets = embedding.prepare_embedded_assets(
                data_root=data_root,
                figures_root=figures_root,
                image_paths=[],
                figure_references=["figures/malformed.png", "figures/oversized.png"],
                options=embedding.EmbeddingOptions(
                    max_figure_bytes=100_000,
                    max_total_bytes=100_000,
                    max_image_pixels=1_000,
                ),
            )

            self.assertEqual(assets["figures"]["figures/malformed.png"]["status"], "unavailable")
            self.assertEqual(assets["figures"]["figures/oversized.png"]["status"], "unavailable")
            self.assertEqual(
                assets["figures"]["figures/oversized.png"]["reason"],
                "invalid_or_oversized_png_figure",
            )


if __name__ == "__main__":
    unittest.main()
