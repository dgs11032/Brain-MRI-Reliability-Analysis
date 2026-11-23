"""Offline tests for the isolated SageMaker dashboard image-context diagnostic."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urljoin

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import generate_dashboard_image_context_diagnostic as diagnostic
import generate_near_duplicate_review as review


class DashboardImageContextDiagnosticTests(unittest.TestCase):
    """Verify the diagnostic remains isolated, observable, and URL-safe offline."""

    IMAGE_PATH = "Training/glioma_tumor/gg (152).jpg"
    FIGURE_PATH = "figures/near_duplicate_component_size_distribution.png"

    def test_parser_requires_explicit_resource_paths(self) -> None:
        """The diagnostic has no implicit source-data target or analysis inputs."""
        args = diagnostic.parse_arguments(
            ["--image-path", self.IMAGE_PATH, "--figure-path", self.FIGURE_PATH]
        )
        self.assertEqual(args.image_path, self.IMAGE_PATH)
        self.assertEqual(args.figure_path, self.FIGURE_PATH)
        self.assertFalse(args.overwrite_output)

    def test_rendered_probe_records_browser_context_without_credentials(self) -> None:
        """The HTML exposes final URL diagnostics but never reads browser credentials."""
        page = diagnostic.render_diagnostic_html(self.IMAGE_PATH, self.FIGURE_PATH)

        self.assertIn('<base href="./">', page)
        self.assertIn('id="diagnostic-data"', page)
        self.assertIn("document.URL", page)
        self.assertIn("document.baseURI", page)
        self.assertIn("window.location.href", page)
        self.assertIn("window.top === window", page)
        self.assertIn("window.parent.location.href", page)
        self.assertIn("document.referrer", page)
        self.assertIn("image.referrerPolicy", page)
        self.assertIn("computed_final_url", page)
        self.assertIn("img_error", page)
        self.assertIn("img_load", page)
        self.assertIn("fetchButton.addEventListener('click'", page)
        self.assertIn("credentials: 'same-origin'", page)
        self.assertIn("cache: 'no-store'", page)
        self.assertIn("Open exact final URL in a top-level tab", page)
        self.assertNotIn("innerHTML", page)
        self.assertNotIn("document.cookie", page)
        self.assertNotIn("Authorization", page)

        with TemporaryDirectory() as temporary_directory:
            html_path = Path(temporary_directory) / "dashboard_image_context_diagnostic.html"
            html_path.write_text(page, encoding="utf-8")
            payload = review.read_embedded_dashboard_payload(html_path, "diagnostic-data")
        self.assertEqual(payload["image_path"], self.IMAGE_PATH)
        self.assertEqual(
            payload["image_reference"],
            "../data/raw/classification/Training/glioma_tumor/gg%20%28152%29.jpg",
        )
        self.assertEqual(payload["figure_reference"], self.FIGURE_PATH)

    def test_probe_references_resolve_under_sagemaker_file_route(self) -> None:
        """The diagnostic exercises the same final URLs as the reports dashboards."""
        document_url = (
            "https://example.invalid/jupyterlab/default/files/NeuroScope-AI/"
            "reports/dashboard_image_context_diagnostic.html"
        )
        base_url = urljoin(document_url, "./")
        self.assertEqual(
            urljoin(base_url, self.FIGURE_PATH),
            "https://example.invalid/jupyterlab/default/files/NeuroScope-AI/"
            "reports/figures/near_duplicate_component_size_distribution.png",
        )
        self.assertEqual(
            urljoin(base_url, review.image_url(self.IMAGE_PATH)),
            "https://example.invalid/jupyterlab/default/files/NeuroScope-AI/"
            "data/raw/classification/Training/glioma_tumor/gg%20%28152%29.jpg",
        )

    def test_writing_diagnostic_does_not_change_neighboring_review_artifacts(self) -> None:
        """Only the requested diagnostic HTML path is written by its output helper."""
        page = diagnostic.render_diagnostic_html(self.IMAGE_PATH, self.FIGURE_PATH)
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            output_path = directory / "dashboard_image_context_diagnostic.html"
            review_csv = directory / "near_duplicate_review_queue.csv"
            component_json = directory / "near_duplicate_component_report.json"
            review_csv.write_text("reviewer_decision\npreserved\n", encoding="utf-8")
            component_json.write_text('{"status":"preserved"}\n', encoding="utf-8")

            diagnostic.write_text_new(output_path, page, overwrite=False)

            self.assertTrue(output_path.is_file())
            self.assertEqual(
                review_csv.read_text(encoding="utf-8"), "reviewer_decision\npreserved\n"
            )
            self.assertEqual(
                component_json.read_text(encoding="utf-8"), '{"status":"preserved"}\n'
            )

    def test_figure_path_rejects_traversal_and_nonfigure_paths(self) -> None:
        """Diagnostic output cannot use its figure probe to access arbitrary reports."""
        self.assertEqual(
            diagnostic.safe_reports_relative_path(self.FIGURE_PATH), self.FIGURE_PATH
        )
        for unsafe_path in ("../figures/chart.png", "report.json", "/figures/chart.png"):
            with self.assertRaises(diagnostic.DiagnosticInputError):
                diagnostic.safe_reports_relative_path(unsafe_path)


if __name__ == "__main__":
    unittest.main()
