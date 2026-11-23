#!/usr/bin/env python3
"""Create a read-only browser-context probe for SageMaker dashboard image requests.

This tool intentionally does not run the Near Duplicate analysis, regenerate either
review dashboard, or read image pixels. It writes one opt-in diagnostic HTML file
that probes one existing figure and one existing MRI URL from the same reports/
directory as the dashboards.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import stat
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import generate_near_duplicate_review as near_review


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SAGEMAKER_PROJECT_ROOT = Path("/home/sagemaker-user/NeuroScope-AI")
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "classification"
DEFAULT_OUTPUT_PATH = REPORTS_DIR / "dashboard_image_context_diagnostic.html"
SAGEMAKER_ENVIRONMENT_MARKERS = (
    "SAGEMAKER_APP_TYPE",
    "SAGEMAKER_INTERNAL_IMAGE_URI",
    "SAGEMAKER_SPACE_NAME",
    "SAGEMAKER_DOMAIN_ID",
    "SAGEMAKER_REGION",
    "SM_CURRENT_HOST",
)
LOGGER = logging.getLogger("neuroscope.dashboard_image_context_diagnostic")

JsonDict = dict[str, Any]


class DiagnosticInputError(ValueError):
    """Raised when the opt-in browser-context probe cannot be safely generated."""


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse probe settings without opening image content or analysis artifacts."""
    parser = argparse.ArgumentParser(
        description=(
            "Create a SageMaker-only HTML diagnostic for one dashboard MRI image and "
            "one dashboard figure image. It does not change review artifacts."
        )
    )
    parser.add_argument(
        "--image-path",
        required=True,
        help=(
            "MRI path relative to data/raw/classification, for example "
            "'Training/glioma_tumor/gg (152).jpg'."
        ),
    )
    parser.add_argument(
        "--figure-path",
        required=True,
        help=(
            "PNG path relative to reports, for example "
            "'figures/near_duplicate_component_size_distribution.png'."
        ),
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--overwrite-output",
        action="store_true",
        help="Replace the prior diagnostic HTML only; no review output is rewritten.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    """Use terminal-only diagnostics and avoid creating files outside the requested HTML."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def utc_now() -> str:
    """Return a JSON-safe UTC timestamp."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def is_within(root: Path, candidate: Path) -> bool:
    """Check containment after resolving any existing path components."""
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    return resolved_candidate == resolved_root or resolved_root in resolved_candidate.parents


def project_relative(path: Path) -> str:
    """Render paths portably without disclosing a user-specific home directory."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def ensure_sagemaker_runtime() -> None:
    """Require the approved clone and SageMaker runtime before writing a diagnostic HTML file."""
    if PROJECT_ROOT.resolve() != EXPECTED_SAGEMAKER_PROJECT_ROOT.resolve():
        raise RuntimeError(
            "This diagnostic may only run from "
            f"{EXPECTED_SAGEMAKER_PROJECT_ROOT}; detected {PROJECT_ROOT.resolve()}."
        )
    has_marker = any(os.environ.get(name) for name in SAGEMAKER_ENVIRONMENT_MARKERS)
    if not has_marker and not Path("/opt/ml").exists():
        raise RuntimeError("SageMaker runtime markers were not found.")


def resolve_project_path(path: Path, *, must_exist: bool, directory: bool = False) -> Path:
    """Resolve one path inside the project and reject traversal or type mismatches."""
    candidate = path.expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if not is_within(PROJECT_ROOT, resolved):
        raise DiagnosticInputError(f"Path is outside the project: {path}")
    if must_exist:
        valid = resolved.is_dir() if directory else resolved.is_file()
        if not valid:
            noun = "directory" if directory else "file"
            raise DiagnosticInputError(f"Required {noun} does not exist: {resolved}")
    return resolved


def safe_reports_relative_path(value: str) -> str:
    """Validate a report-relative figure path without accepting traversal components."""
    path = PurePosixPath((value or "").strip())
    if (
        not path.parts
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
        or path.parts[0] != "figures"
    ):
        raise DiagnosticInputError(
            "--figure-path must be a safe reports-relative path below figures/."
        )
    return path.as_posix()


def safe_regular_file(path: Path, root: Path, label: str) -> Path:
    """Require a non-symlink regular file within its expected root without opening it."""
    if not is_within(root, path):
        raise DiagnosticInputError(f"{label} is outside its expected root: {path}")
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError as exception:
        raise DiagnosticInputError(f"{label} does not exist: {path}") from exception
    if not stat.S_ISREG(mode):
        raise DiagnosticInputError(f"{label} is not a regular file: {path}")
    return path


def validate_arguments(args: argparse.Namespace) -> JsonDict:
    """Validate exactly one existing MRI and one existing figure without reading bytes."""
    data_root = resolve_project_path(args.data_root, must_exist=True, directory=True)
    image_path = near_review.safe_relative_path(args.image_path, "image_path", 0)
    figure_path = safe_reports_relative_path(args.figure_path)
    image_file = near_review.safe_source_image_path(data_root, image_path)
    if image_file is None:
        raise DiagnosticInputError(
            f"MRI image is missing, unsafe, or not a regular file: {image_path}"
        )
    figure_file = safe_regular_file(REPORTS_DIR / figure_path, REPORTS_DIR, "Figure PNG")
    output = resolve_project_path(args.output, must_exist=False)
    if not is_within(REPORTS_DIR, output):
        raise DiagnosticInputError("Diagnostic HTML output must remain below reports/.")
    if output.exists() and not args.overwrite_output:
        raise DiagnosticInputError(
            "Diagnostic output already exists. Review it first or use --overwrite-output: "
            f"{project_relative(output)}"
        )
    return {
        "data_root": data_root,
        "image_path": image_path,
        "image_file": image_file,
        "figure_path": figure_path,
        "figure_file": figure_file,
        "output": output,
    }


def render_diagnostic_html(image_path: str, figure_path: str) -> str:
    """Render a two-resource browser probe without embedding image data or credentials."""
    payload = {
        "generated_at_utc": utc_now(),
        "image_path": image_path,
        "image_reference": near_review.image_url(image_path),
        "figure_path": figure_path,
        "figure_reference": figure_path,
    }
    embedded_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    template = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
__DASHBOARD_DOCUMENT_BASE__
<title>NeuroScope AI Dashboard Image Context Diagnostic</title>
<style>
:root { color-scheme:light; --ink:#172033; --muted:#60708a; --line:#d7e0ec; --panel:#fff; --bg:#f4f7fb; --ok:#047857; --bad:#b91c1c; }
* { box-sizing:border-box; } body { margin:0; color:var(--ink); background:var(--bg); font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
header { background:#0f172a; color:white; padding:24px max(20px,calc((100vw - 1180px)/2)); } h1 { margin:0 0 8px; font-size:24px; } header p { max-width:1000px; margin:0; color:#dbeafe; }
main { max-width:1180px; margin:0 auto; padding:20px; } .notice,.probe { background:var(--panel); border:1px solid var(--line); border-radius:10px; box-shadow:0 1px 2px #0f172a12; } .notice { padding:14px; margin-bottom:16px; } .probe { padding:16px; margin:16px 0; } h2 { margin:0 0 8px; font-size:18px; } .controls { display:flex; gap:10px; flex-wrap:wrap; margin:10px 0; } button,a.button { border:1px solid #b9c7d9; border-radius:7px; background:#eef3f9; color:var(--ink); cursor:pointer; font:inherit; font-weight:650; padding:8px 10px; text-decoration:none; } button:disabled { cursor:not-allowed; opacity:.55; }
img { display:block; width:100%; max-height:420px; object-fit:contain; background:#e8edf4; border:1px solid var(--line); border-radius:8px; } .status { margin:10px 0; font-weight:700; } .pending { color:var(--muted); } .loaded { color:var(--ok); } .error { color:var(--bad); } pre { margin:10px 0 0; overflow:auto; white-space:pre-wrap; overflow-wrap:anywhere; padding:10px; border-radius:7px; background:#f8fafc; border:1px solid var(--line); font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace; }
code { overflow-wrap:anywhere; } .warning { color:#92400e; } noscript { display:block; margin:16px; padding:12px; background:#fffbeb; border:1px solid #fcd34d; border-radius:8px; }
</style>
</head>
<body>
<header>
<h1>NeuroScope AI · Dashboard Image Context Diagnostic</h1>
<p>This opt-in probe makes one normal <code>&lt;img&gt;</code> request for one figure PNG and one MRI JPG. It records browser context and final URLs in this page only. It does not expose cookies or credentials, modify source data, or update review artifacts.</p>
</header>
<main>
<section class="notice">
<strong>How to use this diagnostic</strong>
<ol>
<li>Open this page in the same JupyterLab context that produces the dashboard 403.</li>
<li>For each probe, compare the normal image request with the “Open exact final URL” top-level tab and inspect both requests in Safari Network.</li>
<li>Optionally click the fetch probe. It is a separate request with different browser request metadata; its status does not replace the image request status.</li>
<li>Repeat from the exact <code>/files/…/reports/</code> URL or a top-level served tab.</li>
</ol>
<p class="warning">An <code>img</code> error event cannot expose HTTP status, cookies, or outgoing request headers. Safari Network data and Jupyter Server logs are the source of truth for 403, redirects, Referer, and authentication differences.</p>
</section>
<section id="probes" aria-live="polite"></section>
</main>
<noscript>This diagnostic requires trusted JavaScript in the JupyterLab HTML Viewer. Open it as a served file in a top-level tab or trust only this locally generated diagnostic.</noscript>
<script id="diagnostic-data" type="application/json">__DIAGNOSTIC_PAYLOAD__</script>
<script>
(() => {
  const data = JSON.parse(document.getElementById('diagnostic-data').textContent);
  const probes = [
    { key: 'figure', label: 'Figure PNG', sourcePath: data.figure_path, reference: data.figure_reference },
    { key: 'mri', label: 'MRI JPG', sourcePath: data.image_path, reference: data.image_reference },
  ];
  const container = document.getElementById('probes');
  const make = (name, attributes = {}) => {
    const node = document.createElement(name);
    Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, String(value)));
    return node;
  };
  const readParentContext = () => {
    if (window.parent === window) return { relationship: 'self' };
    try {
      return { relationship: 'same_origin_parent', href: window.parent.location.href };
    } catch (error) {
      return { relationship: 'inaccessible_parent', error: error.name };
    }
  };
  const commonContext = () => {
    const base = document.querySelector('base');
    const referrerMeta = document.querySelector('meta[name="referrer"]');
    return {
      document_url: document.URL,
      window_location_href: window.location.href,
      document_base_uri: document.baseURI,
      base_href: base ? base.href : null,
      location_origin: location.origin,
      top_level: window.top === window,
      parent_context: readParentContext(),
      document_referrer: document.referrer || null,
      meta_referrer_policy: referrerMeta ? referrerMeta.content || null : null,
      timestamp: new Date().toISOString(),
    };
  };
  const appendRecord = (log, record) => {
    const entry = make('pre');
    entry.textContent = JSON.stringify(record, null, 2);
    log.append(entry);
  };
  const performanceEntries = (url) => performance.getEntriesByName(url).map((entry) => ({
    name: entry.name,
    initiator_type: entry.initiatorType,
    transfer_size: entry.transferSize,
    encoded_body_size: entry.encodedBodySize,
  }));
  const addProbe = (probe) => {
    const section = make('section', { class: 'probe' });
    const heading = make('h2'); heading.textContent = probe.label; section.append(heading);
    const source = make('p'); source.textContent = `Logical source path: ${probe.sourcePath}`; section.append(source);
    const status = make('p', { class: 'status pending' }); status.textContent = 'Preparing normal image request…'; section.append(status);
    const controls = make('div', { class: 'controls' });
    const directLink = make('a', { class: 'button', target: '_blank', rel: 'noopener' }); directLink.textContent = 'Open exact final URL in a top-level tab'; controls.append(directLink);
    const fetchButton = make('button', { type: 'button' }); fetchButton.textContent = 'Run same-origin fetch probe'; controls.append(fetchButton); section.append(controls);
    const image = make('img', { alt: `${probe.label} diagnostic resource` }); image.loading = 'eager'; section.append(image);
    const log = make('div'); section.append(log); container.append(section);

    const finalUrl = new URL(probe.reference, document.baseURI).href;
    directLink.href = finalUrl;
    const snapshot = (event, extra = {}) => ({
      event,
      ...commonContext(),
      source_reference: probe.reference,
      computed_final_url: finalUrl,
      image_src: image.src || null,
      image_current_src: image.currentSrc || null,
      image_complete: image.complete,
      image_natural_width: image.naturalWidth,
      image_natural_height: image.naturalHeight,
      image_referrer_policy: image.referrerPolicy || null,
      performance_entries: performanceEntries(finalUrl),
      ...extra,
    });
    appendRecord(log, snapshot('before_img_src_assignment'));
    image.addEventListener('load', () => {
      status.className = 'status loaded'; status.textContent = 'Image load event fired.';
      appendRecord(log, snapshot('img_load'));
    });
    image.addEventListener('error', () => {
      status.className = 'status error'; status.textContent = 'Image error event fired. Inspect Safari Network for the HTTP status and headers.';
      appendRecord(log, snapshot('img_error'));
    });
    image.src = finalUrl;
    appendRecord(log, snapshot('after_img_src_assignment'));

    fetchButton.addEventListener('click', async () => {
      fetchButton.disabled = true;
      appendRecord(log, snapshot('fetch_probe_start', { fetch_request: { credentials: 'same-origin', cache: 'no-store' } }));
      try {
        const response = await fetch(finalUrl, { credentials: 'same-origin', cache: 'no-store' });
        appendRecord(log, snapshot('fetch_probe_response', {
          fetch_response: {
            ok: response.ok,
            status: response.status,
            status_text: response.statusText,
            redirected: response.redirected,
            final_url: response.url,
            response_type: response.type,
            content_type: response.headers.get('content-type'),
          },
        }));
      } catch (error) {
        appendRecord(log, snapshot('fetch_probe_error', { fetch_error: error.name }));
      } finally {
        fetchButton.disabled = false;
      }
    });
  };
  probes.forEach(addProbe);
})();
</script>
</body>
</html>
"""
    return (
        template.replace(
            "__DASHBOARD_DOCUMENT_BASE__", near_review.dashboard_document_base_markup()
        ).replace("__DIAGNOSTIC_PAYLOAD__", embedded_json)
    )


def write_text_new(path: Path, text: str, overwrite: bool) -> None:
    """Atomically write only the explicit diagnostic HTML output."""
    if path.exists() and not overwrite:
        raise DiagnosticInputError(f"Refusing to overwrite existing diagnostic: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def print_summary(paths: JsonDict) -> None:
    """Print only non-secret paths needed to open the diagnostic in SageMaker."""
    print("NeuroScope AI Dashboard Image Context Diagnostic")
    print(f"Figure: {paths['figure_path']}")
    print(f"MRI image: {paths['image_path']}")
    print(f"Diagnostic HTML: {paths['output']}")


def main(argv: list[str] | None = None) -> int:
    """Create one independent, read-only diagnostic HTML file in SageMaker."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        ensure_sagemaker_runtime()
        paths = validate_arguments(args)
        write_text_new(
            paths["output"],
            render_diagnostic_html(paths["image_path"], paths["figure_path"]),
            args.overwrite_output,
        )
    except (DiagnosticInputError, near_review.ReviewInputError, RuntimeError, OSError) as exception:
        LOGGER.error("Dashboard image context diagnostic was not generated: %s", exception)
        return 2
    print_summary(paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
