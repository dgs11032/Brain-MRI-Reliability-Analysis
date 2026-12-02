# NeuroScope AI

NeuroScope AI is a human-in-the-loop brain MRI research platform for studying, evaluating, and improving AI models. The platform will help researchers identify model weaknesses, analyze prediction reliability, collect validated expert feedback, and use that feedback to improve future model performance.

## Research objective

Develop a reproducible research workflow for brain MRI classification and segmentation that combines model predictions with expert review. The project will focus on:

- Measuring predictive performance, reliability, and uncertainty.
- Finding failure cases and robustness weaknesses under controlled perturbations.
- Making model decisions easier to inspect through explainable AI methods.
- Collecting validated human annotations and corrections.
- Prioritizing informative cases for active learning and model fine-tuning.

## Planned features

- **Brain MRI classification and segmentation** for research datasets.
- **Multi-task learning** across related MRI analysis objectives.
- **Explainable AI** for inspecting model predictions and regions of interest.
- **Uncertainty quantification** to flag predictions that need review.
- **Interactive robustness testing** to evaluate behavior under controlled input changes.
- **Human-in-the-loop annotation** and expert validation workflows.
- **Active learning and model fine-tuning** using validated feedback.
- **Web-based research platform** for review, analysis, and collaboration.

## Technology stack

| Area | Initial approach |
| --- | --- |
| Language | Python |
| Deep learning | PyTorch and MONAI |
| Medical-image I/O and processing | NiBabel, SimpleITK, TorchIO, NumPy, SciPy |
| Analysis and visualization | pandas, scikit-learn, Matplotlib, Seaborn |
| Local development | macOS and Kiro |
| GPU training | AWS SageMaker JupyterLab (planned) |
| Dataset storage | AWS S3 (planned) |
| Version control | GitHub (to be configured later) |
| Research interface | React 18, TypeScript, Vite, FastAPI single-origin production serving |

## Development workflow

1. Define research questions, data governance requirements, and evaluation protocols before handling data.
2. Develop and test Python code locally on macOS using Kiro.
3. Store approved research datasets in AWS S3 when cloud storage is configured.
4. Run GPU-intensive training and evaluation workflows in AWS SageMaker JupyterLab.
5. Record experiments, metrics, uncertainty analyses, and reviewed failure cases.
6. Incorporate validated human feedback into annotation, active-learning, and fine-tuning workflows.
7. Configure Git and GitHub once the project is ready for version control.

## Current scope

Phase 16 includes the React/Vite interactive research platform in `frontend/`, the Midnight Intelligence application shell, seven research routes, and the read-only FastAPI resource boundary documented in `docs/phase16_interactive_platform.md`. The local checkout still intentionally excludes datasets, the S06 checkpoint, processed segmentation pairs, and generated Phase 12–14 segmentation bundles. Without those approved SageMaker artifacts the service starts in a degraded state and does not generate substitute predictions or metrics.
