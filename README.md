[README.md](https://github.com/user-attachments/files/36641429/README.md)
# Brain MRI Reliability Analysis

**When does a brain tumor segmentation model fail, and can its predictions tell us where to look?**

I compared seven segmentation models and five classifiers, audited the original data split for duplicate images, and built an interactive tool to inspect tumor masks and pixel-level uncertainty. The selected segmentation model achieved **0.8585 mean Dice** on 232 test images. Under synthetic Gaussian noise, mean Dice fell to **0.5407**.

[Data audit](#data-audit) · [Model selection](#model-selection) · [Reliability](#reliability) · [Interactive platform](#interactive-platform) · [Local setup](#local-setup)

## Results at a glance

| Task | Evaluation scope | Results |
| --- | --- | --- |
| Four-class classification | SARTAJ validation · 411 images | Macro F1 **0.9649** · Accuracy **96.11%** |
| Binary tumor segmentation | BRISC test · 232 image–mask pairs | Mean Dice **0.8585** · Mean IoU **0.7851** |
| Pixel error detection | Segmentation errors ranked by predictive entropy | AUROC **0.8794** · AUPRC **0.2502** |
| Robustness | 6 perturbations × 5 severity levels × 232 images | **6,960** evaluations · largest drop under Gaussian noise |

Classification and segmentation used separate datasets. The classification test split was reserved and remains unevaluated.

## Data audit

**251 of 394 images (63.7%)** in the original SARTAJ test split belonged to exact-duplicate groups that also appeared in training. I found 213 such groups and flagged another 1,633 image pairs for similarity review using perceptual hashing. A similarity match alone did not establish duplication.

I selected one representative per exact pixel-hash group, excluded unresolved cross-split or cross-class matches, and froze the split manifests. BRISC pairs inherited the corresponding split assignments.

| Dataset | Source size | Train | Validation | Test | Excluded |
| --- | ---: | ---: | ---: | ---: | ---: |
| SARTAJ · classification | 3,264 images | 1,882 | 411 | 399 | 178 |
| BRISC · segmentation | 1,689 pairs | 1,106 | 247 | 232 | 104 |

SARTAJ split counts refer to deduplicated representatives, so they do not sum to the raw image count. Patient identifiers were unavailable, which prevented verification of patient-level independence.

## Model selection

### Why choose a model with a slightly lower mean Dice?

On 247 validation images, the pretrained ResNet34 U-Net (S03) had the highest mean Dice. Adding class-balanced sampling (S06) reduced mean Dice by **0.0013** but improved glioma Dice by **0.0682** and narrowed the gap between tumor types. I selected S06 to give each tumor type more weight in the decision.

| Validation experiment | Mean Dice | Class macro Dice | Glioma Dice |
| --- | ---: | ---: | ---: |
| S00 · Standard U-Net | 0.8470 | 0.7367 | 0.4079 |
| S01 · Class-balanced sampling | 0.8402 | 0.7792 | 0.5969 |
| S02 · Focal Dice loss | 0.8389 | 0.7501 | 0.4820 |
| S03 · Pretrained ResNet34 U-Net | **0.8707** | 0.7994 | 0.5862 |
| S04 · Attention U-Net | 0.8415 | 0.7717 | 0.5635 |
| S05 · U-Net with 512 × 512 input | 0.8262 | 0.7430 | 0.4950 |
| **S06 · ResNet34 U-Net with class-balanced sampling** | 0.8694 | **0.8163** | **0.6544** |

All models were evaluated at 256 × 256 output resolution with a 0.50 threshold. Lowering the S06 threshold to 0.30 improved mean Dice by only 0.00095, below the predefined 0.01 criterion. I kept **0.50** for testing.

### Held-out segmentation results

S06 achieved 0.8940 precision and 0.8538 recall. Glioma remained the hardest subgroup and had the fewest test images.

| Tumor type | Test images | Mean Dice |
| --- | ---: | ---: |
| Glioma | 20 | 0.7181 |
| Meningioma | 101 | 0.8687 |
| Pituitary | 111 | 0.8746 |

<details>
<summary>Classification experiments and Grad-CAM</summary>

The four classes were glioma, meningioma, pituitary tumor, and no tumor. Each experiment used the same 411 validation images.

| Experiment | Validation macro F1 |
| --- | ---: |
| E00 · Baseline | 0.9449 |
| E01 · Regularized ResNet18 | **0.9649** |
| E02 · Scheduled training | 0.9516 |
| E03 · ConvNeXt-Tiny | 0.9578 |
| E04 · EfficientNet-B0 | 0.9614 |

E01 classified 395 of 411 images correctly. I also compared Grad-CAM maps for the same target class under mixed precision and FP32 to inspect numerical stability. Similar maps alone cannot establish that the highlighted regions are clinically meaningful.

</details>

## Reliability

### Can uncertainty flag segmentation errors?

Incorrectly labeled pixels tended to have higher predictive entropy. Using entropy from a single deterministic prediction to rank pixel errors yielded **0.8794 AUROC** and **0.2502 AUPRC**. The interface displays entropy alongside the mask so a reviewer can inspect uncertain regions. Entropy does not give a verified probability that a pixel is wrong.

### How well calibrated are foreground predictions?

| Pixels evaluated | Expected calibration error (ECE) |
| --- | ---: |
| All pixels | 0.00245 |
| Foreground only | 0.13621 |

Background pixels dominate the image. Reporting only the aggregate ECE would hide the larger calibration error in the tumor region.

### Which input changes caused the largest drop?

Each test image underwent six synthetic perturbations at five severity levels. The bars show the reported decrease in mean Dice relative to clean inputs. Longer bars indicate greater sensitivity.

```text
Gaussian noise   ████████████████████████████████  0.3179
Gaussian blur    ██████                            0.0591
Resolution       ███▌                              0.0349
JPEG compression █▍                                0.0136
Contrast         █▍                                0.0134
Brightness       █▎                                0.0126
```

The reported drops and mean scores were rounded separately. These tests measure sensitivity to synthetic changes. They do not simulate MRI acquisition physics or establish performance at other hospitals.

## Interactive platform

The React interface lets users adjust an input image, run inference, and inspect the predicted mask and entropy map. The FastAPI backend validates inputs and serves precomputed research results through a read-only interface.

```mermaid
flowchart LR
    A[Image and perturbation controls] --> B[FastAPI validation and preprocessing]
    B --> C[S06 ResNet34 U-Net]
    C --> D[Mask and entropy map]
    D --> E[React viewer]
    F[Saved evaluation results] --> G[Read-only API]
    G --> E
```

The **MRI Workspace** and **Robustness Lab** support interactive inference. **Uncertainty Explorer**, **Research Analytics**, and **Case Atlas** provide views into the evaluation results. For uploads without a reference mask, the application omits Dice and IoU.

## Local setup

From the repository root on macOS or Linux, create an isolated Python environment and install the declared dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

See the [interactive platform guide](docs/phase16_interactive_platform.md) for the frontend, backend, and resource configuration.

**Artifact availability.** Training and evaluation ran in AWS SageMaker. The checkout excludes the datasets, processed image–mask pairs, S06 checkpoint, and generated evaluation bundles. The service can start with limited functionality. Live inference requires the checkpoint, and the analysis views require their corresponding artifacts. The application never substitutes fabricated predictions or metrics for missing resources.

| Path | Contents |
| --- | --- |
| [src/classification/](src/classification/) | Classification dataset code |
| [backend/](backend/) | FastAPI services and inference |
| [frontend/](frontend/) | React, TypeScript, and Vite interface |
| [scripts/](scripts/) | Project scripts |
| [tests/](tests/) | Automated tests |
| [docs/](docs/) | Implementation notes and platform documentation |

## Limitations and next steps

The glioma test subset contained only 20 images. External validation with patient identifiers would help assess whether the observed subgroup gap persists. Further work could evaluate foreground calibration and noise sensitivity on independent data, then test whether expert review of high-entropy regions improves subsequent training rounds.

Research and education only. This prototype has not been validated for clinical diagnosis.

**Yerim Kim** · SKKU × AWS AI Campus · December 2026
