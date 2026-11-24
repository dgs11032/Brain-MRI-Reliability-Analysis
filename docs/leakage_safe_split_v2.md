# Leakage-Safe Split v2 — Candidate Generation and Evaluation

`generate_leakage_safe_split_v2.py` builds two **non-activated** classification split candidates from the validated duplicate-analysis and integrity-review evidence. It never moves, copies, deletes, relabels, or materializes MRI images. It never selects a strategy, activates a manifest, or trains a model.

## Preconditions

Run only in the approved SageMaker clone:

```text
/home/sagemaker-user/NeuroScope-AI
```

The generator requires these immutable baseline artifacts:

```text
reports/classification_quality_report.json
reports/exact_duplicates.csv
reports/near_duplicates.csv
reports/leakage_analysis_report.json
reports/data_integrity_summary.json
```

It also requires the complete, existing validated split-plan bundle for read-only comparison:

```text
reports/classification_source_manifest.csv
reports/classification_group_split_plan.csv
reports/group_split_plan_report.json
reports/group_split_validation_report.json
reports/near_duplicate_cross_class_review.csv
reports/near_duplicate_cross_provenance_review.csv
reports/near_duplicate_planned_cross_split_review.csv
```

The source inventory must still be available at `data/raw/classification`. The generator verifies the existing plan’s provenance and source-manifest metadata, rechecks the current source inventory against the validated exact-hash evidence, and reconciles human decisions with a fresh **in-memory** integrity review. It does not rerun pHash candidate discovery.

If `data_integrity_summary.json`, human decisions, the reference plan, source inventory, or provenance hashes are stale or incomplete, generation stops before creating `reports/split_v2/`. Do not substitute counts or manufacture a candidate bundle.

## Constraint model

Both strategies enforce these hard rules:

- Every decoded-pixel exact-duplicate group receives one assignment bucket.
- Direct human-confirmed `same_image_variant` candidate pairs receive one assignment bucket.
- A direct confirmed same-image relationship that spans different class labels is quarantined as `Quarantine` pending label review. The labels remain unchanged.
- Noncanonical exact copies remain on disk and are traceable in the source manifest. They are excluded from the candidate model manifest only as redundant exact copies.

Only direct human-confirmed candidate decisions become hard co-assignment constraints. The implementation uses their transitive split implication only to ensure each direct pair remains co-assigned. It does **not** claim that all members of a co-assignment unit are one image or one patient.

Unresolved states (`pending`, `likely_related`, `uncertain`, and `conflicting_human_decisions`) remain unresolved review evidence. Component decisions do not become pair constraints.

## Strategies

### Strategy A — Confirmed-group baseline

Strategy A uses exact decoded-pixel groups plus direct human-confirmed same-image co-assignment constraints. It targets a deterministic 70/15/15 split by canonical group count, subject to indivisible direct-confirmed constraint units. It reports every unresolved direct pHash relationship that spans candidate splits.

### Strategy B — Direct-pair risk-aware candidate

Strategy B starts with Strategy A’s hard constraints and class balance. It then runs a bounded, deterministic local search over complete hard co-assignment units. It accepts a move or same-class swap only when it:

1. lowers weighted **direct** unresolved cross-split risk, and
2. does not make per-class target deviation worse than Strategy A.

The optimization evaluates individual pHash pairs only. It does not create a graph component constraint, infer patient identity, assume pHash transitivity, merge images, or relabel classes. The optimization log makes every accepted operation auditable.

## Run

Use a new output directory for every candidate run. The default path is intentionally create-only:

```bash
cd /home/sagemaker-user/NeuroScope-AI
python scripts/generate_leakage_safe_split_v2.py \
  --output-dir reports/split_v2
```

For a later independent candidate, choose a new versioned directory and, if needed, a different fixed seed:

```bash
python scripts/generate_leakage_safe_split_v2.py \
  --output-dir reports/split_v2_seed_20261125 \
  --seed 20261125
```

The command refuses to overwrite an existing output directory. It reserves the final directory with an exclusive create before publishing staged files, so a concurrent or prior candidate directory is never replaced. If publication is interrupted after reservation, the directory retains an `.incomplete_candidate_bundle` marker and must be inspected or handled explicitly before another run. It fingerprints every regular source artifact before and after planning. If the source fingerprint changes, it publishes no candidate output.

## Outputs

```text
reports/split_v2/
├── candidate_generation_report.json
├── comparison.csv
├── comparison.json
├── comparison.html
├── figures/
│   ├── class_balance_comparison.png
│   └── leakage_risk_comparison.png
├── strategy_a/
│   ├── classification_source_manifest_v2.csv
│   ├── classification_split_manifest_v2.csv
│   ├── confirmed_same_image_constraints.csv
│   ├── cross_class_conflicts.csv
│   ├── evaluation_report.json
│   ├── risk_optimization_log.csv
│   ├── unresolved_near_duplicate_risk.csv
│   └── validation_report.json
└── strategy_b/
    └── [the same manifest, evaluation, validation, and review-sidecar structure]
```

The source manifests include all raw source paths, source-folder provenance, exact-group metadata, direct human-confirmed constraint IDs, candidate assignment buckets, and explicit reasons for any noncanonical or quarantined path. The canonical split manifests contain only one row per exact group and remain marked as candidates.

`comparison.html` is the review entry point. It compares the existing validated split with both candidates for canonical Train/Validation/Test counts and proportions, class distributions, exact-duplicate isolation, confirmed same-image isolation, unresolved direct pHash risk, cross-class conflicts, quarantines, and fixed-seed fingerprints.

## Approval boundary

A successful validation report means the candidate’s stated constraints and accounting were internally checked. It does **not** approve model training, patient-level independence, label corrections, or split activation.

Review `comparison.html` and the strategy sidecars. Explicitly approve a strategy in a separate action before creating any materialized data view or training workflow.
