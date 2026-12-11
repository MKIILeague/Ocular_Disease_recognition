---
name: odir-dataset-integrity
description: Audit ODIR metadata, patient splits, image references, eye laterality, and target leakage. Use for dataset checks or requested preparation changes, with metadata-driven targeted file access.
---

# ODIR Dataset Integrity

Read repository `AGENTS.md` and the dataset and split sections of `docs/project-guide.md`. Use repository-relative paths and `.\.venv\Scripts\python.exe` from the root.

## Access and provenance

- Never recursively scan, list, or search `ODIR-5K/`, `preprocessed_images/`, or `.venv/`. Resolve exact image paths from metadata, then check or open those files directly.
- Source annotations are at `ODIR-5K/ODIR-5K/data.xlsx`. Original JPEG paths come from `patient_manifest.csv`. Resolve derived images from `full_df.csv`'s `filename` under `preprocessed_images/`. Its `filepath` records another environment.
- Preserve `<id>_left.jpg` and `<id>_right.jpg` and existing column names unless a requested change includes a schema migration. Keep derived outputs separate from sources.

## Audit workflow

1. Determine whether the request is an audit or a data modification. Audit requests read existing assets and report findings. Rebuilding manifests, splits, or targets requires a task that authorizes those changes.
2. Read only the necessary metadata. Check that `ID` is unique in `patient_manifest.csv` and `patient_splits.csv` before joining them, then report unmatched IDs in either direction. `full_df.csv` contains image rows, so check filename and eye consistency there and count distinct IDs for patient totals. Check missing values and the expected label order `N, D, G, C, A, H, M, O` in the label-bearing tables.
3. Check referenced files directly. Report missing references with counts and a small sample. Do not substitute directory enumeration for metadata-driven checks.
4. Check that every patient has one split and both eyes remain together. Inspect class support by split. Treat the recorded 2,450/525/525 train/validation/holdout counts as the frozen-run baseline, and explain differences against current evidence.
5. Keep patient targets distinct from derived eye categories. Diagnostic keywords can support annotation auditing or approved auxiliary supervision, but must not become inference inputs that leak target information.
6. For duplicate checks, hash only the explicitly referenced files and group by patient and split. Run this work when the audit calls for it. Treat the supplied testing images as unlabeled unless matching annotations are established.
7. For authorized preprocessing changes, inspect a targeted sample of affected images, verify laterality and filenames, and use appropriate existing tests such as `tests/test_phase1.py`.

Report counts, inconsistencies, evidence paths, and checks that could not run. Avoid including patient identifiers or image content in external services or published artifacts without authorization. An audit does not authorize model training or replacement of frozen experiment assets.
