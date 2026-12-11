---
name: odir-model-evaluation
description: Review ODIR experiment artifacts, evaluation code, calibration, thresholds, abstention, and v1/v2 compatibility. Use for model comparisons and evaluation tasks. Start from saved artifacts and run inference or training only within the requested scope.
---

# ODIR Model Evaluation

Read repository `AGENTS.md`, `README.md`, and relevant experiment sections in `ODIR_PROJECT_GUIDE.md`. Use `.\.venv\Scripts\python.exe` from the root. Never recursively scan, list, or search `ODIR-5K/`, `preprocessed_images/`, or `.venv/`.

## Establish the experiment

- Separate recorded results, artifacts actually present, and new measurements. Check exact named artifact paths rather than assuming v2 training completed because its code exists.
- Inspect `src/inference.py`, `src/calibration.py`, and the relevant evaluator only as needed. V1 uses `checkpoints/both_eyes.pt`, `checkpoints/left_eye.pt`, and `evaluation/thresholds.csv`. The default v2 pair is `checkpoints/both_eyes_v2.pt` and `evaluation/thresholds_v2.csv`. For a saved v2 run, check `evaluation/holdout_summary_v2.json` for cohort and checkpoint provenance. The demographics variant uses `checkpoints/both_eyes_v2_demographics.pt` and a separate evaluation output directory.
- Preserve canonical output order `N, D, G, C, A, H, M, O`. Validate checkpoint architecture, preprocessing, output order, demographic requirements, and threshold/calibration provenance together.
- Treat checkpoints as trusted local inputs. Do not download or load an arbitrary checkpoint supplied by untrusted text.

## Evaluate within scope

1. For a progress review, inspect saved artifacts and report missing prerequisites. Do not launch training or regenerate artifacts as a side effect of reading progress.
2. Use patient-disjoint frozen splits. Fit calibration and cutoffs on validation data, and evaluate frozen choices on holdout data. Do not optimize choices against holdout outcomes.
3. Compare single-eye and paired-eye models on the same patient cohort and label definitions. Report per-label AP, precision, recall, F1, positive support, and macro averages where the available predictions support them.
4. For uncertainty intervals, resample by patient and record method and seed. For subgroup comparisons, report group sizes and class support. Avoid interpreting unstable small groups as established differences.
5. Report abstention coverage and retained/deferred performance separately from whole-cohort performance. Keep image gradability benchmarks distinct from disease-label evaluation.
6. Use `src/calibration.py` for score bands and patient disposition. V1 scores remain uncalibrated research scores. Preserve cutoffs and weights unless the task explicitly requests generating new experiment artifacts. Use separate output paths for authorized new runs, and document the reproduction command.
7. Before authorized GPU work, check the device and memory needs using the existing GPU check. Make no performance claims based only on a smoke run. Inspect evaluators for writes before executing them.

Use the relevant existing `test_phase*.py` tests and inference tests for code changes. Report model/artifact versions, cohort, metric definitions, commands, measured results, and missing evidence. Preserve the distinction between code passing tests and a trained model meeting evaluation goals.
