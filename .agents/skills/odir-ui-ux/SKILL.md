---
name: odir-ui-ux
description: Improve the ODIR Streamlit interface, findings presentation, accessibility, and image-viewing controls. Use for app design and interaction changes, including visual review. Model training and metric evaluation belong to other workflows.
---

# ODIR UI and UX

Read repository `AGENTS.md` and the relevant sections of `ODIR_PROJECT_GUIDE.md`. Start with `app.py` and `scripts/odir_display.py`, then inspect only dependencies needed for the requested change.

## Workspace and model boundaries

- Never recursively scan, list, or search `ODIR-5K/`, `preprocessed_images/`, or `.venv/`. Use targeted paths and exclude these directories from repository discovery.
- Use `.\.venv\Scripts\python.exe` from the repository root.
- Presentation tasks preserve checkpoints, `evaluation/thresholds.csv`, prediction order `N, D, G, C, A, H, M, O`, calibration, score bands, and abstention behavior.
- Reuse bands from the inference result. `src/calibration.py` owns the boundaries, including the upper borderline boundary being flagged. Cutoff-aligned bars describe score position and must not classify results independently.

## Design workflow

1. Identify the specific screen and task. For an implementation request, briefly state the edits and continue within scope. For a design-only request, provide the requested proposal without changing application code.
2. Reuse the Streamlit theme in `.streamlit/config.toml` and existing controls. Establish clear hierarchy, consistent spacing, readable text, and layouts that wrap on narrow screens. Use native Streamlit widgets where practical. Use status text alongside color and give visual gauges an equivalent text description.
3. Keep the `N` baseline separate from the seven findings. Sort finding rows by band and then score minus cutoff. Keep all eight unrounded values available in the canonical-order audit table.
4. Preserve upload confirmation, image quality gates, urgent-symptom guidance, clinician exports, and Grad-CAM's exact code-to-output mapping. Keep the active model version visible and distinguish calibrated v2 output from uncalibrated v1 output.
5. Describe D and H as retinal patterns associated with diabetes or hypertension. Avoid diagnostic clearance and risk-percentage claims. Use `scripts/odir_display.py` as the shared label source. Do not represent Grad-CAM as lesion localization.
6. Use existing demo pairs for preview. If browser tools and the required demo assets are available, inspect desktop and narrow layouts and exercise the affected controls. When the preview cannot run, the mocked Streamlit AppTest cases in `tests/test_quality_gate.py` can check research results and inconclusive states. Report which visual checks remain pending.

## Verification and delivery

For results presentation changes, run the display and app-state tests, adding regression coverage only when needed.

```powershell
.\.venv\Scripts\python.exe -m py_compile app.py scripts/odir_display.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_odir_display.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_quality_gate.py -v
```

Report changed files, verification results, visual checks actually performed, and material limitations. The local preview runs with `.\.venv\Scripts\python.exe -m streamlit run app.py` at `http://127.0.0.1:8501`. Reuse an existing server when it serves this checkout.
