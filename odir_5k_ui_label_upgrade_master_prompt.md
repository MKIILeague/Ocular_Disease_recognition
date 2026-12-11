# ODIR-5K UI Label & Results Presentation Upgrade — Master Prompt

Save this file in the root of your repository (`C:\Ocular_Disease_recognition`) and paste the **Codex Master Prompt** below into a fresh Codex session to upgrade your Streamlit results screen without changing any trained checkpoints or validation threshold math.

---

## Plain-Language Label Mapping Reference

| Code | Current Label | Improved User-Facing Label | Plain-Language Subtitle |
| :--- | :--- | :--- | :--- |
| `N` | Normal pattern (ODIR N) | **Typical retinal appearance (baseline check)** | Shown separately as a reference indicator—not an "all clear" medical clearance. |
| `D` | Diabetes | **Diabetic retinal signs** | Patterns linked to diabetes-related changes in retinal blood vessels (not a blood-sugar diagnosis). |
| `G` | Glaucoma | **Optic nerve signs (glaucoma pattern)** | Changes around the optic nerve head that warrant eye-pressure and nerve evaluation. |
| `C` | Cataract | **Lens clouding signs (cataract pattern)** | Haze or reduced retinal clarity consistent with lens opacity; can also hide deeper findings. |
| `A` | Age-related macular degeneration | **Central retina signs (AMD pattern)** | Patterns in the macula, the central area responsible for sharp straight-ahead vision. |
| `H` | Hypertension | **Blood-pressure vessel signs (hypertensive pattern)** | Retinal blood vessel narrowing or stress patterns linked to elevated blood pressure (not a BP diagnosis). |
| `M` | Pathological myopia | **High-nearsightedness retinal signs (myopic pattern)** | Structural stretching or thinning patterns seen in severe nearsightedness. |
| `O` | Other findings | **Other retinal abnormalities** | Broad research catch-all for less common retinal findings outside the six named groups above. |

---

## Copy-Paste Codex Master Prompt

```text
You are upgrading the user-facing ODIR category labeling and results presentation in this local Streamlit research prototype (`C:\Ocular_Disease_recognition`).

STRICT WORKSPACE RULES:
- NEVER recursively scan, list, or search `ODIR-5K/`, `preprocessed_images/`, or `.venv/`.
- Read only targeted project files first: `AGENTS.md`, `ODIR_PROJECT_GUIDE.md`, `app.py`, `scripts/demo_inference.py`, and `evaluation/thresholds.csv`.
- Do NOT retrain models, alter checkpoint weights, modify `evaluation/thresholds.csv`, or change the underlying `N, D, G, C, A, H, M, O` prediction/threshold math.
- Respect every constraint in `AGENTS.md` and `ODIR_PROJECT_GUIDE.md`.

PROBLEM TO SOLVE:
Currently, the Streamlit UI displays a raw 4-column table (`ODIR category | Score | Cutoff | Band`) in fixed `N, D, G, C, A, H, M, O` order with raw decimals (e.g., `0.437` vs `0.190` Flagged, `0.002` vs `0.875` Not Flagged, `0.361` vs `0.376` Borderline). Non-technical users cannot easily interpret why different categories have different cutoffs, why `Normal pattern (ODIR N)` appears in the same alert list as diseases, or what medical terms like `Pathological myopia` and `Other findings` mean.

NON-NEGOTIABLE CLINICAL & TRANSPARENCY GUARDRAILS:
1. NEVER label uncalibrated v1 scores as "probabilities", "likelihood", "confidence", or "% chance of disease".
2. NEVER display "Healthy", "Normal eye", or "All clear" messages—even when no disease category is flagged or when `N` is high. When no disease pattern is flagged, state "No ODIR disease pattern crossed its research cutoff" and keep eye-care guidance visible.
3. Explicitly frame `D` and `H` as retinal image patterns associated with diabetes or hypertension—never as systemic diagnoses.
4. Preserve the exact existing band rules (`Flagged`, `Borderline`, `Not Flagged` using the validation cutoff and ±0.05 borderline rule already implemented in code) and verify exact numerical parity with `evaluation/thresholds.csv`.

IMPLEMENTATION SPECIFICATION:

### 1. Create a Centralized Label & Presentation Config
Create `scripts/odir_display.py` (or add cleanly to `scripts/demo_inference.py` if `AGENTS.md` prefers minimal files) containing structured metadata for all 8 ODIR codes (`N, D, G, C, A, H, M, O`):
- `code`: `"N"`, `"D"`, `"G"`, `"C"`, `"A"`, `"H"`, `"M"`, `"O"`
- `role`: `"baseline"` for `N`; `"finding"` for `D, G, C, A, H, M, O`
- `display_name`:
  - `N`: "Typical retinal appearance (baseline check)"
  - `D`: "Diabetic retinal signs"
  - `G`: "Optic nerve signs (glaucoma pattern)"
  - `C`: "Lens clouding signs (cataract pattern)"
  - `A`: "Central retina signs (AMD pattern)"
  - `H`: "Blood-pressure vessel signs (hypertensive pattern)"
  - `M`: "High-nearsightedness retinal signs (myopic pattern)"
  - `O`: "Other retinal abnormalities"
- `plain_description`: 1 concise, non-alarmist plain-English sentence explaining what retinal feature/area the pattern relates to (explicitly noting for `D` and `H` that it is not a systemic diagnosis, for `C` that clouding can obscure deeper views, and for `O` that it covers varied findings outside the 6 named groups).
- `eyecare_note`: Short educational note on what an eye-care professional typically checks (e.g., dilated retinal exam, eye pressure/optic nerve check, OCT scan, or slit-lamp exam)—clearly framed as general information, not a prescription or triage directive.

### 2. Add a Plain-Language Relative Signal Helper (No Probability Claims)
Write a pure, unit-testable helper function `describe_signal_relative_to_cutoff(score: float, cutoff: float, band: str, borderline_margin: float = 0.05)` that translates raw score-vs-cutoff position into clear human language without converting uncalibrated scores to percentages:
- If `band == "Flagged"`:
  - `margin = score - cutoff`
  - If `margin >= max(0.15, borderline_margin * 3)`: `"Clearly above research cutoff"`
  - Else: `"Above research cutoff"`
- If `band == "Borderline"`:
  - If `score >= cutoff`: `"Near cutoff (slightly above)"`
  - Else: `"Near cutoff (just below)"`
- If `band == "Not Flagged"`:
  - If `cutoff - score >= 0.15`: `"Well below research cutoff"`
  - Else: `"Below research cutoff"`

Also compute a normalized visual gauge position (`0.0` to `1.0`) anchored so the category's own `cutoff` always sits at the **same visual marker position (e.g., 50%)** across all rows:
- Map `score` in `[0, cutoff]` piecewise linearly to `[0.0, 0.50]`
- Map `score` in `[cutoff, 1.0]` piecewise linearly to `[0.50, 1.0]`
Explain in a subtle caption: "Each bar is aligned so the vertical marker is that category's own research cutoff, allowing side-by-side comparison."

### 3. Redesign the Results View in `app.py` (3-Layer Progressive Disclosure)
Keep all existing upload checks, quality gates, Grad-CAM controls, and urgent-symptom guidance intact, and upgrade the score display into three clean layers:

**Layer 1 — Top Plain-Language Summary Banner**
- Summarize the 7 finding categories (`D, G, C, A, H, M, O`) in one plain sentence:
  - Example when findings exist: **"2 retinal patterns flagged for follow-up review (Diabetic retinal signs, Other retinal abnormalities)."** Plus mention any borderline finding categories if present.
  - Example when none flagged: **"No ODIR disease pattern crossed its research cutoff."**
- Show `N` ("Typical retinal appearance — baseline check") as a separate muted metadata badge underneath (e.g., `Baseline normal-appearance indicator: Near cutoff — research reference only, not an all-clear`), never mixed into the disease alert rows.
- Include a concise 1-line explainer: *"These are uncalibrated v1 research pattern scores compared against each category's validation cutoff—not a medical diagnosis or percentage risk."*

**Layer 2 — Prioritized User-Friendly Findings Cards / Rows**
- Display the 7 finding categories (`D, G, C, A, H, M, O`) sorted automatically by:
  1. Band priority: `Flagged` → `Borderline` → `Not Flagged`
  2. Within each band: highest `(score - cutoff)` first.
- Show **Flagged** and **Borderline** categories prominently as clean scannable cards/rows containing:
  - Plain-language **Display Name** + colored status pill (`Flagged` / `Borderline`)
  - 1-line **Plain Description**
  - **Relative Signal Label** (e.g., `Clearly above research cutoff`) + **cutoff-aligned visual bar** with a vertical cutoff tick mark
  - Small inline `eyecare_note` or Grad-CAM quick-select hint where applicable
- Group **Not Flagged** categories neatly below (either in a compact muted list or inside a clean `st.expander("Not flagged categories (N)", expanded=False)` so the screen stays uncluttered and readable at a glance).

**Layer 3 — Expandable Technical Research Table (Audit View)**
- Place the full 8-row numeric table (`N, D, G, C, A, H, M, O` in canonical ODIR order) inside `st.expander("Technical research scores & validation cutoffs", expanded=False)`.
- Columns: `Code`, `ODIR category`, `Display label`, `Raw score`, `Validation cutoff`, `Diff from cutoff`, `Band`.
- Keep the existing note explaining the uncalibrated v1 scores and the ±0.05 borderline band.

### 4. Sync Grad-CAM Selector & Demo Labels
- Wherever `app.py` lets the user pick a category for Grad-CAM overlays, show the improved user-friendly label alongside the code (e.g., `Diabetic retinal signs (D)`), while still mapping cleanly to the exact model output index.

### 5. Verification Plan (Execute Before Finishing)
1. First summarize your exact planned edits and wait for my confirmation only if `AGENTS.md` requires it; otherwise implement cleanly.
2. Add lightweight unit tests (e.g., `tests/test_odir_display.py` or a script check) verifying:
   - All 8 ODIR codes map cleanly in canonical order (`N, D, G, C, A, H, M, O`).
   - Band classification matches the existing v1 cutoff logic identically on sample vectors (including the case `N=0.361/0.376`, `D=0.437/0.190`, `O=0.208/0.156`).
   - Piecewise cutoff-aligned bar position puts `score == cutoff` at exactly `0.50`, `score == 0.0` at `0.0`, and `score == 1.0` at `1.0`.
   - No forbidden wording (`probability`, `% chance`, `healthy`, `all clear`) appears in generated user strings.
3. Run the unit tests and syntax-check `app.py` using `.\.venv\Scripts\python.exe`.
4. Report the exact files changed, test outputs, and how to preview the updated Streamlit interface locally.
```