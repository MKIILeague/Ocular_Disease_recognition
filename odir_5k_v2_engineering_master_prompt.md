# ODIR-5K v2 Engineering Master Prompt Pack

Use this file to engineer the v2 upgrades with an AI coding assistant (Cursor, Claude Code, GitHub Copilot Workspace, Windsurf, or Gemini) inside your `C:\Ocular_Disease_recognition` repository.

**How to use:**
1.  Save `PDR_ODIR_V2_UPGRADE.md` in the root of your repository alongside `ODIR_PROJECT_GUIDE.md`.
2.  Paste **Section A (System & Context Master Prompt)** at the start of your coding session so the agent knows your exact repo structure, hardware limits, and clinical guardrails.
3.  Run **Section B (Phased Execution Prompts 1 through 5)** one phase at a time, verifying each test gate before advancing.

---

## Section A: System & Context Master Prompt (Paste First)

```text
You are a Senior Medical AI & Computer Vision Engineer upgrading my existing local ODIR-5K Ocular Disease Recognition research prototype at `C:\Ocular_Disease_recognition`.

### 1. Existing Repository & Frozen Constraints
Read `ODIR_PROJECT_GUIDE.md` and `PDR_ODIR_V2_UPGRADE.md` before writing code. Respect all existing verified assets:
- Python environment: `.\.venv\Scripts\python.exe` (Python 3.14.5, PyTorch 2.11.0+cu128).
- GPU Constraint: **NVIDIA RTX 3050 Ti Laptop GPU with 4 GB VRAM**. Every training script MUST use mixed precision (`torch.amp.autocast('cuda', dtype=torch.float16)` + `GradScaler`) and gradient accumulation so peak VRAM stays safely under 3.4 GB.
- Frozen splits: NEVER modify `patient_splits.csv` (2,450 train / 525 val / 525 holdout, seed 42) or `patient_manifest.csv` (3,500 patients, label order `N, D, G, C, A, H, M, O`). All v2 metrics must be directly comparable to v1 (`evaluation/holdout_scores.csv`, Holdout Macro AP = 0.481).
- Zero data leakage: Diagnostic keywords in `ODIR-5K/ODIR-5K/data.xlsx` may ONLY be used to create auxiliary eye-level training labels on the training split. NEVER pass keywords as model features or use them at validation/holdout/inference time.
- Shared transforms: Keep preprocessing and inference in modular `src/` Python modules imported by both training/evaluation scripts and `app.py` (Streamlit).
- Privacy & Clinical Safety: Uploaded images in `app.py` must remain strictly in memory (never written to disk or logs). Never output a "healthy" or "all clear" message—use "No ODIR category flagged." Keep the urgent retinal-symptom banner permanently visible regardless of model scores.

### 2. Embedded Domain Rules (8 ODIR-5K Categories)
All augmentation logic and clinical LLM outputs MUST strictly obey these category rules:
- **N (Normal):** Clear disc, fovea, intact vessels. Augment: mild rotation (+/-15 deg), horizontal flip (side-aware), slight brightness jitter. AVOID: heavy blur (mimics Cataract).
- **D (Diabetes):** Microaneurysms, dot/blot hemorrhages, hard/soft exudates. Augment: green-channel CLAHE, subtle zoom/crop, rotation. AVOID: aggressive hue shifts.
- **G (Glaucoma):** High cup-to-disc ratio, rim thinning. Augment: rotation (+/-15 deg), mild optic-disc-safe scale/translation, green-channel contrast. AVOID: elastic distortion or heavy cropping cutting off the optic disc.
- **C (Cataract):** Media opacity/haze, blurred structures. Augment: brightness/contrast scaling, mild Gaussian noise, rotation. AVOID: applying Gaussian blur to non-cataract training classes.
- **A (AMD):** Drusen, geographic atrophy, CNV in macula. Augment: rotation + moderate color jitter, gentle macular zoom. AVOID: cutout/random erasing over central macula.
- **H (Hypertension):** Arteriolar narrowing, AV nicking, flame hemorrhages. Augment: green-channel CLAHE, fine sharpening, gentle rotation/translation, heavy minority oversampling. AVOID: low-res downscaling destroying vessel ratios.
- **M (Pathological Myopia):** Peri-papillary atrophy, tessellated fundus, lacquer cracks, staphyloma. Augment: rotation, mild scale jitter, controlled luminance shifts, targeted oversampling. AVOID: extreme contrast clipping washing out choroidal tessellation.
- **O (Other):** Heterogeneous (epiretinal membrane, vein occlusion, laser scars). Augment: rotation, flips, mild CLAHE, keyword-clustered MixUp. AVOID: treating O as homogeneous.

### 3. Working Style
- Inspect existing files (`app.py`, `scripts/`, `requirements.txt`) before editing.
- Produce clean, type-hinted, testable Python code with concise unit/smoke tests for every module.
- After each phase, provide the exact PowerShell verification command using `.\.venv\Scripts\python.exe`.

Confirm you have inspected the workspace and list the exact files you see before starting Phase 1.
```

---

## Section B: Phased Execution Prompts

### Phase 1 Prompt — Clinical Knowledge Base, Shared Preprocessing & Eye-Level Targets

```text
Execute **Phase 1** from `PDR_ODIR_V2_UPGRADE.md`:

1. Create `knowledge/odir_clinical_kb.json` containing structured, clinically grounded entries for all 8 ODIR categories (`N, D, G, C, A, H, M, O`). Each entry must include:
   - `code`, `name`, `anatomical_zone`
   - `retinal_biomarkers` (list of strings)
   - `confirmatory_diagnostics` (list of clinical exams/imaging)
   - `standard_treatment_overview` (patient-safe educational summary)
   - `comorbidity_notes` (e.g., `D` + `H` vascular synergy, `C` masking `D`/`A`)
   - `triage_guidance` (non-diagnostic routing guidance)
   - Global `urgent_red_flags` banner text (floaters, flashes, dark curtain -> immediate emergency eye care) and mandatory `research_disclaimer`.

2. Create `src/preprocessing.py`:
   - Implement circular fundus FOV auto-cropping (removes black camera borders while preserving aspect ratio).
   - Implement green-channel / LAB CLAHE contrast enhancement (`apply_clahe`) as a toggleable, deterministic transform.
   - Support configurable target resolution (default `320` for RTX 3050 Ti balance).

3. Create `scripts/build_eye_aux_targets.py`:
   - Read `ODIR-5K/ODIR-5K/data.xlsx` and `patient_manifest.csv`.
   - Parse `Left-Diagnostic Keywords` and `Right-Diagnostic Keywords` into conservative 8-label binary auxiliary vectors (`left_N..left_O`, `right_N..right_O`) plus a confidence/mask flag indicating whether the keyword mapping was unambiguous.
   - Save `evaluation/eye_aux_targets.csv` keyed by `ID` without modifying `patient_manifest.csv` or `patient_splits.csv`.
   - Print an audit table showing how many unilateral cases (like patient `0` with Left=`C`, Right=`N`) were resolved.

Write a quick verification test script and give me the PowerShell commands to run and validate Phase 1.
```

---

### Phase 2 Prompt — Disease-Specific Augmentation & Imbalance Sampler

```text
Execute **Phase 2** from `PDR_ODIR_V2_UPGRADE.md`:

1. Check if `albumentations` and `opencv-python-headless` are in `.venv` / `requirements.txt`; provide the exact install command if needed.

2. Create `src/augmentation.py`:
   - Implement `DiseaseAwareFundusAugmentor` using Albumentations that accepts `(image, eye_labels)` and dynamically enforces ALL Section 3 domain rules:
     - Never apply Gaussian/motion blur when `C == 0`.
     - Never apply strong hue jitter when `D == 1`; elevate CLAHE application probability.
     - Never apply elastic distortion or aggressive cropping (`scale < 0.90`) when `G == 1`.
     - Never apply CoarseDropout/Cutout over the central macular region when `A == 1`.
     - Apply fine sharpening + CLAHE for `H == 1`; avoid extreme contrast clipping for `M == 1`.
   - Implement a paired-eye PyTorch `Dataset` (`PairedODIRDataset`) in `src/dataset.py` that:
     - Loads raw left/right images using `patient_manifest.csv` + `patient_splits.csv` + `evaluation/eye_aux_targets.csv`.
     - Applies circular FOV crop + `DiseaseAwareFundusAugmentor` during training, and deterministic FOV crop + resize + optional CLAHE during val/holdout.
     - Returns left tensor, right tensor, normalized demographics tensor (`age`, `sex`), patient-level 8-label target, auxiliary eye-level targets, and masks.
   - Implement `build_rare_class_sampler` (`WeightedRandomSampler` using inverse square-root label frequencies on the training split only) so `H`, `A`, `M`, `G`, `C` are oversampled cleanly.

3. Create `scripts/verify_augmentations.py`:
   - Generate a visual contact sheet (`evaluation/augmentation_audit.png`) showing 1 raw vs. 3 augmented samples for each of the 8 classes (`N, D, G, C, A, H, M, O`) so I can visually inspect anatomical preservation before training.
   - Print effective sampled class counts over 1 simulated epoch of `WeightedRandomSampler`.
```

---

### Phase 3 Prompt — RTX 3050 Ti v2 Vision Model Training & Ablation

```text
Execute **Phase 3** from `PDR_ODIR_V2_UPGRADE.md`:

1. Create `src/losses.py`:
   - Implement Asymmetric Loss (`AsymmetricLossOptimized`) for multi-label classification alongside clamped `pos_weight` BCE (`max_pos_weight=8.0`) as a configurable choice.
   - Implement the combined multi-task loss:
     `L_total = L_patient + lambda_aux * 0.5 * (L_left_aux + L_right_aux)` with masking for uncertain eye-level keyword mappings.

2. Create `src/model_v2.py`:
   - Implement `PairedEyeODIRModel` using `torchvision.models.convnext_tiny(weights='DEFAULT')` (LayerNorm-based so small micro-batches remain stable on 4 GB VRAM).
   - Shared visual encoder extracts left embedding `f_L` and right embedding `f_R`.
   - Include:
     - Auxiliary eye-level linear heads (`head_eye(f_L)`, `head_eye(f_R)`).
     - Bilateral fusion vector: `[f_L, f_R, |f_L - f_R|, f_L * f_R]` (captures both unilateral asymmetry and bilateral symmetry).
     - Optional demographics MLP branch (`use_demographics=True/False`) fusing standardized age and recorded sex for clean ablation.
     - Primary 8-logit patient classification head.
   - Expose a clean target layer hook compatible with `captum.attr.LayerGradCam`.

3. Create `scripts/train_v2.py`:
   - CLI flags: `--resolution 320`, `--epochs 20`, `--batch-size 2`, `--grad-accum 8`, `--use-demographics`, `--lambda-aux 0.3`, `--loss asl|wbce`, `--seed 42`.
   - Use `torch.amp.autocast('cuda', dtype=torch.float16)` + `GradScaler`, `AdamW` with differential LR (`backbone=1e-4`, `head=5e-4`), 2-epoch linear warmup + CosineAnnealingLR, gradient clipping (`max_norm=1.0`), and Early Stopping on Validation Macro AP (patience=5).
   - Save best checkpoint to `checkpoints/both_eyes_v2.pt` (storing model weights, config, preprocessing params, label order, and best val metrics) and log VRAM peak usage.
   - Include a `--smoke-test` flag that runs 10 steps on CUDA to confirm peak VRAM < 3.4 GB and weight updates succeed before I launch full training.
```

---

### Phase 4 Prompt — MSHF Gradability Gate Fix, Calibration & Holdout Evaluation

```text
Execute **Phase 4** from `PDR_ODIR_V2_UPGRADE.md`:

1. Upgrade the image quality gate in `src/quality_gate.py`:
   - Diagnose why the v1 gate accepted 149/156 unusable MSHF images by inspecting `scripts/evaluate_mshf_quality.py` and `evaluation/mshf_v1_gate_results.csv`.
   - Implement a multi-stage gate:
     a) Domain & FOV validity check (reject non-fundus color profiles, screenshots, grayscale scans, tiny/cropped FOVs).
     b) In-FOV photometric metrics (Laplacian variance, Tenengrad focus energy, dark/bright exposure clipping ratio, green-channel vessel contrast).
     c) Cataract-aware haze distinction: differentiate severe motion blur/glare/underexposure (`image quality too low`) from uniform optical haze with intact fundus geometry (`pass_with_opacity_warning`).
     d) Optional lightweight gradability classifier calibration with cross-validation so thresholds are validated honestly without leaking test labels.
   - Update `scripts/evaluate_mshf_quality.py` to output a side-by-side v1 vs. v2 confusion matrix (usable acceptance vs. unusable rejection).

2. Create `src/calibration.py` and `scripts/evaluate_v2.py`:
   - Fit per-class Temperature Scaling / Platt Scaling on the 525 validation patients (`patient_splits.csv`).
   - Select per-class decision thresholds (`evaluation/thresholds_v2.csv`) on validation data optimizing F1 (with minimum recall floor for rare classes if appropriate).
   - Define the 3-state banding (`Flagged`, `Borderline` within `+/- 0.05` of threshold, `Not Flagged`) and the formal `inconclusive` abstention rule.
   - Evaluate on the 525 holdout patients (`evaluation/holdout_scores_v2.csv`):
     - Per-label AP, Precision, Recall, F1, Positive Count, and Macro averages.
     - Paired bootstrap 95% CI comparing v2 vs. v1 Holdout Macro AP (`0.481`).
     - Calibration metrics: Expected Calibration Error (ECE) and Brier Score before vs. after calibration.
     - Abstention rate and accuracy on retained vs. deferred cases.
```

---

### Phase 5 Prompt — Two-Stage Vision-to-LLM Analyzer & Streamlit v2 App

```text
Execute **Phase 5** from `PDR_ODIR_V2_UPGRADE.md`:

1. Create `src/llm_analyzer.py`:
   - Load `knowledge/odir_clinical_kb.json`.
   - Implement `build_vision_payload(...)` that converts calibrated patient scores, left/right auxiliary scores, 3-state bands, quality gate results (including `media_opacity_warning`), patient age/sex, and Captum Grad-CAM spatial quadrant summary (e.g., optic disc / macula / superior-inferior arcades) into a strict, PII-free JSON payload.
   - Implement `generate_clinical_analysis(payload, backend="auto")` supporting:
     - **Local Ollama backend** (`http://127.0.0.1:11434`, e.g., `qwen2.5:7b` or `llama3.1:8b`) for 100% offline privacy.
     - **Optional API adapter** (configurable via environment variable, never hardcoding keys).
     - **Deterministic Grounded Fallback** that generates the exact same 4-section structured JSON directly from `knowledge/odir_clinical_kb.json` if no LLM server is running.
   - Enforce a strict JSON response schema with 4 sections:
     1. `bilateral_summary` (compares left vs. right, flags comorbidities like `D`+`H`, warns if `C`/haze obscures retina)
     2. `anatomical_biomarker_checklist` (mapped strictly from KB for Flagged/Borderline labels)
     3. `recommended_confirmatory_tests` (OCT, IOP/visual fields, HbA1c/BP, etc.)
     4. `clinical_care_pathways_and_triage` (educational treatment overview + urgency routing + research-only disclaimer)
   - Add a schema validator (`validate_llm_output`) that blocks hallucinated diagnoses or "healthy/all clear" phrasing.

2. Upgrade `app.py` (Streamlit v2):
   - Use `src/quality_gate.py`, `src/preprocessing.py`, `checkpoints/both_eyes_v2.pt` (with clean fallback to v1 checkpoint if v2 isn't trained yet), `src/calibration.py`, and `src/llm_analyzer.py`.
   - Keep the **Urgent Retinal Symptom Banner** permanently visible at the top regardless of result state.
   - Display explicit states: `unsupported image`, `image quality too low`, `inconclusive`, or `research result`. Block scores/overlays/LLM analysis on unsupported or low-quality inputs.
   - Add interactive **Original / CLAHE Vessel View / Grad-CAM Overlay** toggles for both left and right eyes.
   - Render calibrated scores with 3-state badges (`Flagged`, `Borderline`, `Not Flagged`) and the structured 4-section LLM Clinical Analysis panel.
   - Add a **Step 9 Clinician Review Export** button that downloads a de-identified Markdown/JSON review sheet (scores, gate metrics, LLM report, reviewer checklist fields) in-memory without ever saving uploaded photos to disk.

3. Provide unit tests (`tests/test_llm_analyzer.py`, `tests/test_quality_gate.py`) and exact PowerShell commands to run tests and launch `app.py`.
```