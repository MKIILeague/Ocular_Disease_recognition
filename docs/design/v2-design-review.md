# Preliminary Design Review (PDR): ODIR-5K v2 Clinical Decision-Support Prototype

**Project:** Ocular Disease Intelligent Recognition (ODIR-5K) Multi-Label Vision + LLM Prototype  
**Baseline Reference:** [project guide](../project-guide.md) (Steps 1–8 completed; Step 9 in progress)  
**Target Hardware:** NVIDIA RTX 3050 Ti Laptop GPU ($4\text{ GB}$ VRAM), Python 3.14.5 (`.venv`), PyTorch `2.11.0+cu128`  
**Document Purpose:** Define the engineering upgrades required to resolve model underfitting, severe class imbalance, image gradability gate failure, uncalibrated probability scores, and the absence of a grounded LLM clinical synthesis layer.

---

## 1. Current State Audit (What Has Been Done Well)

Your v1 implementation established a rigorous, reproducible scientific foundation that avoids the most common pitfalls in Kaggle ODIR-5K projects:

*   **Zero-Leakage Data Pipeline:** Built `patient_manifest.csv` ($3,500$ unique patients, $7,000$ verified raw JPEGs) and `patient_splits.csv` ($2,450$ train / $525$ val / $525$ holdout, seed $42$) with disjoint patient IDs, duplicate checks, and positive cases for all eight labels (`N, D, G, C, A, H, M, O`) in every split.
*   **Validated Research Question:** Established clear progression from prevalence baseline (Val Macro AP $= 0.146$) $\rightarrow$ demographics logistic regression ($0.205$) $\rightarrow$ single left-eye ResNet-18 (Val $0.478$, Holdout $0.429$) $\rightarrow$ paired-eye ResNet-18 (Val $0.542$, Holdout $0.481$; paired bootstrap $95\%$ CI for paired-eye gain: $[0.009, 0.092]$).
*   **Reproducible Inference & Local UI:** Verified CUDA checkpoint replay (`checkpoints/left_eye.pt`, `checkpoints/both_eyes.pt`), froze validation-selected thresholds (`evaluation/thresholds.csv`), and built `app.py` (Streamlit) with Captum `LayerGradCam`, privacy-preserving in-memory uploads, and explicit safety states.
*   **Honest External Stress-Testing:** Benchmarked the image quality gate against the independent MSHF v1 dataset (`evaluation/mshf_v1_gate_results.csv`), uncovering a critical safety gap prior to any broader testing.

---

## 2. Critical Gap Analysis (What Must Be Improved)

| Priority | System Component | Current v1 Limitation | Concrete Evidence from v1 | v2 Target Objective |
| :--- | :--- | :--- | :--- | :--- |
| **P0 (Critical)** | **Image Gradability Gate** | Heuristic gate fails to filter ungradable retinal photos. | Accepted **$149 / 156$ ($95.5\%$)** of native JPEGs graded unusable in MSHF v1. | Reduce unusable acceptance rate below $15\%$ while separating true ungradable blur from suspected Cataract (`C`) media opacity. |
| **P0 (Critical)** | **Data Augmentation & Imbalance** | No disease-specific augmentation, no rare-class oversampling, no illumination standardization across hospital cameras. | Rare classes (`H`: $103$, `A`: $164$, `M`: $174$, `C`: $212$, `G`: $215$) suffer threshold collapse; Holdout Macro AP ($0.481$) drops $-0.061$ below Val ($0.542$). | Implement CLAHE preprocessing, disease-aware Albumentations pipeline, Asymmetric/Focal weighting, and eye-level keyword auxiliary supervision. |
| **P1 (High)** | **Model Training & Backbone** | ResNet-18 trained for only $3$ epochs at batch size $2$ and $224 \times 224$ resolution. | Severe undertraining; batch size $2$ destabilizes BatchNorm; $224 \times 224$ erases microaneurysms (`D`) and vessel caliber (`H`). | Upgrade to AMP (`fp16`) + Gradient Accumulation (effective batch $16$–$32$), $320 \times 320$ or $384 \times 384$ resolution, $15$–$25$ epochs, and ConvNeXt-Tiny / EfficientNet-B2 backbone. |
| **P1 (High)** | **Calibration & Abstention** | Raw sigmoid outputs are uncalibrated; no validated abstention zone for borderline/conflicting predictions. | [project guide](../project-guide.md) forbids probability wording without calibration evidence; `inconclusive` rule is unvalidated. | Fit per-class Temperature/Platt scaling on validation set (report Holdout $\text{ECE}$ and Brier Score) and enforce a borderline uncertainty band. |
| **P1 (High)** | **LLM Clinical Analysis Layer** | UI displays raw numbers and heatmaps only; no structured clinical synthesis, biomarker verification checklist, or confirmatory test guidance. | Lacks structured translation of bilateral scores, near-threshold warnings, and comorbidities (e.g., `D` + `H`). | Build a two-stage Vision-to-LLM pipeline backed by a deterministic JSON clinical knowledge base (never raw pixel LLM diagnosis). |
| **P2 (Medium)** | **Multimodal Demographics Fusion** | Age and sex are evaluated only as a standalone logistic regression baseline. | Demographics alone achieved $0.205$ Val Macro AP, indicating non-trivial prior signal (e.g., `A`, `C`, `H` correlate with age). | Run a controlled ablation comparing Paired-Eye Vision Only vs. Paired-Eye Vision + Age/Sex Fusion Head on identical `patient_splits.csv`. |

---

## 3. Domain Research Specification & Knowledge Base (8 ODIR-5K Categories)

This table serves as the **single source of truth** for two modules in v2:
1.  **Training Pipeline (`src/augmentation.py`):** Governs class-aware augmentation rules and exclusions.
2.  **Grounded Clinical Knowledge Base (`knowledge/odir_clinical_kb.json`):** Grounds the LLM analysis layer so it cannot hallucinate unverified biomarkers or treatments.

| Code | Category | Visible Retinal Biomarkers | Disease-Specific Augmentation (and Strict Exclusions) | Standard Clinical Treatment & Confirmatory Workup (for LLM Output) |
| :--- | :--- | :--- | :--- | :--- |
| **N** | **Normal** | Clear optic disc, distinct macula/fovea, intact fine and major vessels. | Mild rotation ($\pm 15^\circ$), horizontal flip (with left/right side-swap awareness), slight brightness jitter. **Avoid:** Heavy blur (mimics Cataract `C`). | Routine annual or biennial dilated eye exams; UV protection; baseline screening. *(UI rule: Never output "healthy/all clear"—use "No ODIR category flagged.")* |
| **D** | **Diabetes** | Microaneurysms, dot/blot hemorrhages, hard and soft exudates. | Green-channel CLAHE (maximizes DR lesion contrast), subtle zoom/crop, random rotation ($\pm 15^\circ$). **Avoid:** Aggressive hue shifts (masks red microaneurysms). | **Tests:** HbA1c, blood pressure, OCT (for diabetic macular edema), fluorescein angiography. **Treatment:** Glycemic/BP control; intravitreal anti-VEGF, focal/panretinal laser photocoagulation, or vitrectomy for advanced stages. |
| **G** | **Glaucoma** | Enlarged optic cup relative to optic disc (high cup-to-disc ratio), neuroretinal rim thinning. | Random rotation ($\pm 15^\circ$), mild scale/translation around optic nerve head, green-channel contrast enhancement. **Avoid:** Elastic distortion or heavy cropping that warps/cuts off optic disc geometry. | **Tests:** Tonometry (IOP), visual field perimetry, RNFL OCT, pachymetry. **Treatment:** IOP-lowering drops (prostaglandin analogs, beta-blockers), selective laser trabeculoplasty (SLT), or MIGS/filtration surgery. |
| **C** | **Cataract** | Lens opacity causing media haze and absent or blurred anatomical structures. | Controlled brightness/contrast scaling, mild Gaussian noise, rotation. **Avoid:** Applying Gaussian blur to *non-cataract* training samples (causes healthy blurry scans to trigger `C`). | **Tests:** Slit-lamp biomicroscopy, visual acuity/glare testing, B-scan ultrasound if retina is obscured. **Treatment:** Updated refraction/anti-glare lighting in mild cases; phacoemulsification with IOL implantation when vision-impairing. |
| **A** | **AMD** | Drusen deposits, geographic atrophy, choroidal neovascularization (CNV) in the macula. | Rotation paired with moderate color jitter (proven high AMD sensitivity), macular-centered gentle zoom. **Avoid:** Cutout / Random Erasing over the central macula. | **Tests:** Macular OCT, OCT-angiography (OCTA), Amsler grid. **Treatment:** Dry AMD: AREDS2 supplements, smoking cessation, Amsler monitoring. Wet AMD: Intravitreal anti-VEGF (ranibizumab, aflibercept, faricimab). |
| **H** | **Hypertension** | Generalized arteriolar narrowing, AV nicking, flame hemorrhages. | Green-channel CLAHE, fine-scale sharpening, gentle rotation/translation, heavy minority oversampling. **Avoid:** Low-resolution downscaling (destroys subtle vessel caliber ratios). | **Tests:** Systemic blood pressure monitoring, cardiovascular/renal workup. **Treatment:** Lifestyle modification and antihypertensive therapy coordinated with primary care/cardiology; urgent referral if papilledema is suspected. |
| **M** | **Pathological Myopia** | Peri-papillary atrophy, tessellated fundus, lacquer cracks, posterior staphyloma. | Rotation, mild scale jitter, controlled luminance shifts, targeted oversampling. **Avoid:** Extreme contrast clipping that washes out choroidal tessellation patterns. | **Tests:** Axial length/refraction, dilated peripheral retinal exam, macular OCT. **Treatment:** Corrective lenses, routine peripheral monitoring for retinal tears/detachment, anti-VEGF for myopic CNV. |
| **O** | **Other Diseases** | Heterogeneous anomalies (e.g., macular epiretinal membrane, retinal vein occlusion, drusen, laser scars). | Mix of rotation, flips, mild CLAHE, and sub-cluster MixUp guided by doctor diagnostic keywords. **Avoid:** Treating `O` as a homogeneous single texture. | **Tests:** Etiology-specific ophthalmology workup (OCT for epiretinal membrane/macular hole, vascular workup for occlusions). **Treatment:** Targeted subspecialty care (e.g., vitrectomy for vision-threatening macular traction). |

---

## 4. Target System Architecture (v2)

```text
[User Upload: Left & Right Fundus JPEGs + Optional Age/Sex]
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│ STAGE 1: Ingestion & Dual-Check Gradability Gate         │
│  1. File/Byte/Pixel validation & FOV circular crop       │
│  2. Objective IQA (Blur, Exposure, Illumination, FOV)    │
│  3. Lightweight Neural Gradability Classifier (MSHF-cal) │
│  -> Route: [Unsupported] | [Low Quality] | [Pass]        │
│     (Note: Uniform haze routed with Cataract-Aware flag) │
└──────────────────────────┬───────────────────────────────┘
                           │ (Pass)
                           ▼
┌──────────────────────────────────────────────────────────┐
│ STAGE 2: Shared Preprocessing + Paired-Eye Vision Model  │
│  1. Aspect-preserving circular crop -> 320x320/384x384   │
│  2. Dual-branch input: RGB + Optional CLAHE-Green view   │
│  3. Shared Backbone (ConvNeXt-Tiny / EfficientNet-B2)    │
│  4. Bilateral Fusion + Optional Age/Sex MLP Head         │
│  5. Aux Eye-Level Heads (trained via data.xlsx keywords) │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│ STAGE 3: Calibration, Thresholding & Spatial Attribution │
│  1. Per-class Temperature/Platt Calibration (Val-fitted) │
│  2. 3-State Banding: [Flagged] [Borderline] [Not Flagged]│
│  3. Abstention Rule -> [Inconclusive] if conflict/blur   │
│  4. Captum LayerGradCam -> Spatial Quadrant Summary      │
└──────────────────────────┬───────────────────────────────┘
                           │ (Strict Structured JSON Payload)
                           ▼
┌──────────────────────────────────────────────────────────┐
│ STAGE 4: Grounded LLM Clinical Analysis Synthesizer      │
│  Inputs: JSON Payload + knowledge/odir_clinical_kb.json  │
│  Engine: Local Ollama (privacy-first) OR API + Fallback  │
│  Outputs (Strict JSON Schema):                           │
│    1. Bilateral Summary & Comorbidity Flags (e.g., D+H)  │
│    2. Anatomical Biomarker Verification Checklist        │
│    3. Recommended Confirmatory Diagnostics               │
│    4. Standard Treatment Pathways & Triage Urgency       │
│  Guardrails: Zero diagnosis claims; fixed urgent banner  │
└──────────────────────────────────────────────────────────┘
```

---

## 5. Detailed Subsystem Engineering Specifications

### 5.1 Resolving Paired-Eye Label Leakage (Multi-Task Auxiliary Supervision)
In ODIR-5K, patient `0` has Cataract (`C`) only in the left eye and Normal (`N`) in the right eye, yet the patient-level label marks `C = 1`.
*   **Design:** Parse `Left-Diagnostic Keywords` and `Right-Diagnostic Keywords` in `ODIR-5K/ODIR-5K/data.xlsx` strictly inside the training pipeline to construct **auxiliary eye-level targets** ($\mathbf{y}_L, \mathbf{y}_R \in \{0,1\}^8$) alongside the primary patient-level target ($\mathbf{y}_{\text{pat}} \in \{0,1\}^8$).
*   **Loss Function:**
    $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{patient}}(\hat{\mathbf{y}}_{\text{pat}}, \mathbf{y}_{\text{pat}}) + \lambda_{\text{aux}} \cdot \frac{1}{2}\Big(\mathcal{L}_{\text{eye}}(\hat{\mathbf{y}}_L, \mathbf{y}_L) + \mathcal{L}_{\text{eye}}(\hat{\mathbf{y}}_R, \mathbf{y}_R)\Big)$$
    where $\lambda_{\text{aux}} \in [0.2, 0.4]$.
*   **Leakage Guardrail:** Diagnostic keywords are **never** fed as model inputs—they are used solely as auxiliary training targets and never touched during validation or holdout inference.

### 5.2 Disease-Specific Augmentation & Imbalance Handling (`src/augmentation.py`)
What augmentation treats in this pipeline:
1.  **Minority-Class Threshold Collapse:** Use inverse-frequency square-root sampling (`WeightedRandomSampler`) on the $2,450$ training patients so rare classes (`H`, `A`, `M`, `G`, `C`) appear frequently enough to stabilize gradient updates without excessive duplicate memorization.
2.  **Cross-Hospital Domain Shift:** Apply automated black-border circular FOV cropping followed by controlled **LAB-space / Green-channel CLAHE** (`clipLimit=2.0, tileGridSize=(8,8)`) before normalization.
3.  **Anatomical Preservation (Label-Conditional Transforms):**
    *   Inspect the sample's positive label vector during `__getitem__` to select safe transforms per the Section 3 table:
        *   If `C == 0`: **Disable** Gaussian/Motion Blur.
        *   If `D == 1`: **Disable** aggressive Hue shift; boost CLAHE probability ($p = 0.7$).
        *   If `G == 1`: **Disable** ElasticTransform/GridDistortion and aggressive RandomResizedCrop (keep `scale=(0.90, 1.0)`).
        *   If `A == 1`: **Disable** CoarseDropout/Cutout over the central macular zone; allow gentle color jitter.
        *   If `H == 1`: Maintain high input resolution ($\ge 320 \times 320$); apply fine sharpening and green-channel CLAHE.
    *   **Horizontal Flip Side-Consistency:** Because left and right optic discs are anatomically mirrored, flipping a left eye produces a valid right-eye geometry; if applying horizontal flip to both eyes in a pair, swap the left/right feature slot consistently or apply flips independently only to the shared CNN encoder before pooling.
4.  **Loss Function:** Use **Asymmetric Loss (ASL)** or class-weighted `BCEWithLogitsLoss` with clamped `pos_weight` ($\max = 8.0$) so `H` ($103$ cases) does not explode gradients.

### 5.3 Hardware-Aware Training Recipe (RTX 3050 Ti, $4\text{ GB}$ VRAM)
*   **Backbone Selection:** Replace ResNet-18 with **`convnext_tiny`** (LayerNorm—immune to small micro-batch instability!) or **`tf_efficientnet_b2`** via `timm` / `torchvision`.
*   **Memory Budget Controls:**
    *   Input resolution: $320 \times 320$ (or $384 \times 384$ with gradient checkpointing).
    *   Precision: `torch.amp.autocast(device_type='cuda', dtype=torch.float16)` + `torch.amp.GradScaler('cuda')`.
    *   Micro-batch size: $2$ patients ($4$ images per step) with **Gradient Accumulation $= 8$** $\rightarrow$ effective batch size $= 16$ patients ($32$ images).
*   **Optimization Schedule:** `AdamW` (backbone LR $= 1\times 10^{-4}$, head LR $= 5\times 10^{-4}$, weight decay $= 1\times 10^{-2}$), linear warmup ($2$ epochs) + Cosine Annealing over $20$ epochs, Early Stopping (patience $= 5$) monitoring Validation Macro AP.

### 5.4 Gradability Gate Overhaul (Fixing the $149/156$ MSHF Failure)
*   **Root Cause:** Simple pixel/file checks cannot detect out-of-focus blur, dark/overexposed exposure, severe glare, or non-fundus images.
*   **v2 Gate Design (`src/quality_gate.py`):**
    1.  **Structural Check:** Verify circular retinal FOV occupancy ($> 35\%$ of frame), red/green channel dominance (reject grayscale X-rays, OCT scans, screenshots, and front-of-eye photos).
    2.  **Quantitative Photometric Metrics (computed inside the FOV mask only, excluding black borders):**
        *   Focus sharpness via Laplacian variance & Tenengrad gradient energy.
        *   Exposure clipping ratio (fraction of pixels $< 10$ or $> 245$ in luminance).
        *   Vessel/edge contrast index in the green channel.
    3.  **Learned Gradability Classifier:** Train/calibrate a lightweight `MobileNetV3-Small` binary gradability scorer (with $5$-fold CV on MSHF v1 or external EyeQ labels, strictly held out from test metrics) to output a gradability score $q \in [0, 1]$.
    4.  **Cataract-Aware Routing:** If an image passes domain/exposure/FOV checks but exhibits uniform optical haze (low high-frequency vessel energy with intact circular fundus silhouette), allow inference **with an explicit quality warning** (`"Media opacity detected — underlying retinal conditions such as Diabetes or AMD may be obscured"`). Reject true motion blur, heavy glare, cropped frames, or non-fundus photos as `image quality too low` or `unsupported image`.
*   **Acceptance Criterion:** Re-run `scripts/evaluate_mshf_quality.py` and reduce unusable acceptance from $149/156$ ($95.5\%$) to $\le 23/156$ ($\le 15\%$) while maintaining $\ge 85\%$ acceptance on usable scans.

### 5.5 Calibration & Abstention Layer (`src/calibration.py`)
*   **Per-Class Calibration:** Fit temperature scaling ($T_c$) or Platt scaling on validation logits (`patient_splits.csv` validation split, $n = 525$) for each of the $8$ classes.
*   **Holdout Verification:** Report Expected Calibration Error ($\text{ECE}$) and Brier Score per class on the $525$ holdout patients before and after calibration.
*   **3-State Threshold Banding & Abstention:**
    *   Let $\tau_c$ be the validation-selected F1/Youden threshold for class $c$, and $\delta_c = 0.05$ be the borderline margin:
        *   $\hat{p}_c \ge \tau_c + \delta_c \rightarrow$ `Flagged`
        *   $\tau_c - \delta_c \le \hat{p}_c < \tau_c + \delta_c \rightarrow$ `Borderline`
        *   $\hat{p}_c < \tau_c - \delta_c \rightarrow$ `Not Flagged`
    *   Trigger `inconclusive` state when: (a) `Normal (N)` is `Flagged` simultaneously with a high-confidence pathology (`D, G, C, A, H, M`), or (b) all flagged labels fall strictly inside the `Borderline` band on a degraded-quality image.

### 5.6 Two-Stage Vision-to-LLM Clinical Analysis Layer (`src/llm_analyzer.py`)
*   **Core Principle:** The LLM **never** diagnoses raw fundus pixels. It acts strictly as a clinical synthesis and communication engine constrained by the calibrated Vision JSON payload and `knowledge/odir_clinical_kb.json`.
*   **Input JSON Schema (passed from Vision Stage to LLM):**
    ```json
    {
      "model_version": "odir_v2_convnext_tiny_paired",
      "result_state": "research_result",
      "patient_metadata": {"age": 62, "sex": "M", "eyes_provided": "both"},
      "image_quality": {
        "left": {"status": "pass", "gradability_score": 0.91, "media_opacity_warning": false},
        "right": {"status": "pass", "gradability_score": 0.74, "media_opacity_warning": true}
      },
      "predictions": [
        {"code": "D", "label": "Diabetes", "calibrated_score": 0.84, "threshold": 0.42, "band": "Flagged", "left_aux_score": 0.81, "right_aux_score": 0.78, "gradcam_region": "posterior_pole_macula"},
        {"code": "H", "label": "Hypertension", "calibrated_score": 0.39, "threshold": 0.36, "band": "Borderline", "left_aux_score": 0.41, "right_aux_score": 0.34, "gradcam_region": "superior_vascular_arcade"}
      ]
    }
    ```
*   **Required LLM Output Sections (Strict JSON + Rendered Markdown in `app.py`):**
    1.  **Bilateral Summary:** Compares left vs. right auxiliary cues, notes any media opacity caveats (e.g., if `C` is flagged or `media_opacity_warning` is true), and flags systemic comorbidity patterns (e.g., `D` + `H` combined vascular risk).
    2.  **Anatomical Biomarker Verification Guide:** Pulls exact biomarkers from `odir_clinical_kb.json` for each `Flagged` or `Borderline` class so a reviewing clinician knows what to inspect alongside the Grad-CAM overlay.
    3.  **Recommended Confirmatory Diagnostics:** Lists modalities fundus photography cannot replace (e.g., OCT for `A`/`O`, IOP & visual fields for `G`, HbA1c/BP for `D`/`H`).
    4.  **Standard Clinical Care Pathways & Triage:** Summarizes standard management options and routine vs. prompt ophthalmology referral while reinforcing research-only status.
*   **Backend & Privacy Requirement:** Support local inference via **Ollama** (e.g., `llama3.1:8b` or `qwen2.5:7b`—zero external data transfer) as default, with optional API provider adapter via environment variable, plus a **deterministic rule-based template fallback** if no LLM runtime is active. Never log uploaded images or patient identifiers to disk.

---

## 6. Evaluation Protocol & Success Gates

Every v2 change MUST be evaluated on the **exact frozen `patient_splits.csv`** ($2,450 / 525 / 525$) to allow apples-to-apples comparison against v1:

| Metric | v1 Baseline (Holdout, $n=525$) | v2 Target Gate |
| :--- | :--- | :--- |
| Paired-Eye Holdout Macro AP | $0.481$ | $\ge 0.580$ (with positive bootstrap CI gain over v1) |
| Rare-Class Mean AP (`G, C, A, H, M`) | Tracked in `holdout_scores.csv` | $\ge +0.10$ absolute gain over v1 |
| Holdout Macro F1 (Frozen Val Thresholds) | Tracked in `holdout_scores.csv` | $\ge +0.08$ absolute gain over v1 |
| Calibration ($\text{ECE}$ on Holdout) | Unmeasured | $\le 0.05$ after per-class calibration |
| MSHF v1 Unusable Acceptance Rate | $149 / 156$ ($95.5\%$) | $\le 15\%$ ($\le 23 / 156$) |
| LLM Grounding Audit | N/A | $100\%$ schema validity; $0$ out-of-KB treatment hallucinations on $20$ test cases |

---

## 7. Phased Implementation Roadmap

*   **Phase 1 — Foundation & Knowledge Base:** Create `knowledge/odir_clinical_kb.json`, modularize shared preprocessing (`src/preprocessing.py`), and extract eye-level auxiliary targets from `data.xlsx` without touching `patient_splits.csv`.
*   **Phase 2 — Disease-Specific Augmentation & Imbalance Pipeline:** Build `src/augmentation.py` (Albumentations + CLAHE + label-conditional safety rules) and `WeightedRandomSampler`. Verify visually on sample images before training.
*   **Phase 3 — v2 Model Training (RTX 3050 Ti):** Build `scripts/train_v2.py` with `convnext_tiny`, AMP `fp16`, Gradient Accumulation, ASL/weighted BCE, multi-task eye auxiliary heads, and demographics fusion ablation.
*   **Phase 4 — Calibration, Thresholding & Gradability Gate Overhaul:** Build `src/calibration.py` and upgrade `src/quality_gate.py`; re-benchmark on `evaluation/mshf_v1_gate_results.csv` and `evaluation/holdout_scores_v2.csv`.
*   **Phase 5 — Vision-to-LLM Analyzer & Streamlit v2 UI:** Build `src/llm_analyzer.py`, integrate all four clinical analysis sections, CLAHE view toggle, borderline/inconclusive states, and Step 9 Clinician Review Audit Export into `app.py`.