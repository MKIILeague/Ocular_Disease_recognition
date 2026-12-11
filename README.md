# Ocular Disease Recognition

Local research prototype for eight ODIR patient labels using single-eye and paired-eye ResNet-18 models. Includes a Streamlit interface, Grad-CAM explanations, a research notebook, and data preparation scripts.

This is a research demo. Clinical review and independent disease validation remain pending. See [deployment](docs/deployment.md) to run the upload-only CPU container.

## Repository layout

| Path | Contents |
| --- | --- |
| [`app.py`](app.py) | Streamlit demo for paired retinal photos |
| [`src/`](src/) | Image quality, inference, calibration, and clinical explanations |
| [`scripts/`](scripts/) and [`tests/`](tests/) | Data preparation, training, evaluation, and automated checks |
| [`notebooks/odir-workbook.ipynb`](notebooks/odir-workbook.ipynb) | Runnable research notebook for exploration and experiments |
| [`docs/`](docs/) | [Project guide and recorded results](docs/project-guide.md), [v2 design review](docs/design/v2-design-review.md), and [Codex workflows](docs/codex-skills.md) |

## Setup on Windows

The existing project was run with 64-bit Python 3.14.5 and an NVIDIA RTX 3050 Ti. Image training requires CUDA. The Streamlit app can also run inference on CPU.

Run from the repository root in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/check_training_gpu.py
```

## Data and model assets

Obtain ODIR data separately under its applicable terms. Dataset files, patient metadata, generated predictions, model checkpoints, and the virtual environment are excluded from Git.

Restore these local paths before using the notebook and demo:

- `ODIR-5K/ODIR-5K/data.xlsx`
- `ODIR-5K/ODIR-5K/Training Images/` and `Testing Images/`
- `full_df.csv` and `preprocessed_images/` for derived image exploration
- `checkpoints/left_eye.pt` and `checkpoints/both_eyes.pt` from a trusted source, or reproduce training in the notebook

Rebuild patient metadata and fixed splits:

```powershell
.\.venv\Scripts\python.exe scripts/build_patient_manifest.py
.\.venv\Scripts\python.exe -m scripts.build_patient_splits
```

Open [the research notebook](notebooks/odir-workbook.ipynb), select `.venv` as the kernel, and follow the numbered steps for exploration, training, and evaluation. The tracked notebook is kept without saved outputs. The included `evaluation/thresholds.csv` belongs to the recorded model run; regenerate thresholds when retraining.

## Verify v2 Phase 1

From the repository root, use the existing frozen manifest and split CSVs.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.build_eye_aux_targets
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_phase1.py -v
```

The builder writes `evaluation/eye_aux_targets.csv` with 2,450 training IDs, two eight-label vectors, and one mask per eye. A mask of `0` excludes that eye's entire vector from auxiliary supervision. The output stays local under the existing evaluation directory ignore rule.

## Verify v2 Phase 2

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.build_eye_aux_targets
.\.venv\Scripts\python.exe -m scripts.verify_augmentations --seed 42
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase*.py" -v
```

Open `evaluation/augmentation_audit.png` for one raw training eye and three augmented views per category. The audit command also prints one simulated sampler epoch. Regenerating the auxiliary CSV adds two optional Other subtype labels. The training dataset uses those labels only to match same-side MixUp donors with the same subtype and patient targets. Validation and holdout load patient targets and deterministic image transforms directly from the frozen data.

## Verify and train v2 Phase 3

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase*.py" -v
.\.venv\Scripts\python.exe -m scripts.train_v2 --smoke-test
.\.venv\Scripts\python.exe -m scripts.train_v2 --smoke-test --loss wbce --use-demographics
```

The smoke runs each use 10 training microbatches and report peak allocated and reserved CUDA memory. The first run may download the TorchVision weights into `checkpoints/.torch-hub/`. Run the full vision-only recipe with `.\.venv\Scripts\python.exe -m scripts.train_v2` after the smoke check. The best validation checkpoint is saved to `checkpoints/both_eyes_v2.pt`. Add `--use-demographics` for the separate `checkpoints/both_eyes_v2_demographics.pt` run.

## Verify v2 Phase 4

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase*.py" -v
.\.venv\Scripts\python.exe -m scripts.evaluate_mshf_quality
.\.venv\Scripts\python.exe -m scripts.evaluate_v2
```

The MSHF benchmark writes `evaluation/mshf_v2_gate_results.csv` and `evaluation/mshf_v2_confusion.csv`. Use `--archive "path/to/MSHF dataset.zip"` for a local copy. Remote ZIP access needs `fsspec[http]`. The native-JPEG rows are the primary comparison with the frozen v1 benchmark. The optional gradability classifier requires an independent development cohort with patient groups for nested cross-validation.

The model evaluator needs the trained v2 checkpoint. It writes `thresholds_v2.csv`, `holdout_scores_v2.csv`, `holdout_metrics_v2.csv`, and `holdout_summary_v2.json` under `evaluation/`. Calibration and threshold fitting use the 525 validation patients. The whole-cohort holdout comparison uses the model ranking for AP and the base validation cutoffs for F1. The confidence bands and input-quality decisions govern the separate abstention audit, which reports exact-match and labelwise accuracy for both patient groups. Use `--checkpoint` and a separate `--output-dir` to report the demographics ablation.

## Run the Phase 5 Streamlit interface

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If Streamlit asks for an email on first launch, press Enter to skip. Open http://127.0.0.1:8501 and choose a demo pair or upload correctly labeled left/right color fundus photos from the same person. The v2 model needs a matching `checkpoints/both_eyes_v2.pt` and `evaluation/thresholds_v2.csv`. The interface labels v1 fallback scores as uncalibrated.

The default analyzer uses an installed model on the local Ollama endpoint when available, then falls back to the clinical knowledge base. Set `ODIR_OLLAMA_MODEL` to select an installed local model such as `qwen2.5:7b`. Set `ODIR_LLM_BACKEND=fallback` to use the knowledge base directly. The optional remote adapter accepts `ODIR_LLM_BACKEND=api` with an HTTPS chat-completions URL in `ODIR_LLM_API_URL`, the model in `ODIR_LLM_API_MODEL`, and a key in `ODIR_LLM_API_KEY`. It sends a request only after the API button is clicked. Photos, identifiers, age, and sex stay local. Both formats in the Step 9 export are generated in memory.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

## Preparing a GitHub change

Clear notebook outputs before committing. Use `git status --short` and `git diff --cached --stat` to review staged changes. Keep dataset files, patient metadata, checkpoints, generated evaluation outputs, logs, and local notes in the ignored paths defined in [`.gitignore`](.gitignore).
