# Ocular Disease Recognition

Local research prototype for eight ODIR patient labels using single-eye and paired-eye ResNet-18 models. Includes a Streamlit interface, Grad-CAM explanations, a research notebook, and data preparation scripts.

See [the project guide](ODIR_PROJECT_GUIDE.md) for the experiment plan and recorded results. This is a research demo; clinical review and independent disease validation remain pending.

## Setup on Windows

The existing project was run with 64-bit Python 3.14.5 and an NVIDIA RTX 3050 Ti. Image training and inference currently require CUDA.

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

Open `ODIR_Workbook.ipynb`, select `.venv` as the kernel, and follow the numbered steps for exploration, training, and evaluation. The included `evaluation/thresholds.csv` belongs to the recorded model run; regenerate thresholds when retraining.

## Run the interface

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If Streamlit asks for an email on first launch, press Enter to skip. Open http://127.0.0.1:8501 and choose a reviewed demo pair or upload correctly labeled left/right color fundus photos from the same person.

## Publish to GitHub

Create an empty repository in your GitHub account, then run:

```powershell
git remote add origin https://github.com/YOUR_USERNAME/Ocular_Disease_recognition.git
git push -u origin main
```

The local repository is initialized separately from GitHub. Review staged files before committing; notebook outputs may contain local dataset examples.
