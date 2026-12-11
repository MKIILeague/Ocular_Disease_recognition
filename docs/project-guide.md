# ODIR-5K dataset and machine learning project guide

**Project question:** Does using both eyes improve prediction of ODIR labels compared with using one eye or patient demographics alone, and for which labels?

**Interface goal.** Build a local research prototype that accepts color fundus photographs, visualizes the model’s eight ODIR scores, and helps users find an eye-care professional. Start with [Part 1 — Set up Python and audit the dataset](#part-1--set-up-python-and-audit-the-dataset).

The intended workflow is to confirm the image type and eye sides, check the quality of the photo pair, score the pair with ResNet-18, and present any flagged ODIR patterns with a visual explanation. Clinical confirmation belongs with an eye-care professional. If the intended input is an eye X-ray or an OCT scan, define a separate imaging task with labeled data and validation for that modality. [ODIR dataset description](https://odir2019.grand-challenge.org/dataset/), [FDA transparency principles](https://www.fda.gov/medical-devices/artificial-intelligence-enabled-medical-devices/transparency-machine-learning-enabled-medical-devices-guiding-principles)

ODIR-5K (Ocular Disease Intelligent Recognition) is a supervised image classification dataset. The original challenge describes 5,000 patients, with color fundus photographs of the left and right eyes, age, sex, and doctors’ diagnostic keywords for each eye. Shanggong Medical Technology collected the records at hospitals and medical centers in China. The use of multiple camera brands gives the images varied resolutions. Trained readers assigned patient labels using both eyes and age. [Official ODIR-2019 dataset description](https://odir2019.grand-challenge.org/dataset/)

## What is available locally

| Asset | Contents verified in this checkout |
| --- | --- |
| `ODIR-5K/ODIR-5K/data.xlsx` | 3,500 unique training patients. Each has an ID, age, sex, left and right filenames, diagnostic keywords for each eye, and eight binary patient labels. |
| `ODIR-5K/ODIR-5K/Training Images/` | 7,000 JPEGs. Both eye images are present for every patient in the workbook. |
| `ODIR-5K/ODIR-5K/Testing Images/` | 1,000 JPEGs for 500 different patient IDs. These IDs have no matching annotations in the local workbook. |
| `full_df.csv` and `preprocessed_images/` | 6,392 CSV rows and matching JPEGs for 3,358 training patients. Of these, 3,034 have two derived images and 324 have one. Use `preprocessed_images/<filename>` to open a derived image. The `filepath` column records paths from the original preprocessing environment. |

## The eight patient labels

The workbook uses `1` for an assigned label and `0` otherwise. Across the 3,500 training patients, 586 have more than one positive label, so this is a **multi-label classification** task and the counts below overlap. The challenge expects eight scores per patient in `N, D, G, C, A, H, M, O` order. [Official ODIR-2019 task](https://odir2019.grand-challenge.org/task/)

| Code | Category | Training patients with label |
| --- | --- | ---: |
| N | Normal | 1,140 |
| D | Diabetes | 1,128 |
| G | Glaucoma | 215 |
| C | Cataract | 212 |
| A | Age-related macular degeneration (AMD) | 164 |
| H | Hypertension | 103 |
| M | Pathological myopia | 174 |
| O | Other diseases or abnormalities | 979 |

**Choose the target for your unit of prediction.** For a patient-level project, start with one workbook row per `ID` and use the eight binary columns as the target. In `full_df.csv`, those patient labels repeat on the image rows, while `labels` and `target` encode one derived category per image. The vectors differ on 1,725 image rows. For example, the workbook marks patient `0` with `C` (cataract). The CSV assigns `C` to `0_left.jpg` and `N` to `0_right.jpg`, consistent with the two eye-specific keywords for that patient. If you use the CSV for an eye-level experiment, confirm the keyword-to-label mapping and document any uncertainty in the derived targets.

## Exploratory data analysis

- **Label balance and combinations.** Plot patient counts by label and a co-occurrence heatmap. Look at which labels occur together and how many positive cases are available for rare labels such as `H`.
- **Age and sex.** Summarize the recorded age and sex distributions overall and by label. Treat differences as descriptions of this sample.
- **Image quality and coverage.** Inspect a sample of left and right eye images for resolution, blur, exposure, and borders. Compare the raw and derived images and check which patient groups lose an eye or disappear from the derived CSV.

## Modeling roadmap

1. **Build one row per patient.** Start with `data.xlsx` and the original training images to retain complete eye pairs. Verify both filenames against `ID` and create fixed training, validation, and labeled holdout sets from the 3,500 patients. Keep both eyes in the same split and check that each split has positive examples for rare labels. Use the supplied testing folder for final evaluation only if matching reference labels become available.
2. **Train a classical ML baseline.** Fit one logistic regression per label using age and sex, alongside a simple baseline that predicts each label’s training prevalence. This measures how much signal the images need to add. Use `ID` and filenames for joins and use the diagnostic keywords for annotation review. Feeding keywords to the model would reveal information about the labels at training time that would be unavailable for an image-based prediction.
3. **Train a single-eye deep learning baseline.** Fine-tune a pretrained CNN such as ResNet-18 on one consistent eye per patient and predict the eight **patient** labels. Fix the side in advance or report separate left-only and right-only results. Use eight output logits, binary cross-entropy, and sigmoid scores so several labels can receive high scores together.
4. **Compare a two-eye model.** Use the same CNN to encode each eye, concatenate the two feature vectors, and predict the same eight patient labels. Reuse the patient splits and metrics so the comparison measures the effect of including the second eye. If you add age and sex, measure their contribution in a separate run.

## Evaluation and possible outcomes

Report **average precision and F1 per label**, along with the number of positive patients for each label. Macro averages give each label equal weight. Fit preprocessing and any class weights on training data, select decision thresholds on validation data, and report final results on the held-out patients. Review false positives and false negatives by label, especially for rare labels and the heterogeneous `O` category.

A finished project can include an exploratory notebook, a reproducible patient split, a table comparing the models, and a file with eight prediction scores per held-out patient. The comparison can show which categories benefit from the second eye, where the model still struggles, and whether demographics add signal. Scores describe agreement with ODIR’s annotations in this evaluation cohort. Clinical use would require validation on independent populations and imaging systems.

## What the interface can show

| Feature | First version | Evidence needed to expand it |
| --- | --- | --- |
| Image upload | Show examples of accepted color fundus JPEGs. Accept a left/right pair from the same person for the main result. Enable single-eye mode after evaluating that model separately for the selected side. | Evaluate each additional image type and camera setting. Front-of-eye phone photos, OCT scans, and screenshots fall outside the initial input scope. |
| Classification | Show the eight ODIR model scores and flag categories that meet their validation thresholds. Say whether the result uses one or both eyes. The `D` and `H` scores refer to ODIR annotations. A systemic diagnosis requires a separate clinical assessment. | To claim eye-specific findings, obtain and evaluate eye-level annotations. To identify a disease within the broad `O` category or add another disease, collect and validate more specific labels. |
| Image analysis | Show the original image, a zoom view, and a toggle for a Grad-CAM overlay for the selected label. Label it “Regions that influenced this model score.” Review examples where the overlay highlights borders, reflections, or text. | Localizing a lesion or measuring an anatomical structure requires reference markings and a separate evaluation. The ODIR patient labels do not identify lesion locations. [Grad-CAM paper](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html) |
| Doctor recommendations | Offer a general ophthalmologist or eye clinic as the starting point. If adding a provider directory, let users choose a region and filter verified listings by location and service. Explain who maintains the listings and when they were checked. | Have an eye-care professional review any rules that route patients to a subspecialty or assign urgency. Keep the directory useful even when the model returns no result. |
| Advisory | Provide short, sourced education and a fixed urgent-symptom message that appears independently of the model. Keep guidance and the model result visually distinct. | Have a clinician review patient-facing wording for the intended region and audience. Use approved content for care instructions and emergency contact details. |

### What happens after an upload

1. **Check the file and the photo.** Validate the file format and enforce byte and pixel limits before fully decoding it. Ask the uploader to confirm the eye side and that paired photos belong to the same person. Start with manually reviewed demo images. Before opening uploads, test the image-type and quality checks on labeled examples of suitable and unsuitable inputs, including poor focus, uneven exposure, and cropped retinal fields. Measure how often the checks accept unsuitable images or reject usable ones.
2. **Return an explicit result state.** Use `unsupported image`, `image quality too low`, `inconclusive`, or `research result`. Block scores and overlays for unsupported or ungradable images. Use an inconclusive state for conflicting outputs or cases covered by a validated abstention rule. When no score crosses its threshold, show “No ODIR category flagged.” Avoid a “healthy” or “all clear” message.
3. **Show what the model received and produced.** Keep each upload labeled by side and let users compare the original and overlay. If there is one eye, label the result “Patient-level estimate from one eye” and use the separately evaluated model for that side. Display scores as model scores. Probability wording requires calibration evidence. Include a short description of the dataset and model version on the results screen. [FDA transparency guiding principles](https://www.fda.gov/medical-devices/artificial-intelligence-enabled-medical-devices/transparency-machine-learning-enabled-medical-devices-guiding-principles)
4. **Keep care guidance available regardless of the score.** A draft for clinical review could read “A sudden increase in floaters, flashes of light, or a dark curtain or shadow in your vision needs urgent eye care. Go to an eye doctor or emergency department right away.” The symptom message takes precedence over the result, including a low score. [National Eye Institute retinal detachment guidance](https://www.nei.nih.gov/eye-health-information/eye-conditions-and-diseases/retinal-detachment)

## Step-by-step build plan

| Part | Build | Done when |
| --- | --- | --- |
| 1. Environment and data audit | Set up a Windows virtual environment, read both annotation files, count patients and images, and view paired sample photos. | The audit finds 3,500 labeled training patients, 7,000 raw training JPEGs, and zero missing derived files referenced by the CSV. |
| 2. Patient manifest and exploratory analysis | Create one record per patient with two paths and eight labels. Save a fixed train/validation/holdout assignment. Plot label balance, co-occurrence, and image quality examples. | Patient IDs are disjoint across splits, exact duplicate images are checked across splits, and every split has positive examples for each label. Both eye paths resolve from the repository root. |
| 3. Baselines and models | Train prevalence and demographics baselines, then a single-eye ResNet-18 and a shared-encoder two-eye model. Start at 224 × 224 pixels with aspect-ratio-preserving preprocessing. | A small batch runs end to end. A saved checkpoint plus preprocessing and label order can reproduce the same prediction for a held-out pair. |
| 4. Evaluate predictions and limits | Compare per-label average precision, precision, recall, and F1, plus macro averages. Set thresholds using validation data and freeze them before holdout evaluation. Report positive counts, confidence intervals resampled by patient, and checks by age, recorded sex, and image quality where sample sizes permit. Measure both error rates and how often the model abstains. | A results table shows which labels benefit from both eyes and where the evidence is limited. If scores will be presented as probabilities, evaluate their calibration on held-out data. |
| 5. Build the local interface | Use Streamlit for image upload, preview, predictions, a score chart, and the overlay. Keep preprocessing and inference in shared Python code so evaluation and the interface use the same transformations. Cache the model only, use approved demo images, and keep uploaded images out of disk storage and logs. | A valid demo pair shows scores and an aligned overlay. Invalid files, non-fundus examples, blurred photos, missing images, and contradictory scores produce the intended states. |
| 6. Review guidance and test generalization | Review the advisory and directory with an eye-care professional. Evaluate independently collected data that matches the intended cameras and users. RFMiD is an option for a single-eye comparison on overlapping, explicitly mapped labels. Check label definitions and the unit of prediction before comparing scores. | The demo documents its intended use and known failure cases. Any patient-facing release has independent validation, clinician review, and a review of privacy and local regulatory requirements. [RFMiD dataset paper](https://www.mdpi.com/2306-5729/6/2/14), [FDA good machine learning practice](https://www.fda.gov/medical-devices/artificial-intelligence-enabled-medical-devices/good-machine-learning-practice-medical-device-development-guiding-principles) |

### Working checklist for this checkout

Work through one item per session and review its output before continuing.

Open this folder in VS Code and install the recommended Python and Jupyter extensions. Open the [ODIR project workbook](../notebooks/odir-workbook.ipynb), then choose **Select Kernel → Python Environments → .venv**. Run each cell with **Shift+Enter**. VS Code starts the local Python kernel. For a fresh environment, install the dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

- [x] **1. Audit the local data.** The working `.venv` uses Python 3.14.5. The audit found 3,500 labeled patients, 7,000 original training JPEGs, and all 6,392 images referenced by the CSV. For patient `0`, the workbook assigns `C` to the patient. The derived CSV assigns `C` to the left image and `N` to the right image.
- [x] **2. Build the patient manifest.** `patient_manifest.csv` contains 3,500 unique patient IDs, the recorded age and sex, both original image paths, and eight binary workbook labels in `N, D, G, C, A, H, M, O` order. All 7,000 paths resolve from the repository root. To rebuild and validate the manifest, run `.\.venv\Scripts\python.exe .\scripts\build_patient_manifest.py` from the root.
- [x] **3. Fix the evaluation splits.** `patient_splits.csv` records 2,450 training, 525 validation, and 525 holdout patients using seed 42 and a 70/15/15 target. Each patient appears once, no exact image is shared across splits, and each split has positives for all eight labels. Run `.\.venv\Scripts\python.exe -m scripts.build_patient_splits` to regenerate the assignments. Step 3 in the workbook shows the per-label counts.
- [x] **4. Explore the training data.** The [ODIR workbook](../notebooks/odir-workbook.ipynb) records label counts and co-occurrence, recorded age and sex by label, original and derived image coverage and dimensions, and a visual comparison of paired photos for two training patients. Carry the findings in the workbook into the baseline and image experiments.
- [x] **5. Establish baselines.** The [ODIR workbook](../notebooks/odir-workbook.ipynb) fits the training-prevalence baseline and one age-and-recorded-sex logistic regression per label. On 525 validation patients, macro average precision was 0.146 for prevalence and 0.205 for demographics. Step 7 covers threshold selection and final holdout performance.
- [x] **6. Train the image models.** The [ODIR workbook](../notebooks/odir-workbook.ipynb) records three epochs per model with two patients per batch on the RTX 3050 Ti. Final validation macro AP was 0.478 for the left-eye model and 0.542 for the paired-eye model. Both checkpoints in `checkpoints/` reproduced a validation patient's scores on CUDA after reload.
- [x] **7. Evaluate on held-out patients.** The [ODIR workbook](../notebooks/odir-workbook.ipynb) records validation-selected [thresholds](../evaluation/thresholds.csv), holdout scores in `evaluation/holdout_scores.csv`, per-label metrics, and subgroup checks. On 525 holdout patients, paired-eye macro AP was 0.481 versus 0.429 for the left eye. The paired bootstrap 95% interval for the difference was 0.009 to 0.092. The subgroup checks use recorded age, sex, and image width. Image gradability and an abstention rule still need their own evaluation.
- [x] **8. Build the local demo.** Run `.\.venv\Scripts\python.exe -m streamlit run app.py` from the VS Code terminal and open `http://127.0.0.1:8501`. Choose **Upload photos**, add the left and right color fundus JPEGs, and confirm that the photos are from the same person and correctly labeled. The app shows eight CUDA model scores, validation thresholds, and optional Grad-CAM overlays for pairs that pass its checks. **Reviewed demo** provides sample pairs.
- [ ] **9. Review the limits.** The [ODIR workbook](../notebooks/odir-workbook.ipynb) records the ODIR coverage audit and an independent MSHF benchmark. The frozen gate accepted 149 of 156 native JPEGs graded unusable. The app supports personal experimentation on localhost. Independent disease-label validation and clinical wording review remain separate from the local demo workflow.

### Local data and saved model checks

The manifest and split files agree on all 3,500 patient IDs. Every split has positives for all eight labels. All 7,000 original image references and 6,392 derived image references resolve locally. The derived CSV covers 3,358 patients, so use the manifest for complete paired-eye coverage. Eye suffixes match their metadata, and SHA-256 checks of the referenced original images found no exact duplicates across splits.

The 525 rows in `evaluation/holdout_scores.csv` match the frozen holdout IDs and manifest labels. The following v1 metrics were calculated from those saved scores. AP uses the score ranking. Precision, recall, and F1 use each model's validation cutoff from `evaluation/thresholds.csv`. Macro averages give each ODIR label equal weight.

| Model | Macro AP | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Left-eye ResNet-18 | 0.429 | 0.449 | 0.556 | 0.463 |
| Paired-eye ResNet-18 | 0.481 | 0.407 | 0.610 | 0.475 |

These are whole-cohort results using the saved predictions. The app's image-quality and deferral rules were outside this calculation. Both v1 checkpoints are present locally. The v2 evaluator and calibration code are implemented, and a v2 result requires a trained checkpoint, its matching calibration and cutoff file, and saved holdout outputs. Those v2 assets were absent in this checkout. The demographics run uses its own checkpoint and evaluation directory.

### Step 9 clinician review checklist

Review the demo using representative paired color fundus photographs and the Step 9 evidence in the workbook. Record the checkpoint version, review date, reviewer role, requested changes, and disposition for each item.

| Item | What to check |
| --- | --- |
| Image gradability | Grade each original eye independently before seeing the gate output. Record the affected eye, whether the relevant field is visible, and whether blur, glare, exposure, or framing interferes with interpretation. |
| Unsupported or low-quality input | Check that the screen gives a clear reason and next action. Confirm that the screen withholds scores and overlays. |
| Inconclusive result | Check that the wording explains model disagreement and gives a clear path to professional review. |
| Flagged and unflagged results | Check that the screen explains how scores cross research cutoffs and that an unflagged result still directs users to appropriate care when needed. |
| Overlays and care guidance | Check examples where highlights touch borders or reflections. Review urgent symptom wording and the route to local eye care for the intended audience. |

For external testing of the disagreement rule, use de-identified, same-visit left/right pairs with patient-level reference labels. Agree on mapping and exclusions before inspecting model scores. Report coverage and error rates among deferred and retained pairs with patient-level uncertainty. The clinician review status is pending.

### Reproduce the MSHF gradability benchmark

The frozen per-image v1 results in `evaluation/mshf_v1_gate_results.csv` use Jin and colleagues' MSHF v1 conventional fundus subset and its overall-quality grades. The CSV contains source filenames, published grades, and gate outcomes. To compare both gates on the official archive, run `.\.venv\Scripts\python.exe -m scripts.evaluate_mshf_quality --archive "path/to/MSHF dataset.zip"`. The comparison writes new per-image and confusion CSVs under `evaluation/`. To read the archive remotely, install `"fsspec[http]"` in `.venv` and run the same module without `--archive`. [Jin et al., 2023](https://doi.org/10.1038/s41597-023-02188-x) · [MSHF v1 archive, CC BY 4.0](https://doi.org/10.6084/m9.figshare.21507564.v1)

## Part 1 — Set up Python and audit the dataset

This checkout uses **64-bit Python 3.14.5** in `.venv`. Run `.\.venv\Scripts\python.exe` directly from the project root. The deep learning experiments use the NVIDIA RTX 3050 Ti Laptop GPU with 4 GB of memory.

### 1. Create the environment

To recreate the environment on this machine, use the installed Python interpreter from the repository root.

```powershell
Set-Location -LiteralPath 'C:\Ocular_Disease_recognition'
& 'C:\Python314\python.exe' -m venv .venv
$odirPython = '.\.venv\Scripts\python.exe'
& $odirPython -m pip install --upgrade pip
```

### 2. Install libraries as you reach each part

| Part | Libraries | Use |
| --- | --- | --- |
| 1–2. Data and exploration | `pandas`, `openpyxl`, `pillow`, `matplotlib`, `seaborn` | Read the workbook and CSV, open photos, plot distributions, and draw co-occurrence matrices. |
| 3–4. Modeling and evaluation | `scikit-learn`, `torch`, `torchvision` | Baselines and metrics, CNN training, and consistent image transforms. |
| 5. Interface and explanations | `streamlit`, `captum` | Local web interface and Grad-CAM overlays. [Streamlit setup](https://docs.streamlit.io/get-started/installation/command-line), [Captum LayerGradCam](https://captum.ai/api/layer.html#gradcam) |

**Part 1 commands**

```powershell
$odirPython = '.\.venv\Scripts\python.exe'
& $odirPython -m pip install pandas openpyxl pillow matplotlib seaborn
& $odirPython -m pip check
& $odirPython -c "import pandas, openpyxl, PIL, matplotlib, seaborn; print('Data libraries ready')"
```

**Part 3 commands**

```powershell
$odirPython = '.\.venv\Scripts\python.exe'
& $odirPython -m pip install scikit-learn
& $odirPython -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
& $odirPython -m pip check
& $odirPython scripts/check_training_gpu.py
```

The GPU check runs a forward pass, backpropagation, and an optimizer update on two synthetic 224 × 224 images. It prints the device name after verifying the weights changed. Check memory use again for paired-eye training because the second image increases memory demand. The demographic baseline and data preparation can run on the CPU. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

**Current Windows verification status.** The project `.venv` passed a ResNet-18 weight update on the RTX 3050 Ti with PyTorch `2.11.0+cu128` and CUDA 12.8. Start with the Step 6 CUDA check in the workbook. Code Integrity event 3077 previously blocked `torch/lib/shm.dll`. The WSL 2 instructions below are available if that error returns.

**Part 5 commands**

```powershell
$odirPython = '.\.venv\Scripts\python.exe'
& $odirPython -m pip install streamlit captum
& $odirPython -m pip check
& $odirPython -c "import streamlit; from captum.attr import LayerGradCam; print('Interface libraries ready')"
& $odirPython -m streamlit hello --server.address 127.0.0.1
```

### 3. Run the first dataset checks

```powershell
$odirPython = '.\.venv\Scripts\python.exe'
& $odirPython -c "import pandas as pd; df = pd.read_excel('ODIR-5K/ODIR-5K/data.xlsx'); print('Unique labeled patients:', df['ID'].nunique())"
(Get-ChildItem -LiteralPath './ODIR-5K/ODIR-5K/Training Images' -File -Filter '*.jpg').Count
Import-Csv -Encoding utf8 -LiteralPath './full_df.csv' | Where-Object {
    -not (Test-Path -LiteralPath (Join-Path './preprocessed_images' $_.filename) -PathType Leaf)
} | Select-Object -ExpandProperty filename
```

Expect `3500`, `7000`, and an empty missing-file list. Open `0_left.jpg` and `0_right.jpg` from the training folder and match them to the workbook and derived CSV. This confirms which photo belongs in each input slot and illustrates why the choice between patient-level and image-level labels matters. Once these checks pass, the next deliverable is the patient manifest and split in Part 2.

## Step 6 — Train in WSL 2

If Windows Code Integrity blocks native PyTorch during import, WSL 2 can run Linux PyTorch wheels and access the RTX 3050 Ti through the Windows NVIDIA driver. The Linux environment can use the same local dataset at `/mnt/c/Ocular_Disease_recognition`. [Microsoft CUDA on WSL 2](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl)

**Setup status.** The signed Microsoft installer repaired WSL registration, and `wsl --version` reports 3.0.5.0. Windows requested a restart when preparing to install Ubuntu. After restarting, rerun the Ubuntu install below, then proceed to the GPU check.

### 1. Start Ubuntu on WSL 2

If Ubuntu is already listed as version `2` by `wsl --list --verbose`, open that distribution. For a fresh setup, run the install command in **PowerShell as administrator**, then restart Windows if prompted. Open Ubuntu and create a Linux username and password on first launch. [Microsoft WSL installation instructions](https://learn.microsoft.com/en-us/windows/wsl/install)

```powershell
wsl --install -d Ubuntu-24.04
```

If `wsl --list --verbose` or `wsl --install` reports `REGDB_E_CLASSNOTREG`, use Microsoft’s offline installation path. Run the signed x64 WSL MSI from the official releases page. If Virtual Machine Platform is disabled, enable it from administrator PowerShell with `dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart`. Restart if prompted, then retry the Ubuntu install. [Microsoft offline WSL instructions](https://learn.microsoft.com/en-us/windows/wsl/install#offline-install), [Official WSL releases](https://github.com/microsoft/WSL/releases/latest)

Then run these commands from PowerShell to confirm the distribution version and open Ubuntu. Substitute the installed distribution name if it differs.

```powershell
wsl --list --verbose
wsl -d Ubuntu-24.04
```

### 2. Set up Linux PyTorch and verify a GPU update

Run these commands from the **Ubuntu terminal**. The first command should list the RTX 3050 Ti. WSL gets its GPU driver from Windows. The prebuilt PyTorch wheels supply their CUDA runtime dependencies. [NVIDIA CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html), [PyTorch 2.11 CUDA wheel commands](https://pytorch.org/get-started/previous-versions/)

```bash
/usr/lib/wsl/lib/nvidia-smi
sudo apt update
sudo apt install python3-venv
python3 -m venv "$HOME/.venvs/odir-cuda"
source "$HOME/.venvs/odir-cuda/bin/activate"
python -m pip install --upgrade pip
python -m pip install pandas openpyxl pillow matplotlib seaborn scikit-learn ipykernel
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip check
cd /mnt/c/Ocular_Disease_recognition
python scripts/check_training_gpu.py
```

Continue once the script prints `Training update passed` and names the GPU. If the GPU is missing inside Ubuntu, check the distribution version and WSL GPU setup before installing training dependencies. From Windows PowerShell, `wsl --update` updates WSL. Close any active Ubuntu work before running `wsl --shutdown` to restart WSL. [Microsoft WSL troubleshooting](https://learn.microsoft.com/en-us/windows/wsl/troubleshooting)

### 3. Run the notebook with the Ubuntu kernel

1. In VS Code, install the WSL extension. From the Ubuntu repo directory, run `code .` to open the folder in a WSL window. Install the Python and Jupyter extensions in that WSL window when prompted. [VS Code WSL setup](https://code.visualstudio.com/docs/remote/wsl)
2. Open `ODIR_Workbook.ipynb`. Use **Select Kernel → Python Environments** and select `~/.venvs/odir-cuda/bin/python`. Run the earlier setup cells and the Step 6 CUDA check in that kernel.
3. Set `RUN_IMAGE_TRAINING = True`. Keep `IMAGE_EPOCHS = 3` and `IMAGE_BATCH_SIZE = 2` for the first comparison. If the paired-eye model runs out of GPU memory, lower the batch size to `1` and record the change when comparing results. The first run downloads the pretrained ResNet-18 weights.
4. Check for `Verified checkpoint replay on CUDA` for both `checkpoints/left_eye.pt` and `checkpoints/both_eyes.pt`. The notebook displays the validation results after training. A passing GPU check confirms a synthetic weight update. Step 6 is complete when both checkpoints have been written and replayed successfully.
