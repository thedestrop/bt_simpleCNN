# NeuroDetect AI — Brain Tumor MRI Classification

A PyTorch CNN classifier and Flask web application for classifying brain MRI scans into four categories: **Glioma**, **Meningioma**, **Pituitary**, and **No Tumor**.

> [!WARNING]
> **Educational & Research Use Only — Not for Clinical Diagnosis.**  
> As documented in [evaluation/REAL_WORLD_TEST_REPORT.md](evaluation/REAL_WORLD_TEST_REPORT.md), the baseline model was trained on a single curated Kaggle dataset without augmentation or patient-level splitting and does **not** generalize reliably to external hospital scans, screenshots, or out-of-distribution inputs.

---

## Project Structure

```text
.
├── app.py                        # Flask web server & /predict API endpoint
├── train_model.py                # SimpleCNN training script (80/20 random split)
├── class_indices.json            # Class label index mapping
├── accuracy.txt                  # Best validation accuracy recorded by train_model.py
├── requirements.txt              # Python dependencies
├── .gitignore                    # Excludes dataset, .pth weights, uploads, and local images
├── templates/
│   ├── index.html                # Landing page
│   └── prediction.html           # Drag-and-drop MRI upload & prediction UI
└── evaluation/
    ├── REAL_WORLD_TEST_REPORT.md # Generalization & leakage audit report
    ├── test_realworld.py         # Duplicate audit, negative controls, perturbation suite
    ├── audit_thresholds.py       # Perceptual hash duplicate clustering analysis
    ├── group_split_train.py      # Duplicate-aware (dHash) control retraining
    ├── eval_groupsplit.py        # Confusion matrix on group-held-out validation split
    ├── external_brats_test.py    # External BraTS2020 FLAIR slice evaluation
    ├── brats_grayscale_recheck.py# Channel/grayscale ablation on BraTS2020 slices
    ├── realworld_results.json    # Saved results from test_realworld.py
    └── external_brats_results.json # Saved results from external_brats_test.py
```

---

## Model Overview

- **Architecture (`SimpleCNN`)**: 3 convolutional blocks (`Conv2d` 3→32→64→128 + `ReLU` + `MaxPool2d(2, 2)`), followed by `Dropout(0.5)` and a 2-layer MLP (`128 * 18 * 18` → `512` → `4`).
- **Input Preprocessing**: Images are converted to RGB, resized to `150 × 150`, and converted to tensors (`[0, 1]`).
- **Classes** (`class_indices.json`): `glioma` (0), `meningioma` (1), `notumor` (2), `pituitary` (3).

---

## Setup & Usage

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Prepare the Dataset

The MRI dataset (`brain-tumor-mri-dataset/`, 7,153 images, ~154 MB) and trained weights (`brain_tumor_model.pth`, ~81 MB) are excluded from Git due to repository size limits.

Place the 4-class dataset folder in the project root with this structure:

```text
brain-tumor-mri-dataset/
├── glioma/
├── meningioma/
├── notumor/
└── pituitary/
```

*(Compatible with the 4-class Kaggle Brain Tumor MRI Dataset combining figshare, SARTAJ, and Br35H slices.)*

### 3. Train the Model

```bash
python train_model.py
```

This trains `SimpleCNN` for 16 epochs using an 80/20 split and saves:
- `brain_tumor_model.pth`
- `class_indices.json`
- `accuracy.txt`

### 4. Run the Web Application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser to access the web interface (`/` and `/prediction`).

---

## Evaluation & Generalization Findings

An independent audit in [`evaluation/REAL_WORLD_TEST_REPORT.md`](evaluation/REAL_WORLD_TEST_REPORT.md) tested whether the headline `96.93%` validation accuracy reflects real-world performance:

- **Dataset leakage**: 740 exact duplicate files and 2,047 perceptually identical images (dHash distance 0) exist in `brain-tumor-mri-dataset/`. Under duplicate-aware group splitting (`evaluation/group_split_train.py`), validation accuracy drops to ~93.65%–93.99% (still an upper bound due to multiple slices per patient).
- **Perturbation sensitivity**: Without data augmentation, darkening (`0.5×`) or center cropping (`65%`) drops accuracy on a 400-image sample to `43.0%` and `39.8%` respectively.
- **Out-of-distribution inputs**: Blank images, noise, and ordinary photos receive high-confidence (`94%–100%`) predictions because `app.py` applies softmax argmax with no OOD rejection.
- **External hospital data (BraTS2020)**: On 40 external FLAIR glioma slices (`evaluation/external_brats_test.py`), sensitivity was `0%` (`40/40` predicted as `No Tumor` at `99.0%` mean confidence).

See [`evaluation/REAL_WORLD_TEST_REPORT.md`](evaluation/REAL_WORLD_TEST_REPORT.md) for full details and reproduction commands.
