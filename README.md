# NeuroDetect AI — Brain Tumor MRI Classification

A PyTorch CNN classifier and Flask web application for classifying brain MRI scans into four categories: **Glioma**, **Meningioma**, **Pituitary**, and **No Tumor**, now with **Explainable AI (XAI)**: every prediction is explained with **Grad-CAM**, and the model is audited with **Integrated Gradients**, **GradientSHAP** and **LIME**.


---

## Project Structure

```text
.
├── app.py                        # Flask web server; /predict returns prediction + Grad-CAM heatmap
├── model_def.py                  # Shared SimpleCNN definition and preprocessing
├── train_model.py                # SimpleCNN training script (seeded 80/20 split, saves training_history.json)
├── scripts/prepare_dataset.py    # Lays out the Kaggle Training/Testing splits
├── xai/
│   ├── core.py                   # Grad-CAM, Integrated Gradients, GradientSHAP, LIME + evaluation metrics
│   └── run_xai.py                # Runs all XAI experiments -> xai_outputs/ and paper/figures, paper/generated
├── xai_outputs/                  # XAI figures (PNG) and xai_results.json from the latest run
├── notebooks/XAI_Brain_Tumor_MRI.ipynb  # Interactive XAI walkthrough
├── paper/                        # LaTeX lab report (NN & DL Lab format): main.tex, sections/, main.pdf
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

The MRI dataset and trained weights (`brain_tumor_model.pth`, ~81 MB) are excluded from Git due to repository size limits.
Download the 4-class Brain Tumor MRI dataset (Nickparvar; figshare + SARTAJ + Br35H; the Hugging Face mirror is the balanced 7,200-image release, 1,800 per class) and lay it out:

```bash
hf download BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-Dataset --repo-type dataset --local-dir data_raw/masoud
python scripts/prepare_dataset.py
```

This creates `brain-tumor-mri-dataset/<class>/` (official Training split, used for the 80/20 train/validation split)
and `brain-tumor-mri-dataset-test/<class>/` (official Testing split, **sealed**: used only for test metrics and XAI).

### 3. Train the Model

```bash
python train_model.py
```

This trains `SimpleCNN` for 16 epochs using a seeded 80/20 split and saves:
- `brain_tumor_model.pth`
- `class_indices.json`
- `accuracy.txt` (best validation accuracy)
- `training_history.json`

### 4. Run the Web Application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser to access the web interface (`/` and `/prediction`).
The prediction page shows the predicted class, the probability of every class and a **Grad-CAM heatmap** of the regions that drove the decision.

---

## Explainable AI (XAI)

| Technique | Role |
|---|---|
| **Grad-CAM** (primary) | Class-discriminative heatmap from the last convolutional layer; served with every prediction |
| **Integrated Gradients** | Pixel attributions along the path from a black baseline (completeness axiom) |
| **GradientSHAP** | Expected-gradients approximation of SHAP values against real training scans |
| **LIME** | Model-agnostic superpixel surrogate explanation |

Run the full study (about 15-30 min on CPU):

```bash
python -m xai.run_xai            # add --quick for a fast smoke test
```

It evaluates the model on the sealed test split and measures the explanations:
- deletion/insertion **faithfulness** against a random baseline
- **head-region energy**, to check whether the evidence lies on the anatomy or the background
- **localisation** against expert tumour masks on external BraTS 2020 slices
- **stability** under flip, brightness, contrast and crop perturbations
- the **parameter-randomisation sanity check**

Figures go to `xai_outputs/figures/` and numbers to `xai_outputs/xai_results.json`. The LaTeX tables and figures for the report go to `paper/generated/` and `paper/figures/`.
The notebook `notebooks/XAI_Brain_Tumor_MRI.ipynb` walks through the methods interactively.

### Build the report

```bash
cd paper && latexmk -pdf main.tex
```

---

## Earlier Evaluation & Generalization Findings

An earlier audit of the original model (trained on a 7,153-image copy of the dataset) in [`evaluation/REAL_WORLD_TEST_REPORT.md`](evaluation/REAL_WORLD_TEST_REPORT.md) tested whether the headline `96.93%` validation accuracy reflects real-world performance:

- **Dataset leakage**: 740 exact duplicate files and 2,047 perceptually identical images (dHash distance 0) exist in `brain-tumor-mri-dataset/`. Under duplicate-aware group splitting (`evaluation/group_split_train.py`), validation accuracy drops to ~93.65%–93.99% (still an upper bound due to multiple slices per patient).
- **Perturbation sensitivity**: Without data augmentation, darkening (`0.5×`) or center cropping (`65%`) drops accuracy on a 400-image sample to `43.0%` and `39.8%` respectively.
- **Out-of-distribution inputs**: Blank images, noise, and ordinary photos receive high-confidence (`94%–100%`) predictions because `app.py` applies softmax argmax with no OOD rejection.
- **External hospital data (BraTS2020)**: On 40 external FLAIR glioma slices (`evaluation/external_brats_test.py`), sensitivity was `0%` (`40/40` predicted as `No Tumor` at `99.0%` mean confidence).

See [`evaluation/REAL_WORLD_TEST_REPORT.md`](evaluation/REAL_WORLD_TEST_REPORT.md) for full details and reproduction commands.
