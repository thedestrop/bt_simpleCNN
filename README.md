# NeuroDetect AI: Brain Tumour Classification with Explainable AI

NeuroDetect AI looks at a brain MRI scan and says which of four groups it most likely belongs to: **glioma**, **meningioma**, **pituitary tumour** or **no tumour**. It also shows **why** it made that decision, with a heatmap over the parts of the scan that most influenced the answer.

This is a student project for the **Neural Networks and Deep Learning Laboratory** (B.Tech CSE AI & ML, 4th year, 2026). It is a learning and research exercise, **not a medical device**, and it must not be used to diagnose anyone.

> 📄 **Full report:** [paper/Brain_Tumor_XAI_NNDL_Lab_Report.pdf](paper/Brain_Tumor_XAI_NNDL_Lab_Report.pdf)

---

## Why this project matters

Brain tumours are serious, and reading MRI scans takes time and expertise. Computer models can sort scans quickly, but a model that only gives an answer, with no reason attached, is hard to trust. It may be right for the wrong reasons, for example by noticing the scanner or the border of the image rather than the tumour.

So the project has two goals:

1. **Classify** brain MRI scans into the four groups.
2. **Explain** each decision and check whether the model is looking at the right things. This is called **Explainable AI (XAI)**.

---

## What it does

- **Web app:** upload an MRI image and get the predicted group, how confident the model is about each group, and a colour heatmap showing where it "looked".
- **Explanations:** four widely used XAI methods (Grad-CAM, Integrated Gradients, SHAP and LIME) are compared on the same scans.
- **Honest testing:** the model is checked on scans it never saw during training, on scans from a different hospital dataset (BraTS 2020), and on edited scans (flipped, darkened, brightened, cropped) to see how robust it is.

---

## Key findings in plain words

| What we checked | What we found |
|---|---|
| Accuracy on unseen test scans | **89.6%** correct (1,600 scans, 400 per group). Pituitary tumours were easiest; gliomas were hardest. |
| Most common mistake | Some gliomas were called "no tumour", sometimes with very high confidence. |
| Where the model looks | Only part of the evidence sits on the brain itself. About a third of it sits on the image border or the dark background, which points to **shortcut learning**. |
| Scans from another hospital (BraTS 2020) | All 40 glioma scans were called "no tumour". The heatmaps show the model was not looking at the tumour. |
| Edited scans | Darkening or cropping a scan changes many answers, so the model is **fragile** to simple changes. |
| Are the explanations trustworthy? | Grad-CAM passed the standard sanity check: its heatmaps fall apart when the model's knowledge is scrambled, as they should. |

**Bottom line:** a high accuracy score is not enough. The explanations showed that the model sometimes relies on the wrong parts of the image, which is exactly the kind of problem XAI is meant to reveal before a model is trusted.

---

## Example explanation

![Grad-CAM gallery](xai_outputs/figures/xai_gallery_correct.png)

*Each row is one test scan. The coloured areas show what each explanation method says pushed the model towards its answer.*

---

## What is in this repository

| Folder or file | What it contains |
|---|---|
| `paper/` | The final lab report (PDF) and its LaTeX source |
| `notebooks/` | A step-by-step notebook that walks through the explanations |
| `xai_outputs/` | All result figures and numbers from the XAI study |
| `xai/` | The explanation and evaluation code |
| `evaluation/` | An earlier audit of the original model (duplicates, robustness, external data) |
| `app.py`, `templates/` | The NeuroDetect AI web app |
| `train_model.py`, `model_def.py` | The model and its training script |

---

## Trying it yourself

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt

# 1. Download and arrange the public dataset (about 7,200 MRI images)
hf download BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-Dataset --repo-type dataset --local-dir data_raw/masoud
python scripts/prepare_dataset.py

# 2. Train the model (creates brain_tumor_model.pth)
python train_model.py

# 3. Start the web app, then open http://127.0.0.1:5000
python app.py

# Optional: rerun the full explainability study
python -m xai.run_xai
```

The dataset and trained model file are not stored in this repository because of their size.

---

## Data

The model uses the public **Brain Tumor MRI Dataset** by Masoud Nickparvar (built from the Figshare, SARTAJ and Br35H collections): 7,200 images, 1,800 per group. The official test split was kept sealed and used only for final results. External checks used slices from the **BraTS 2020** challenge, which come with expert-drawn tumour outlines.

---

## Limitations

- Trained on one public dataset; it does not generalise to scans from other hospitals.
- Works on single 2D images, not full 3D scans.
- Has no way to reject images that are not brain MRIs.
- Not clinically validated. **Do not use it for medical decisions.**

---

## Team

Department of Computer Science & Engineering, JIS University

- Ayushman Bhattacharya
- Debjit Das
- Ayush Mishra
- Asim Bhunia
- Abhigayan Mukherjee

---

## How to cite

If you use this work, please cite it with the details in [CITATION.cff](CITATION.cff). GitHub shows a **"Cite this repository"** button on the right-hand side of the repository page.
