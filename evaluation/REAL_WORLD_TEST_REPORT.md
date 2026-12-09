# Does the brain-tumour model actually generalise? — Real-world test report

**Short answer: mostly no.** The reported **96.93%** (`accuracy.txt`) is accuracy on
curated images drawn from the *same Kaggle folder* the model trained on, split
per-image at random. On genuinely new data — a different hospital's scans, a
screenshot, a differently-windowed picture, even a non-MRI photo — the model
fails, usually with ~100% confidence. Details and reproducible scripts below.

All tests use exactly the app's preprocessing (`app.py`: resize 150×150 → tensor)
and the saved `brain_tumor_model.pth`.

---

## Why the 96.93% figure cannot be trusted as "real-world accuracy"

`train_model.py` (lines 41–47) does a per-image `random_split` with **no seed**,
uses the validation set to pick the best checkpoint, trains with **no augmentation
and no normalisation** (only `Resize` + `ToTensor`), and keeping no untouched test
set. Any near-copy of a validation image sitting in training makes its label
memorisable instead of learnable. The dataset guarantees such copies exist:

| Audit (`test_realworld.py` §A, `audit_thresholds.py`) | Value |
|---|---|
| Images in `brain-tumor-mri-dataset/` | 7,153 |
| Byte-identical duplicate files (MD5) | 740 files in 313 groups |
| Images with a perceptually-identical twin (dHash distance 0) | **2,047 (28.6%)**, largest group 43 |
| P(that twin is in training under a random 80/20 split) | ~80% per twin |

Worse, this dataset (Masoud Nickparvar merge of figshare + SARTAJ + Br35H) contains
many slices per patient — the figshare component alone is 3,064 slices from only
233 patients (~13 slices/patient). Adjacent slices of the same tumour leak across
a per-image split too, and no patient IDs exist in the folder to prevent it.
**Every public 4-class mirror of this dataset derives from these same three
sources**, so "testing on another Kaggle download" would still be testing on the
same pictures.

## Test 1 — Your WhatsApp images (`test_realworld.py` §B)

10 unique uploaded images were checked against all 7,153 training files:

- **8 of them are byte-identical copies of training files** (e.g.
  `…1.18.19 AM.jpeg` ≡ `glioma/gl-1546.jpg`). The model "predicts" those at
  99.5–100% — it has memorised them; this proves nothing about new patients.
  One copy (`meningioma/me-0054.jpg`) was even called *notumor* at 100%.
- **The other two are the same genuine external image**: the NCI "Diffuse
  Midline Glioma" MRI (visible orange-outlined tumour), once as a phone
  screenshot and once cropped. Neither is in the dataset. The model answered
  **"No Tumor" at 96.7% and 100% confidence** — confidently wrong on a real,
  visible glioma (it is a FLAIR-sequence image; training is mostly T1ce).
  This is exactly the failure mode a user uploading a screenshot/photo hits.

## Test 2 — Non-MRI inputs (`test_realworld.py` §C)

Blank pages, noise, a chessboard and ordinary photographs have no correct class;
a safe system must refuse or be unsure. The app always outputs a diagnosis:

| Input | Model says |
|---|---|
| Blank white image | No Tumor — 100.0% |
| Random noise | No Tumor — 94.1% |
| Chessboard | No Tumor — 100.0% |
| 4 ordinary photos (picsum) | No Tumor ×3, **Pituitary Tumor ×1 — all ~100%** |

`app.py` returns `softmax` argmax unconditionally: there is no MRI-input check,
no rejection threshold that works (errors occur at 99–100% confidence), no
"uncertain" outcome.

## Test 3 — Everyday image changes (`test_realworld.py` §D, 400 labelled images)

Baseline note: this sample comes from the training folder, so ~80% of it was
probably *in* training — "clean" accuracy is inflated by construction. The
meaningful column is how much survives changes never seen in training
(no augmentation was used):

| Change | Accuracy | | Change | Accuracy |
|---|---|---|---|---|
| Clean (as trained) | 99.8% | | Intensity inverted | 28.3% |
| Horizontal flip | 91.8% (glioma 79%) | | **Darker (0.5× brightness)** | **43.0%** (pituitary 1%!) |
| Rotate 15° / 30° | 88.3% / 68.3% | | **Brighter + contrast** | **43.8%** |
| Vertical flip | 54.8% | | **Centre zoom (crop 65%)** | **39.8%** (glioma 5%) |
| Gaussian noise / blur / JPEG q20 / low-res | 95–99.8% | | Mean confidence **when wrong** | **79–94%** |

A horizontal flip cannot change a tumour's type, and brightness/crop/framing are
things that *always* differ between a Kaggle slice and a real scan (scanner
windowing, screenshot cropping). Accuracy collapsing to ~40% there — while staying
100%-confident — means the network keyed on the exact pixel levels/framing of the
training folder, i.e. it memorised appearances rather than tumour features.

## Test 4 — Duplicate-aware retraining (control experiment)

`group_split_train.py` reruns the *identical* architecture/protocol, changing
only the split: perceptually-identical images (dHash = 0) are sealed into one
partition (verified zero group overlap; frozen seed). Result
(log in `group_split_train.log`; confusion via `eval_groupsplit.py`):

- Best validation accuracy **≈94%** (93.65% at the saved epoch-4 checkpoint;
  a first run reached 93.99% at epoch 6 before an environment restart
  interrupted it — two runs agree) vs the claimed 96.93%.
- Per class: glioma 87.7%, meningioma 88.5%, notumor 99.0%, pituitary 98.3%;
  errors made at 77% mean confidence.

So identical-copy leakage inflates the headline by ~3 points. Same-patient
slice leakage (undetectable here) means even ~94% remains an *upper bound*,
not a real-world estimate.

## Test 5 — Truly external hospital data: BraTS2020 (`external_brats_test.py`)

40 tumour-bearing axial slices from BraTS2020 (multi-institutional glioma MRI,
expert masks; patients/scanners never in training — downloaded from
`MaybeRichard/MedSeg-7D`), plus 32 tumour-free slices from the same volumes:

| BraTS slices | Expected | Model said |
|---|---|---|
| 40 with glioma (mask-verified, up to 6.8% tumour pixels) | glioma | **40/40 "No Tumor", 99.0% mean confidence → 0% sensitivity** |
| 32 tumour-free | notumor | 78.1% notumor, 21.9% meningioma |

`brats_grayscale_recheck.py` re-ran this four more ways (grayscale-first,
each colour channel alone — the PNGs are channel composites) to rule out an
encoding artefact: **0/40 glioma in every variant.**

Fair caveats: BraTS slices are FLAIR and skull-stripped, training slices are
mostly T1ce with skull — a big domain shift. But that shift *is* the real
world: different hospitals, sequences and preprocessing. A model that calls
every externally-acquired glioma "no tumour" at 99% confidence does not
transfer, and its default answer to anything unfamiliar is a confident
"No Tumor" — the most dangerous failure direction.

## Verdict

The model has substantially **memorised the appearance of this one Kaggle
folder**. 96.93% (and even the duplicate-aware ~94%) describes performance on
more slices from the same sources in the same format. It does **not** classify
brain tumours in real-world conditions: new sequence, new hospital, new
cropping/brightness, a screenshot, or a non-MRI photo all produce confident
nonsense, including missed tumours. **Do not present 96.93% as real-world
accuracy, and do not use this app for anything diagnostic.**

## What would have to change

1. **Honest evaluation first**: patient/source-level split (needs patient IDs —
   e.g. use the original figshare release) or at minimum the dHash-group split
   in `group_split_train.py`; fixed seed; a sealed test set never used for
   checkpoint selection; per-class confusion reporting.
2. **Deduplicate** the 740 exact + ~2,000 perceptual duplicates before training.
3. **Augmentation** matching real variation (flip/rotate/brightness/contrast/
   crop) — currently none; this alone caused most of Test 3's collapse.
4. **Input handling**: normalise intensities, verify the input is a plausible
   brain MRI slice (reject screenshots/photos/UI), and state the supported
   sequence (T1ce) instead of implying any brain image works.
5. **Uncertainty that means something**: temperature scaling / ensembles /
   MC-dropout, plus Grad-CAM checks that predictions look at the tumour;
   a confidence % that is 100% on blank pages is not a confidence.
6. **External validation** on a different institution's data (BraTS-style)
   before claiming any accuracy; expect to retrain (a pretrained backbone
   fine-tuned with the above is the usual starting point).

## Artefacts (all reproducible from this folder)

| File | What |
|---|---|
| `test_realworld.py` → `realworld_results.json` | Tests 1–3 (leakage audit, your images, negative controls, perturbations) |
| `audit_thresholds.py` | Duplicate statistics at several perceptual-hash thresholds |
| `group_split_train.py` → `group_split_train.log`, `brain_tumor_model_groupsplit.pth` | Test 4 control retraining (checkpoint is the interrupted run's epoch-4 best — not a deployment model) |
| `eval_groupsplit.py` | Confusion matrix of that checkpoint on the sealed group-held-out set |
| `external_brats_test.py` → `external_brats_results.json`, `brats_grayscale_recheck.py` | Test 5 (BraTS download + channel-variant recheck) |

Original `brain_tumor_model.pth`, `app.py`, `train_model.py` were not modified.
