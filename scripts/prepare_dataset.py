"""Lay out the 4-class Brain Tumor MRI dataset (Nickparvar: figshare + SARTAJ + Br35H)
in the folders this project expects.

Input : data_raw/masoud/{Training,Testing}/{glioma,meningioma,notumor,pituitary}/*.jpg
        (download with:  hf download BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-Dataset
                          --repo-type dataset --local-dir data_raw/masoud)
Output: brain-tumor-mri-dataset/<class>/       <- official Training split (train_model.py
                                                  makes its 80/20 train/val split from this)
        brain-tumor-mri-dataset-test/<class>/  <- official Testing split, sealed: never used
                                                  for training or checkpoint selection; used
                                                  for the test metrics and all XAI analyses.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data_raw" / "masoud"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

for split, dst_name in [("Training", "brain-tumor-mri-dataset"), ("Testing", "brain-tumor-mri-dataset-test")]:
    dst = ROOT / dst_name
    total = 0
    for c in CLASSES:
        src_dir = SRC / split / c
        if not src_dir.is_dir():
            raise SystemExit(f"Missing {src_dir} - run the hf download command first.")
        out = dst / c
        out.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for p in files:
            target = out / p.name
            if not target.exists():
                shutil.copy2(p, target)
        total += len(files)
        print(f"{dst_name}/{c}: {len(files)}")
    print(f"{dst_name}: {total} images\n")
