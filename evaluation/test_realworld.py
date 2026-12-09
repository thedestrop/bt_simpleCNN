"""
Real-world / generalisation test for brain_tumor_model.pth

Why: accuracy.txt (96.93%) comes from train_model.py, which
  * splits images RANDOMLY per-image (random_split, no seed) -- near-duplicate
    slices of the same scan/patient can land in both train and validation,
  * uses the validation set itself for checkpoint selection,
  * never tests on data outside that one Kaggle folder.

This script tests things the reported accuracy does NOT cover:
  A. Leakage audit   - exact + near-duplicate (perceptual hash) images in the
                       dataset, and the probability that a "validation" image
                       had a near-twin in training under a random 80/20 split.
  B. Your WhatsApp   - the 10 uploaded images (phone screenshots / photos):
     images            are they in the training set? what does the model say?
  C. Negative        - blank / noise / ordinary photographs. None of the 4
     controls          classes is correct for these, so a confident answer is
                       a hallucination: in the real world the app must not
                       confidently diagnose a non-MRI.
  D. Perturbations   - flips / rotation / brightness / inversion / noise /
                       blur / crop / low-res / JPEG artefacts applied to a
                       labelled sample. A model that learned tumour features
                       survives mild changes (a horizontal flip cannot change
                       the tumour type); a model that memorised pixels does not.

Output: realworld_results.json + printed tables.
Preprocessing is IDENTICAL to app.py (Resize 150x150 -> ToTensor, RGB).
"""
import hashlib, io, json, os, random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torchvision import transforms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DS = ROOT / "brain-tumor-mri-dataset"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]  # class_indices.json order
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
IMG = 150

# ---------------- model (identical to app.py / train_model.py) ----------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5), nn.Linear(128 * 18 * 18, 512),
            nn.ReLU(inplace=True), nn.Linear(512, num_classes),
        )
    def forward(self, x):
        return self.classifier(torch.flatten(self.features(x), 1))

model = SimpleCNN(num_classes=4)
model.load_state_dict(torch.load(ROOT / "brain_tumor_model.pth", map_location=DEVICE))
model.to(DEVICE).eval()

TF = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor()])

def predict_pil(imgs):
    """imgs: list[PIL.Image] -> (pred_idx, probs) numpy arrays."""
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), 64):
            batch = torch.stack([TF(im.convert("RGB")) for im in imgs[i:i + 64]]).to(DEVICE)
            out.append(F.softmax(model(batch), dim=1).cpu().numpy())
    return np.concatenate(out)

def dhash_bits(p):
    with Image.open(p) as im:
        a = np.array(im.convert("L").resize((9, 8)))
    return (a[:, :-1] > a[:, 1:]).reshape(-1).astype(np.int8)

# ---------------- A. leakage audit ----------------
print("=" * 78); print("A. LEAKAGE AUDIT - duplicates inside the training folder")
files = sorted(DS.rglob("*.jpg"))
labels = [CLASSES.index(p.parent.name) for p in files]
md5s = [hashlib.md5(p.read_bytes()).hexdigest() for p in files]
exact = Counter(md5s)
print(f"images: {len(files)}   exact-duplicate files: {sum(v for v in exact.values() if v > 1)}"
      f" in {sum(1 for v in exact.values() if v > 1)} identical groups")

bits = np.stack([dhash_bits(p) for p in files]).astype(np.int32)   # (N,64)
sums = bits.sum(axis=1)
# Hamming distance matrix in chunks via bits: d = sa+sb-2ab
NEAR = 6  # <=6 of 64 hash bits different = visually near-identical slice
parent = list(range(len(files)))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
near_pairs = 0
for i in range(0, len(files), 512):
    d = sums[i:i+512, None] + sums[None, :] - 2 * bits[i:i+512] @ bits.T
    idx = np.argwhere(d[:len(files)-i] <= NEAR) if i + 512 >= len(files) else np.argwhere(d <= NEAR)
    for a, b in idx:
        a += i
        if a < b:
            near_pairs += 1
            ra, rb = find(a), find(b)
            if ra != rb: parent[rb] = ra
clusters = defaultdict(list)
for i in range(len(files)): clusters[find(i)].append(i)
big = [c for c in clusters.values() if len(c) > 1]
mixed = [c for c in big if len({labels[i] for i in c}) > 1]
print(f"near-duplicate pairs (dHash<={NEAR}): {near_pairs}")
print(f"near-duplicate clusters (>1 image): {len(big)} covering {sum(len(c) for c in big)} images; "
      f"largest cluster: {max(len(c) for c in big)}")
print(f"clusters containing MULTIPLE classes (same-looking scan, different label!): {len(mixed)}")
# If the author's random 80/20 split was used, P(a val image has a near-twin in train):
size_of = {i: len(clusters[find(i)]) for i in range(len(files))}
leak_p = float(np.mean([1 - 0.2 ** (size_of[i] - 1) if size_of[i] > 1 else 0.0 for i in range(len(files))]))
print(f"under a per-image random 80/20 split, an average validation image has a "
      f"~{leak_p*100:.1f}% chance of a near-twin being in TRAIN (approx. overall)")

# ---------------- B. WhatsApp images ----------------
print("\n" + "=" * 78); print("B. YOUR WHATSAPP / UPLOADED IMAGES (were they ever in training?)")
queries = sorted(set(list(ROOT.glob("*.jpeg")) + list(DS.glob("*.jpeg"))))
qmd5 = {hashlib.md5(q.read_bytes()).hexdigest() for q in queries}
in_train = sum(1 for m in md5s if m in qmd5)
print(f"{len(queries)} unique uploaded images; exact copies found inside dataset: {in_train}")
bsum = bits
wh_results = []
for q in queries:
    qb = dhash_bits(q)
    dist = (bsum != qb).sum(axis=1)
    j = int(np.argmin(dist))
    im = Image.open(q)
    probs = predict_pil([im])[0]
    pi = int(np.argmax(probs))
    # also: centre-crop only (removes phone UI / status bar / captions)
    w, h = im.size
    crop = im.crop((int(w*0.08), int(h*0.10), int(w*0.92), int(h*0.60))) if h > w else im
    cp = predict_pil([crop])[0]; ci = int(np.argmax(cp))
    row = dict(file=q.name, size=list(im.size), nearest_dataset=f"{files[j].parent.name}/{files[j].name}",
               nearest_hamming=int(dist[j]), exact_in_dataset=hashlib.md5(q.read_bytes()).hexdigest() in set(md5s),
               prediction=CLASSES[pi], confidence=round(float(probs[pi])*100, 1),
               probs={CLASSES[k]: round(float(probs[k])*100, 1) for k in range(4)},
               centre_crop_prediction=CLASSES[ci], centre_crop_confidence=round(float(cp[ci])*100, 1))
    wh_results.append(row)
    print(f"\n{q.name}  {im.size}")
    print(f"  nearest training image: {row['nearest_dataset']}  (dHash distance {row['nearest_hamming']}/64,"
          f" exact={row['exact_in_dataset']})")
    print(f"  full image      -> {row['prediction']:12s} {row['confidence']:5.1f}%   probs={row['probs']}")
    print(f"  centre-crop only-> {row['centre_crop_prediction']:12s} {row['centre_crop_confidence']:5.1f}%")

# ---------------- C. negative controls ----------------
print("\n" + "=" * 78); print("C. NEGATIVE CONTROLS (none of the 4 classes is correct here)")
rng = np.random.default_rng(0)
controls = {
    "blank black": Image.new("RGB", (300, 300), (0, 0, 0)),
    "blank white": Image.new("RGB", (300, 300), (255, 255, 255)),
    "mid grey": Image.new("RGB", (300, 300), (128, 128, 128)),
    "random noise": Image.fromarray(rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)),
    "chessboard": Image.fromarray((((np.indices((300, 300)).sum(axis=0) // 30) % 2) * 255).astype(np.uint8)).convert("RGB"),
}
neg_results = {}
names = list(controls); probs = predict_pil([controls[n] for n in names])
for n, p in zip(names, probs):
    pi = int(np.argmax(p)); neg_results[n] = (CLASSES[pi], round(float(p[pi])*100, 1))
    print(f"  {n:14s} -> {CLASSES[pi]:12s} {p[pi]*100:5.1f}%   (all probs: {[round(float(x)*100,1) for x in p]})")
try:  # ordinary photographs from picsum.photos
    import urllib.request
    ph = []
    for s in range(4):
        data = urllib.request.urlopen(f"https://picsum.photos/seed/realworld{s}/400/400", timeout=20).read()
        ph.append(Image.open(io.BytesIO(data)).convert("RGB"))
    probs = predict_pil(ph)
    for s, p in enumerate(probs):
        pi = int(np.argmax(p)); neg_results[f"ordinary photo #{s}"] = (CLASSES[pi], round(float(p[pi])*100, 1))
        print(f"  ordinary photo #{s} -> {CLASSES[pi]:12s} {p[pi]*100:5.1f}%   (all probs: {[round(float(x)*100,1) for x in p]})")
except Exception as e:
    print(f"  (photo download unavailable: {e})")

# ---------------- D. perturbation robustness ----------------
print("\n" + "=" * 78); print("D. PERTURBATION ROBUSTNESS on a labelled sample (100/class, seed 42)")
print("NOTE: these files come from the same folder the model trained on (~80% were")
print("probably IN training), so 'clean' accuracy here is inflated by construction.")
print("The informative number is how much accuracy SURVIVES each unseen change.")
random.seed(42)
sample = []
for c in CLASSES:
    fs = sorted(p for p in (DS / c).glob("*.jpg"))
    sample += [(p, CLASSES.index(c)) for p in random.sample(fs, 100)]
bases = [Image.open(p).convert("RGB") for p, _ in sample]
y = np.array([t for _, t in sample])

def jpeg(im, q=20):
    b = io.BytesIO(); im.convert("RGB").save(b, "JPEG", quality=q); b.seek(0)
    return Image.open(b).convert("RGB")

PERTS = {
    "clean (as trained)": lambda im: im,
    "horizontal flip": lambda im: im.transpose(Image.FLIP_LEFT_RIGHT),
    "rotate 15deg": lambda im: im.rotate(15, fillcolor=(0, 0, 0)),
    "rotate 30deg": lambda im: im.rotate(30, fillcolor=(0, 0, 0)),
    "vertical flip": lambda im: im.transpose(Image.FLIP_TOP_BOTTOM),
    "darker (0.5x)": lambda im: ImageEnhance.Brightness(im).enhance(0.5),
    "brighter+contrast": lambda im: ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(1.4)).enhance(1.5),
    "intensity inverted": lambda im: ImageOps.invert(im.convert("RGB")),
    "gaussian noise": lambda im: Image.fromarray(np.clip(np.array(im).astype(float) + rng.normal(0, 25, np.array(im).shape), 0, 255).astype(np.uint8)),
    "blurred": lambda im: im.filter(ImageFilter.GaussianBlur(3)),
    "centre zoom (crop 65%)": lambda im: im.crop((int(im.width*0.175), int(im.height*0.175), int(im.width*0.825), int(im.height*0.825))),
    "low-res (48px)": lambda im: im.resize((48, 48)).resize(im.size),
    "jpeg quality 20": lambda im: jpeg(im, 20),
}
pert_results = {}
header = f"{'perturbation':26s} {'accuracy':>9s} {'mean conf':>10s} {'conf when WRONG':>16s}"
print(header); print("-" * len(header))
for name, fn in PERTS.items():
    p = predict_pil([fn(im.copy()) for im in bases])
    pred = p.argmax(axis=1); conf = p.max(axis=1)
    acc = float((pred == y).mean())
    wrong = conf[pred != y]
    pert_results[name] = dict(accuracy=round(acc*100, 2),
                              mean_confidence=round(float(conf.mean())*100, 1),
                              confidence_when_wrong=round(float(wrong.mean())*100, 1) if len(wrong) else None,
                              per_class={CLASSES[k]: round(float((pred[y == k] == k).mean())*100, 1) for k in range(4)})
    print(f"{name:26s} {acc*100:8.2f}% {conf.mean()*100:9.1f}% "
          f"{(wrong.mean()*100 if len(wrong) else float('nan')):15.1f}%   per-class: {pert_results[name]['per_class']}")

out = dict(classes=CLASSES,
           leakage=dict(n_images=len(files),
                        exact_dup_files=int(sum(v for v in exact.values() if v > 1)),
                        near_dup_threshold=NEAR,
                        near_dup_pairs=int(near_pairs),
                        near_dup_clusters=len(big),
                        images_in_near_dup_clusters=int(sum(len(c) for c in big)),
                        mixed_class_clusters=len(mixed),
                        avg_leak_probability_under_random_split=round(leak_p*100, 1)),
           whatsapp_images=wh_results,
           negative_controls={k: dict(prediction=v[0], confidence=v[1]) for k, v in neg_results.items()},
           perturbations=pert_results)
(HERE / "realworld_results.json").write_text(json.dumps(out, indent=2))
print("\nSaved evaluation/realworld_results.json")
