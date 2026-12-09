"""
External test: BraTS2020 (multi-institutional glioma MRI, FLAIR slices + expert
segmentation masks, via HF dataset MaybeRichard/MedSeg-7D).

These patients/scanners were NEVER in the Kaggle training folder.
Labels from the mask: slice with tumour pixels -> expected 'glioma'
(BraTS tumours are gliomas); slice from the same volume with no tumour
pixels -> expected 'notumor'.

Caveats (stated, not hidden): BraTS is FLAIR + skull-stripped; the training
folder is mostly T1ce with skull. So this measures transfer across a
realistic change of hospital / scanner sequence / preprocessing pipeline --
which is precisely what "works in the real world" means. It does NOT measure
performance on data identical to the training distribution.

Downloads only ~160 small PNGs into external_brats/ (gitignored junk).
"""
import io, json, urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torchvision import transforms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "external_brats"; CACHE.mkdir(exist_ok=True)
BASE = "https://huggingface.co/datasets/MaybeRichard/MedSeg-7D/resolve/main/BraTS2020"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5), nn.Linear(128 * 18 * 18, 512),
            nn.ReLU(inplace=True), nn.Linear(512, num_classes))
    def forward(self, x): return self.classifier(torch.flatten(self.features(x), 1))

model = SimpleCNN(4); model.load_state_dict(torch.load(ROOT / "brain_tumor_model.pth", map_location=DEVICE))
model.to(DEVICE).eval()
TF = transforms.Compose([transforms.Resize((150, 150)), transforms.ToTensor()])

def fetch(url, dest):
    if dest.exists(): return dest.read_bytes()
    for _ in range(3):
        try:
            data = urllib.request.urlopen(url, timeout=30).read()
            dest.write_bytes(data); return data
        except Exception:
            continue
    return None

tumor, healthy, tried = [], [], 0
for vol in range(1, 10):
    if len(tumor) >= 40 and len(healthy) >= 40: break
    for s in range(20, 130, 2):
        if len(tumor) >= 40 and len(healthy) >= 40: break
        name = f"volume_{vol}_slice_{s}.png"
        mdata = fetch(f"{BASE}/masks/volume_{vol}/{name}", CACHE / f"m_{vol}_{s}.png")
        if mdata is None: continue
        tried += 1
        mask = np.array(Image.open(io.BytesIO(mdata)))
        frac = float((mask > 0).mean())
        is_tumor = frac > 0.005
        if is_tumor and len(tumor) >= 40: continue
        if not is_tumor and len(healthy) >= 40: continue
        idata = fetch(f"{BASE}/images/volume_{vol}/{name}", CACHE / f"i_{vol}_{s}.png")
        if idata is None: continue
        im = Image.open(io.BytesIO(idata)).convert("RGB")
        if np.array(im.convert("L")).std() < 1: continue  # empty slice
        (tumor if is_tumor else healthy).append((f"vol{vol}/slice{s} frac={frac:.3f}", im))
print(f"collected: {len(tumor)} tumour slices, {len(healthy)} tumour-free slices (masks checked: {tried})")

def predict(imgs):
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), 64):
            b = torch.stack([TF(im) for im in imgs[i:i+64]]).to(DEVICE)
            out.append(F.softmax(model(b), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 4))

res = {}
for label, items, expect in [("BraTS tumour slices (true glioma)", tumor, 0),
                             ("BraTS tumour-free slices (true: no tumour)", healthy, 2)]:
    if not items: continue
    p = predict([im for _, im in items]); pred = p.argmax(axis=1)
    cnt = Counter(CLASSES[i] for i in pred)
    res[label] = dict(n=len(items), expected=CLASSES[expect],
                      predicted={k: int(v) for k, v in cnt.items()},
                      correct_pct=round(float((pred == expect).mean()) * 100, 1),
                      mean_confidence=round(float(p.max(axis=1).mean()) * 100, 1),
                      examples=[(n, CLASSES[int(pp)]) for (n, _), pp in list(zip(items, pred))[:6]])
    print(f"\n{label}: n={len(items)}")
    print(f"  predictions: {dict(cnt)}")
    print(f"  correct ({CLASSES[expect]}): {(pred==expect).mean()*100:.1f}%   mean confidence {p.max(axis=1).mean()*100:.1f}%")
    if label.startswith("BraTS tumour slices"):
        any_t = float(np.isin(pred, [0, 1, 3]).mean()) * 100
        print(f"  called ANY tumour type (glioma/meningioma/pituitary): {any_t:.1f}%")

(HERE / "external_brats_results.json").write_text(json.dumps(res, indent=2))
print("\nSaved evaluation/external_brats_results.json")
