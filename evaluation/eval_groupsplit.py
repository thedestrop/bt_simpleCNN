"""Evaluate the saved group-split checkpoint (brain_tumor_model_groupsplit.pth)
on the same sealed group-held-out validation set used in group_split_train.py
(identical dHash groups; reconstruction is seeded/deterministic)."""
import random
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent.parent; DS = ROOT / "brain-tumor-mri-dataset"; SEED = 42
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
full = datasets.ImageFolder(DS)
paths = [p for p, _ in full.samples]; labels = [t for _, t in full.samples]; classes = full.classes
def dhash_bits(p):
    with Image.open(p) as im: a = np.array(im.convert("L").resize((9, 8)))
    return (a[:, :-1] > a[:, 1:]).reshape(-1).astype(np.int8)
bits = np.stack([dhash_bits(p) for p in paths])
hash_to_idx = defaultdict(list)
for i, b in enumerate(bits): hash_to_idx[b.tobytes()].append(i)
group_of = np.empty(len(paths), dtype=int)
for g, idxs in enumerate(hash_to_idx.values()):
    for i in idxs: group_of[i] = g
val_idx = []
random.seed(SEED); np.random.seed(SEED)
for c in range(len(classes)):
    c_groups = defaultdict(list)
    for i, t in enumerate(labels):
        if t == c: c_groups[group_of[i]].append(i)
    glist = list(c_groups.values()); random.Random(SEED + c).shuffle(glist)
    target = 0.2 * sum(len(g) for g in glist); taken = 0
    for g in glist:
        if taken < target: val_idx += g; taken += len(g)
        else: break
print(f"group-held-out val images: {len(val_idx)}")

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

model = SimpleCNN(len(classes))
model.load_state_dict(torch.load(ROOT / "brain_tumor_model_groupsplit.pth", map_location=device))
model.to(device).eval()
tf = transforms.Compose([transforms.Resize((150, 150)), transforms.ToTensor()])
loader = DataLoader(Subset(datasets.ImageFolder(DS, transform=tf), val_idx), batch_size=256)
cm = np.zeros((4, 4), dtype=int); conf_wrong = []
with torch.no_grad():
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1).cpu().numpy()
        pred = p.argmax(axis=1)
        for t, pp, pr in zip(y.numpy(), pred, p):
            cm[t, pp] += 1
            if pp != t: conf_wrong.append(float(pr.max()) * 100)
acc = np.trace(cm) / cm.sum() * 100
print(f"accuracy on group-held-out val: {acc:.2f}%  (n={cm.sum()})")
for c, name in enumerate(classes):
    print(f"{name:12s} true->{cm[c].tolist()}  acc={cm[c,c]/cm[c].sum()*100:.1f}%")
print(f"mean confidence when wrong: {np.mean(conf_wrong):.1f}%  ({len(conf_wrong)} errors)")
