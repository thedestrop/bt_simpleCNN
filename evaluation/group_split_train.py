"""
Control experiment: identical model/protocol to train_model.py, ONE change -
the validation split is GROUP-aware: images with identical perceptual hash
(dHash distance 0 = same scan, possibly recompressed/resized) are kept in the
same partition, so no copy of a validation image can be in training.

train_model.py's per-image random_split cannot guarantee that (28.6% of this
dataset sits in perceptually-identical groups), which inflates accuracy.
Caveat: grouping by identical hash does not catch different slices of the
same patient (no patient IDs exist in this dataset), so even this number is
still an UPPER bound on true real-world accuracy.

Output: brain_tumor_model_groupsplit.pth, group_split_results.txt
Original model/accuracy.txt are NOT touched.
"""
import json, random, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent; DS = ROOT / "brain-tumor-mri-dataset"
IMG, BATCH, EPOCHS = 150, 32, 16
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("device:", device, flush=True)

# ---- groups: identical dHash (distance 0) ----
full = datasets.ImageFolder(DS)  # no transform: only for .samples ordering
paths = [p for p, _ in full.samples]; labels = [t for _, t in full.samples]
classes = full.classes
def dhash_bits(p):
    with Image.open(p) as im: a = np.array(im.convert("L").resize((9, 8)))
    return (a[:, :-1] > a[:, 1:]).reshape(-1).astype(np.int8)
bits = np.stack([dhash_bits(p) for p in paths])
hash_to_idx = defaultdict(list)
for i, b in enumerate(bits): hash_to_idx[b.tobytes()].append(i)
group_of = np.empty(len(paths), dtype=int)
for g, (_, idxs) in enumerate(hash_to_idx.items()):
    for i in idxs: group_of[i] = g
print(f"{len(paths)} images, {len(hash_to_idx)} perceptual groups, "
      f"{sum(len(v) for v in hash_to_idx.values() if len(v)>1)} images in multi-image groups", flush=True)

# ---- stratified group split (whole groups, ~20% val per class) ----
train_idx, val_idx = [], []
for c in range(len(classes)):
    c_groups = defaultdict(list)
    for i, t in enumerate(labels):
        if t == c: c_groups[group_of[i]].append(i)
    glist = list(c_groups.values()); random.Random(SEED + c).shuffle(glist)
    target = 0.2 * sum(len(g) for g in glist); taken = 0
    for g in glist:
        if taken < target: val_idx += g; taken += len(g)
        else: train_idx += g
train_groups = {group_of[i] for i in train_idx}; val_groups = {group_of[i] for i in val_idx}
assert not (train_groups & val_groups), "group leak!"
print(f"train={len(train_idx)} val={len(val_idx)}  group overlap={len(train_groups & val_groups)} (must be 0)")
for c, name in enumerate(classes):
    print(f"  {name}: train={sum(labels[i]==c for i in train_idx)} val={sum(labels[i]==c for i in val_idx)}")

tf = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor()])
full_tf = datasets.ImageFolder(DS, transform=tf)
assert full_tf.classes == classes
train_loader = DataLoader(Subset(full_tf, train_idx), batch_size=BATCH, shuffle=True)
val_loader = DataLoader(Subset(full_tf, val_idx), batch_size=BATCH)
all_val_loader = DataLoader(Subset(full_tf, val_idx), batch_size=256)  # for final confusion

class SimpleCNN(nn.Module):  # identical to train_model.py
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

model = SimpleCNN(len(classes)).to(device)
crit = nn.CrossEntropyLoss(); opt = optim.Adam(model.parameters(), lr=0.001)
best = 0.0; history = []
t0 = time.time()
for epoch in range(EPOCHS):
    for phase in ["train", "val"]:
        model.train(phase == "train")
        loader = train_loader if phase == "train" else val_loader
        correct = loss_sum = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.set_grad_enabled(phase == "train"):
                loss = crit(model(x), y)
                if phase == "train": loss.backward(); opt.step()
            loss_sum += loss.item() * len(x); correct += (model(x).argmax(1) == y).sum().item() if phase == "val" else 0
        if phase == "train":
            # recompute train acc cheaply is skipped; loss only (val is the metric of interest)
            print(f"epoch {epoch} train loss {loss_sum/len(train_idx):.4f} ({time.time()-t0:.0f}s)", flush=True)
        else:
            acc = correct / len(val_idx)
            history.append(acc)
            if acc > best:
                best = acc; torch.save(model.state_dict(), ROOT / "brain_tumor_model_groupsplit.pth")
            print(f"epoch {epoch} VAL acc {acc*100:.2f}%  best {best*100:.2f}%", flush=True)

# final evaluation with best checkpoint: confusion matrix
model.load_state_dict(torch.load(ROOT / "brain_tumor_model_groupsplit.pth", map_location=device))
model.eval(); cm = np.zeros((4, 4), dtype=int)
with torch.no_grad():
    for x, y in all_val_loader:
        pred = model(x.to(device)).argmax(1).cpu().numpy()
        for t, p in zip(y.numpy(), pred): cm[t, p] += 1
lines = [f"Group-split (dHash-identical groups kept together) control experiment",
         f"Original claim (random per-image split, accuracy.txt): 96.93%",
         f"This run best val accuracy: {best*100:.2f}%   final epoch: {history[-1]*100:.2f}%",
         f"val per epoch (%): {[round(h*100,2) for h in history]}",
         f"train={len(train_idx)} val={len(val_idx)} seed={SEED} epochs={EPOCHS}",
         "", "Confusion matrix (rows=true, cols=pred), order: " + ", ".join(classes)]
for c, name in enumerate(classes):
    lines.append(f"{name:12s} {cm[c].tolist()}  acc={cm[c,c]/cm[c].sum()*100:.1f}%")
res = "\n".join(lines); print(res, flush=True)
(HERE / "group_split_results.txt").write_text(res)
