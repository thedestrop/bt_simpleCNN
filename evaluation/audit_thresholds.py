import hashlib
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent; DS = ROOT / "brain-tumor-mri-dataset"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
files = sorted(DS.rglob("*.jpg")); labels = [CLASSES.index(p.parent.name) for p in files]

def dhash_bits(p):
    with Image.open(p) as im: a = np.array(im.convert("L").resize((9, 8)))
    return (a[:, :-1] > a[:, 1:]).reshape(-1).astype(np.int8)

bits = np.stack([dhash_bits(p) for p in files]).astype(np.int32); sums = bits.sum(axis=1)

# min distance to any other image (sample-free, exact via matmul in chunks)
mind = np.full(len(files), 65)
for i in range(0, len(files), 512):
    d = sums[i:i+512, None] + sums[None, :] - 2 * bits[i:i+512] @ bits.T
    for r in range(d.shape[0]): d[r, i+r] = 65
    mind[i:i+512] = d.min(axis=1)
print("min dHash distance to another image:")
for t in [0, 1, 2, 3, 4, 6, 8, 10, 12]:
    print(f"  <= {t:2d}: {(mind <= t).mean()*100:5.1f}% of images")

def clusters_at(thr):
    parent = list(range(len(files)))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i in range(0, len(files), 512):
        d = sums[i:i+512, None] + sums[None, :] - 2 * bits[i:i+512] @ bits.T
        for a, b in np.argwhere(d <= thr):
            a += i
            if a < b:
                ra, rb = find(a), find(b)
                if ra != rb: parent[rb] = ra
    cl = defaultdict(list)
    for i in range(len(files)): cl[find(i)].append(i)
    big = [c for c in cl.values() if len(c) > 1]
    mixed = [c for c in big if len({labels[i] for i in c}) > 1]
    return big, mixed

for thr in [0, 2, 4, 6]:
    big, mixed = clusters_at(thr)
    sizes = sorted((len(c) for c in big), reverse=True)[:3]
    print(f"thr<={thr}: clusters={len(big)} images_in={sum(len(c) for c in big)} "
          f"largest={sizes} mixed-class clusters={len(mixed)}")

# the odd WhatsApp file that is an exact copy yet mispredicted
q = ROOT / "WhatsApp Image 2026-09-29 at 1.02.56 AM (1).jpeg"
if q.exists():
    qm = hashlib.md5(q.read_bytes()).hexdigest()
    print("\nWhatsApp 1.02.56 (1) exact matches in dataset:")
    for p in files:
        if hashlib.md5(p.read_bytes()).hexdigest() == qm: print("  ", p.parent.name, p.name)
    print("its dHash nearest file classes (dist<=2):")
    qb = dhash_bits(q); dist = (bits != qb).sum(axis=1)
    for j in np.argsort(dist)[:5]: print(f"   dist={dist[j]} {files[j].parent.name}/{files[j].name}")
# image size distribution per class (source fingerprints)
print("\ncommon image sizes per class:")
for c in CLASSES:
    sz = Counter()
    for p in list((DS / c).rglob("*.jpg"))[:400]:
        with Image.open(p) as im: sz[im.size] += 1
    print(" ", c, sz.most_common(3))
