import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
from collections import Counter
ROOT = Path(__file__).resolve().parent.parent; CACHE = ROOT / "external_brats"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
class SimpleCNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3,32,3,padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2,2), nn.Conv2d(32,64,3,padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2,2), nn.Conv2d(64,128,3,padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2,2))
        self.classifier = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(128*18*18,512), nn.ReLU(inplace=True), nn.Linear(512,n))
    def forward(self,x): return self.classifier(torch.flatten(self.features(x),1))
m = SimpleCNN(4); m.load_state_dict(torch.load(ROOT/"brain_tumor_model.pth", map_location=DEVICE)); m.to(DEVICE).eval()
TF = transforms.Compose([transforms.Resize((150,150)), transforms.ToTensor()])
def pred(imgs):
    out=[]
    with torch.no_grad():
        for i in range(0,len(imgs),64):
            b=torch.stack([TF(im.convert("RGB")) for im in imgs[i:i+64]]).to(DEVICE)
            out.append(F.softmax(m(b),dim=1).cpu().numpy())
    return np.concatenate(out)
tumor, healthy = [], []
for ip in sorted(CACHE.glob("i_*.png")):
    mp = CACHE / ("m_" + ip.name[2:])
    if not mp.exists(): continue
    frac = float((np.array(Image.open(mp)) > 0).mean())
    if np.array(Image.open(ip).convert("L")).std() < 1: continue
    (tumor if frac > 0.005 else healthy).append((ip, Image.open(ip).convert("RGB")))
print(f"tumor={len(tumor)} healthy={len(healthy)}")
for name, fn in [("as-is RGB composite (what app.py receives)", lambda im: im),
                 ("converted to grayscale first", lambda im: im.convert("L").convert("RGB")),
                 ("green channel only", lambda im: im.getchannel("G").convert("RGB")),
                 ("red channel only", lambda im: im.getchannel("R").convert("RGB")),
                 ("blue channel only", lambda im: im.getchannel("B").convert("RGB"))]:
    for label, items, exp in [("tumor->glioma", tumor, 0), ("healthy->notumor", healthy, 2)]:
        if not items: continue
        p = pred([fn(im) for _, im in items]); pr = p.argmax(axis=1)
        print(f"{name:45s} {label:18s} correct={(pr==exp).mean()*100:5.1f}%  preds={dict(Counter(CLASSES[i] for i in pr))}")
