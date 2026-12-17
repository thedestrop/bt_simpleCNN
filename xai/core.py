"""Explainable-AI toolkit for the SimpleCNN brain-tumour classifier.

Methods (all return one (H, W) float map per image, H = W = 150):
  * Grad-CAM            (Selvaraju et al., 2017)   - class-discriminative CNN heatmap
  * Integrated Gradients (Sundararajan et al., 2017) - path-integrated pixel attribution
  * GradientSHAP        (Lundberg & Lee, 2017; Erion et al., 2021) - expected-gradients
                         approximation of SHAP values with a background of training images
  * LIME                (Ribeiro et al., 2016)    - local surrogate over superpixels

Plus the quantitative checks used in the report: deletion/insertion faithfulness
(Petsiuk et al., 2018), head-region / tumour-mask energy and pointing game, and the
model-randomisation sanity check (Adebayo et al., 2018).
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def model_device(model):
    return next(model.parameters()).device
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.measure import label as cc_label

# --------------------------------------------------------------------------- #
# Grad-CAM
# --------------------------------------------------------------------------- #


class GradCAM:
    """Grad-CAM on a chosen layer. Default target in SimpleCNN: features[7], the ReLU
    after the last convolution (128 maps of 37x37) - the deepest layer that still keeps
    spatial resolution before the final max-pool. (features = Conv0 ReLU1 Pool2 Conv3
    ReLU4 Pool5 Conv6 ReLU7 Pool8.)"""

    def __init__(self, model, layer=None):
        self.model = model
        self.layer = layer if layer is not None else model.features[7]
        self._acts = None
        self._grads = None
        self._handle = self.layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self._acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "_grads", g))

    def remove(self):
        self._handle.remove()

    def __call__(self, x, target=None, return_logits=False):
        """x: (B,3,H,W). target: None (= predicted class), int, or LongTensor (B,).
        Returns cams (B,H,W) numpy in [0,1] and the targets used."""
        self.model.zero_grad(set_to_none=True)
        x = x.to(model_device(self.model))
        with torch.enable_grad():
            logits = self.model(x)
            if target is None:
                target = logits.argmax(1)
            elif isinstance(target, int):
                target = torch.full((x.shape[0],), target, dtype=torch.long, device=x.device)
            else:
                target = torch.as_tensor(target, dtype=torch.long, device=x.device)
            score = logits.gather(1, target.view(-1, 1)).sum()
            score.backward()
        acts, grads = self._acts.detach(), self._grads.detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)          # alpha_k^c (GAP of gradients)
        cam = F.relu((weights * acts).sum(1, keepdim=True))       # ReLU(sum_k alpha_k A^k)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam.cpu().numpy()
        cam = cam / (cam.reshape(len(cam), -1).max(1)[:, None, None] + 1e-8)
        out = (cam, target.cpu().numpy())
        if return_logits:
            out += (logits.detach().cpu(),)
        return out


def gradcam_batched(model, x, target=None, batch=32, layer=None):
    gc = GradCAM(model, layer)
    cams, tg = [], []
    try:
        for i in range(0, len(x), batch):
            t = None if target is None else (target if isinstance(target, int) else target[i:i + batch])
            c, t_used = gc(x[i:i + batch], t)
            cams.append(c)
            tg.append(t_used)
    finally:
        gc.remove()
    return np.concatenate(cams), np.concatenate(tg)


# --------------------------------------------------------------------------- #
# Integrated Gradients, GradientSHAP (Captum) and LIME
# --------------------------------------------------------------------------- #


def integrated_gradients(model, x, target, n_steps=50):
    from captum.attr import IntegratedGradients
    ig = IntegratedGradients(model)
    x = x.to(model_device(model))
    t = torch.as_tensor(target, dtype=torch.long, device=x.device)
    attr = ig.attribute(x, baselines=torch.zeros_like(x), target=t, n_steps=n_steps,
                        internal_batch_size=50)
    return attr.sum(1).detach().cpu().numpy()  # signed per-pixel attribution (sum over RGB)


def gradient_shap(model, x, target, background, n_samples=50, seed=0):
    """Expected-gradients / GradientSHAP. `background` is a (K,3,H,W) set of training
    images (plus a black image) that defines the reference distribution."""
    from captum.attr import GradientShap
    torch.manual_seed(seed)
    gs = GradientShap(model)
    x, background = x.to(model_device(model)), background.to(model_device(model))
    t = torch.as_tensor(target, dtype=torch.long, device=x.device)
    out = []
    for i in range(len(x)):
        a = gs.attribute(x[i:i + 1], baselines=background, target=t[i:i + 1],
                         n_samples=n_samples, stdevs=0.0)
        out.append(a.sum(1).detach().cpu().numpy())
    return np.concatenate(out)


def lime_explain(model, img_chw, target, num_samples=1000, n_segments=60, seed=0):
    """Returns (pixel map of superpixel weights for `target`, segmentation)."""
    from lime import lime_image
    from lime.wrappers.scikit_image import SegmentationAlgorithm

    img = img_chw.permute(1, 2, 0).cpu().numpy().astype(np.double)  # H,W,3 in [0,1]

    def classifier_fn(batch_hwc):
        xb = torch.from_numpy(np.asarray(batch_hwc, dtype=np.float32)).permute(0, 3, 1, 2).to(model_device(model))
        with torch.no_grad():
            probs = []
            for i in range(0, len(xb), 100):
                probs.append(F.softmax(model(xb[i:i + 100]), 1))
        return torch.cat(probs).cpu().numpy()

    seg_fn = SegmentationAlgorithm("slic", n_segments=n_segments, compactness=10,
                                   sigma=1, start_label=0, random_seed=seed)
    explainer = lime_image.LimeImageExplainer(random_state=seed)
    import lime.lime_image as _li  # silence the per-call tqdm bar
    _li.tqdm = lambda it, *a, **k: it
    exp = explainer.explain_instance(img, classifier_fn, labels=(int(target),), top_labels=None,
                                     hide_color=0, num_samples=num_samples,
                                     segmentation_fn=seg_fn, random_seed=seed,
                                     batch_size=100)
    seg = exp.segments
    m = np.zeros(seg.shape, dtype=np.float32)
    for s, w in exp.local_exp[int(target)]:
        m[seg == s] = w
    return m, seg


# --------------------------------------------------------------------------- #
# Map post-processing and metrics
# --------------------------------------------------------------------------- #


def positive_norm(m, pct=99.5):
    """Keep positive evidence and scale to [0,1] by a robust maximum (for display)."""
    m = np.clip(m, 0, None)
    hi = np.percentile(m, pct)
    return np.clip(m / (hi + 1e-12), 0, 1)


def head_mask(img_chw):
    """Foreground (head) mask by Otsu threshold + hole filling + largest component."""
    g = img_chw.mean(0).cpu().numpy() if torch.is_tensor(img_chw) else img_chw
    if g.max() - g.min() < 1e-6:
        return np.zeros_like(g, dtype=bool)
    fg = g > threshold_otsu(g) * 0.5
    fg = ndimage.binary_closing(fg, iterations=2)
    fg = ndimage.binary_fill_holes(fg)
    lab = cc_label(fg)
    if lab.max() == 0:
        return fg
    largest = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return lab == largest


def energy_in(heat, mask):
    heat = np.clip(heat, 0, None)
    tot = heat.sum()
    return float((heat * mask).sum() / tot) if tot > 0 else float("nan")


def border_energy(heat, width=15):
    m = np.zeros_like(heat, dtype=bool)
    m[:width], m[-width:], m[:, :width], m[:, -width:] = True, True, True, True
    return energy_in(heat, m)


def pointing_game(heat, mask, tol=5):
    y, x = np.unravel_index(np.argmax(heat), heat.shape)
    m = ndimage.binary_dilation(mask, iterations=tol) if tol else mask
    return bool(m[y, x])


def _blur(x, sigma=5.0):
    k = int(2 * round(3 * sigma) + 1)
    ax = torch.arange(k, dtype=torch.float32) - k // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).to(x.device)
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)
    return x


@torch.no_grad()
def deletion_insertion(model, x, heat, target, steps=25):
    """Causal faithfulness metrics (Petsiuk et al., RISE 2018).
    Deletion: remove pixels (set to 0 = black background) in order of importance; a
    faithful map makes p(target) fall fast -> LOW AUC is good.
    Insertion: start from a blurred image and restore pixels in order of importance;
    p(target) should rise fast -> HIGH AUC is good.
    x: (3,H,W) tensor, heat: (H,W). Returns (del_auc, ins_auc, del_curve, ins_curve)."""
    x = x.to(model_device(model))
    H, W = heat.shape
    order = np.argsort(-heat.ravel(), kind="stable")
    n = H * W
    ks = np.linspace(0, n, steps + 1).astype(int)
    blurred = _blur(x[None])[0]
    dels, ins = [], []
    for k in ks:
        m = np.zeros(n, dtype=np.float32)
        m[order[:k]] = 1
        m = torch.from_numpy(m.reshape(1, H, W)).to(x.device)
        dels.append(x * (1 - m))
        ins.append(blurred * (1 - m) + x * m)
    batch = torch.stack(dels + ins)
    p = F.softmax(model(batch), 1)[:, int(target)].cpu().numpy()
    d, i = p[: steps + 1], p[steps + 1:]
    auc = lambda c: float(np.trapezoid(c, dx=1.0 / steps)) if hasattr(np, "trapezoid") else float(np.trapz(c, dx=1.0 / steps))
    return auc(d), auc(i), d, i


# --------------------------------------------------------------------------- #
# Visualisation helpers
# --------------------------------------------------------------------------- #


def to_gray(img_chw):
    return img_chw.mean(0).cpu().numpy() if torch.is_tensor(img_chw) else img_chw


def overlay(img_chw, heat, alpha=0.45, cmap="jet"):
    """Return an (H,W,3) float RGB overlay of a [0,1] heatmap on the grayscale MRI."""
    import matplotlib
    g = to_gray(img_chw)
    rgb = np.stack([g] * 3, -1)
    col = matplotlib.colormaps[cmap](np.clip(heat, 0, 1))[..., :3]
    a = alpha * np.clip(heat, 0, 1)[..., None] ** 0.5
    return np.clip((1 - a) * rgb + a * col, 0, 1)


def overlay_pil(img_pil, heat, size=None, alpha=0.45):
    """Overlay for arbitrary-size PIL inputs (used by the Flask app)."""
    size = size or img_pil.size
    img = np.asarray(img_pil.convert("L").resize(size), dtype=np.float32) / 255.0
    h = np.asarray(Image.fromarray((np.clip(heat, 0, 1) * 255).astype(np.uint8)).resize(size, Image.BILINEAR),
                   dtype=np.float32) / 255.0
    rgb = overlay(img, h, alpha=alpha)
    return Image.fromarray((rgb * 255).astype(np.uint8))
