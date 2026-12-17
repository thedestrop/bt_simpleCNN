"""Run every XAI experiment reported in the paper and save figures, tables and numbers.

    python -m xai.run_xai                # full run (~15-30 min on CPU)
    python -m xai.run_xai --quick        # smoke test with small sample sizes

Inputs : brain_tumor_model.pth, brain-tumor-mri-dataset-test/ (sealed test split),
         brain-tumor-mri-dataset/ (background images for GradientSHAP),
         training_history.json (optional, for the training curves).
Outputs: xai_outputs/figures/*.png|pdf, xai_outputs/xai_results.json,
         paper/figures/*.pdf (copies for LaTeX), paper/generated/*.tex (table bodies).

Experiments
  E0  test-set performance (accuracy, per-class P/R/F1, confusion matrix, curves)
  E1  qualitative explanations: Grad-CAM, Integrated Gradients, GradientSHAP, LIME
  E2  class-mean Grad-CAM + head-region / border energy over the whole test set
  E3  faithfulness: deletion & insertion AUC vs a random-map baseline
  E4  external BraTS2020 slices: Grad-CAM localisation against expert tumour masks
  E5  explanation stability under perturbations (flip, brightness, contrast, crop)
  E6  sanity check: cascading model-parameter randomisation
"""
import argparse
import copy
import io
import json
import shutil
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

from model_def import CLASSES, TRANSFORM, load_model  # noqa: E402
from xai.core import (border_energy, deletion_insertion, energy_in, gradcam_batched,  # noqa: E402
                      gradient_shap, head_mask, integrated_gradients, lime_explain,
                      overlay, pointing_game, positive_norm)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "xai_outputs"
FIG = OUT / "figures"
PAPER_FIG = ROOT / "paper" / "figures"
PAPER_GEN = ROOT / "paper" / "generated"
NICE = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No tumour", "pituitary": "Pituitary"}

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9,
                     "savefig.bbox": "tight", "savefig.dpi": 200})


def savefig(fig, name):
    for d in (FIG, PAPER_FIG):
        d.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(PAPER_FIG / f"{name}.pdf")
    plt.close(fig)
    print(f"  saved figure {name}")


def write_tex(name, body):
    PAPER_GEN.mkdir(parents=True, exist_ok=True)
    (PAPER_GEN / f"{name}.tex").write_text(body)
    print(f"  saved table  paper/generated/{name}.tex")


def r(v, n=3):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), n)


def stratified(labels, n, rng):
    labels = np.asarray(labels)
    per = max(1, n // len(CLASSES))
    idx = []
    for c in range(len(CLASSES)):
        pool = np.where(labels == c)[0]
        idx += list(rng.choice(pool, size=min(per, len(pool)), replace=False))
    return np.array(sorted(idx))


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny sample sizes for a smoke test")
    ap.add_argument("--n-faith", type=int, default=200, help="images for deletion/insertion (E3)")
    ap.add_argument("--n-lime", type=int, default=40, help="of those, images also explained by LIME")
    ap.add_argument("--lime-samples", type=int, default=1000)
    ap.add_argument("--ig-steps", type=int, default=50)
    ap.add_argument("--n-pert", type=int, default=200, help="images for perturbation study (E5)")
    ap.add_argument("--n-sanity", type=int, default=40, help="images for randomisation check (E6)")
    ap.add_argument("--skip-brats", action="store_true")
    ap.add_argument("--brats-only", action="store_true",
                    help="re-run only E4 (BraTS) and update it in an existing xai_results.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true", help="force CPU even if a GPU is available")
    a = ap.parse_args()
    if a.quick:
        a.n_faith, a.n_lime, a.lime_samples, a.ig_steps, a.n_pert, a.n_sanity = 12, 4, 200, 16, 16, 8

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() and not a.cpu else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    model = load_model(ROOT / "brain_tumor_model.pth", device=device)
    for p in model.parameters():
        p.requires_grad_(True)
    R = {"config": vars(a)}
    if a.brats_only:
        res_path = OUT / "xai_results.json"
        R = json.loads(res_path.read_text()) if res_path.exists() else R
        print("[E4] BraTS2020 external slices with expert masks")
        R["E4"] = brats_experiment(model, a)
        res_path.write_text(json.dumps(R, indent=2))
        print("Updated E4 in xai_outputs/xai_results.json")
        return

    test_ds = datasets.ImageFolder(ROOT / "brain-tumor-mri-dataset-test", transform=TRANSFORM)
    assert test_ds.classes == CLASSES, test_ds.classes
    load = lambda i: test_ds[int(i)][0]
    y_true = np.array(test_ds.targets)

    # ------------------------------------------------------------------ dataset table + samples
    print("[D] dataset summary")
    tr_full = datasets.ImageFolder(ROOT / "brain-tumor-mri-dataset")
    n_tr = int(0.8 * len(tr_full))  # identical split to train_model.py (seed 42)
    tr_sub, va_sub = torch.utils.data.random_split(range(len(tr_full)), [n_tr, len(tr_full) - n_tr],
                                                   generator=torch.Generator().manual_seed(42))
    tr_t = np.array(tr_full.targets)
    cnt = {"train": np.bincount(tr_t[list(tr_sub)], minlength=4), "val": np.bincount(tr_t[list(va_sub)], minlength=4),
           "test": np.bincount(y_true, minlength=4)}
    body = "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n\\textbf{Class} & \\textbf{Train} & \\textbf{Validation} & \\textbf{Test (sealed)} & \\textbf{Total} \\\\\n\\midrule\n"
    for ci, c in enumerate(CLASSES):
        tot = cnt["train"][ci] + cnt["val"][ci] + cnt["test"][ci]
        body += f"{NICE[c]} & {cnt['train'][ci]:,} & {cnt['val'][ci]:,} & {cnt['test'][ci]:,} & {tot:,} \\\\\n"
    body += "\\midrule\n" + f"Total & {cnt['train'].sum():,} & {cnt['val'].sum():,} & {cnt['test'].sum():,} & {sum(v.sum() for v in cnt.values()):,} \\\\\n\\bottomrule\n\\end{{tabular}}\n"
    write_tex("tab_dataset", body.replace(",", "{,}"))
    R["dataset"] = {k: {c: int(v[i]) for i, c in enumerate(CLASSES)} for k, v in cnt.items()}
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.6))
    for ci, c in enumerate(CLASSES):
        for rrow, j in enumerate(rng.choice(np.where(y_true == ci)[0], 2, replace=False)):
            axs[rrow, ci].imshow(Image.open(test_ds.samples[int(j)][0]).convert("L"), cmap="gray")
            axs[rrow, ci].axis("off")
        axs[0, ci].set_title(NICE[c])
    savefig(fig, "dataset_samples")

    # ------------------------------------------------------------------ E0
    print("[E0] test-set evaluation")
    probs = []
    loader = torch.utils.data.DataLoader(test_ds, batch_size=64, shuffle=False)
    with torch.no_grad():
        for xb, _ in loader:
            probs.append(F.softmax(model(xb.to(device)), 1).cpu())
    probs = torch.cat(probs).numpy()
    y_pred = probs.argmax(1)
    conf = probs.max(1)
    rep = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(4))
    R["E0"] = dict(n_test=int(len(y_true)), accuracy=r(rep["accuracy"], 4),
                   macro_f1=r(rep["macro avg"]["f1-score"], 4),
                   per_class={c: {k: r(rep[c][k], 4) for k in ("precision", "recall", "f1-score", "support")} for c in CLASSES},
                   confusion=cm.tolist(),
                   mean_conf_correct=r(conf[y_pred == y_true].mean(), 4),
                   mean_conf_wrong=r(conf[y_pred != y_true].mean(), 4) if (y_pred != y_true).any() else None,
                   n_wrong=int((y_pred != y_true).sum()))
    print(f"  accuracy {rep['accuracy']*100:.2f}%  macro-F1 {rep['macro avg']['f1-score']:.4f}")
    body = "".join(f"{NICE[c]} & {rep[c]['precision']:.3f} & {rep[c]['recall']:.3f} & {rep[c]['f1-score']:.3f} & {int(rep[c]['support'])} \\\\\n" for c in CLASSES)
    body += "\\midrule\n" + f"Macro avg. & {rep['macro avg']['precision']:.3f} & {rep['macro avg']['recall']:.3f} & {rep['macro avg']['f1-score']:.3f} & {len(y_true)} \\\\\n"
    body += f"\\multicolumn{{4}}{{l}}{{Overall accuracy}} & {rep['accuracy']*100:.2f}\\% \\\\\n"
    write_tex("tab_classification", body)

    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(4), [NICE[c] for c in CLASSES], rotation=30, ha="right")
    ax.set_yticks(range(4), [NICE[c] for c in CLASSES])
    ax.set_xlabel("Predicted class"), ax.set_ylabel("True class")
    savefig(fig, "confusion_matrix")

    hist_path = ROOT / "training_history.json"
    if hist_path.exists():
        h = json.loads(hist_path.read_text())
        fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4))
        for ph, st in (("train", "-"), ("val", "--")):
            e = [d["epoch"] + 1 for d in h if d["phase"] == ph]
            axs[0].plot(e, [d["loss"] for d in h if d["phase"] == ph], st, label=ph)
            axs[1].plot(e, [d["acc"] * 100 for d in h if d["phase"] == ph], st, label=ph)
        axs[0].set_ylabel("Cross-entropy loss"), axs[1].set_ylabel("Accuracy (%)")
        for x_ in axs:
            x_.set_xlabel("Epoch"), x_.legend(frameon=False), x_.grid(alpha=0.3)
        savefig(fig, "training_curves")
        val = [d for d in h if d["phase"] == "val"]
        best = max(val, key=lambda d: d["acc"])
        R["E0"]["best_val_acc"] = r(best["acc"], 4)
        R["E0"]["best_val_epoch"] = best["epoch"] + 1

    # ------------------------------------------------------------------ E2 (all test images, Grad-CAM only)
    print("[E2] Grad-CAM over the whole test set")
    cams = np.zeros((len(test_ds), 150, 150), dtype=np.float32)
    imgs_gray = np.zeros((len(test_ds), 150, 150), dtype=np.float32)
    head_e, border_e, head_area, peak_out = [], [], [], []
    for xb_i, (xb, _) in enumerate(loader):
        c, _ = gradcam_batched(model, xb)
        s = xb_i * 64
        cams[s:s + len(xb)] = c
        imgs_gray[s:s + len(xb)] = xb.mean(1).numpy()
        for k in range(len(xb)):
            hm = head_mask(xb[k])
            head_e.append(energy_in(c[k], hm))
            border_e.append(border_energy(c[k]))
            head_area.append(hm.mean())
            peak_out.append(not pointing_game(c[k], hm, tol=0))
    head_e, border_e, head_area, peak_out = map(np.array, (head_e, border_e, head_area, peak_out))
    correct = y_pred == y_true
    e2 = {"overall": dict(head_energy=r(np.nanmean(head_e)), head_area=r(head_area.mean()),
                          border_energy=r(np.nanmean(border_e)), border_area=r(1 - (120 / 150) ** 2),
                          frac_imgs_peak_outside_head=r(peak_out.mean()))}
    rows = ""
    for ci, c in enumerate(CLASSES):
        m = y_true == ci
        e2[c] = dict(n=int(m.sum()), head_energy=r(np.nanmean(head_e[m])), head_area=r(head_area[m].mean()),
                     border_energy=r(np.nanmean(border_e[m])), peak_outside_head=r(peak_out[m].mean()))
        rows += f"{NICE[c]} & {m.sum()} & {head_area[m].mean()*100:.1f} & {np.nanmean(head_e[m])*100:.1f} & {np.nanmean(border_e[m])*100:.1f} & {peak_out[m].mean()*100:.1f} \\\\\n"
    for name, m in (("Correct", correct), ("Misclassified", ~correct)):
        if m.any():
            e2[name.lower()] = dict(n=int(m.sum()), head_energy=r(np.nanmean(head_e[m])), border_energy=r(np.nanmean(border_e[m])),
                                    peak_outside_head=r(peak_out[m].mean()))
    rows += "\\midrule\n"
    for name, m in (("Correct", correct), ("Misclassified", ~correct)):
        if m.any():
            rows += f"{name} & {m.sum()} & {head_area[m].mean()*100:.1f} & {np.nanmean(head_e[m])*100:.1f} & {np.nanmean(border_e[m])*100:.1f} & {peak_out[m].mean()*100:.1f} \\\\\n"
    rows += f"All & {len(cams)} & {head_area.mean()*100:.1f} & {np.nanmean(head_e)*100:.1f} & {np.nanmean(border_e)*100:.1f} & {peak_out.mean()*100:.1f} \\\\\n"
    write_tex("tab_head_energy", rows)
    R["E2"] = e2

    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.7))
    for ci, c in enumerate(CLASSES):
        m = (y_true == ci) & correct
        if not m.any():
            m = y_true == ci
        axs[0, ci].imshow(imgs_gray[m].mean(0), cmap="gray")
        axs[0, ci].set_title(f"{NICE[c]} (n={m.sum()})\nmean image")
        mc = cams[m].mean(0)
        axs[1, ci].imshow(mc / (mc.max() + 1e-8), cmap="jet", vmin=0, vmax=1)
        axs[1, ci].set_title("mean Grad-CAM")
    for x_ in axs.ravel():
        x_.axis("off")
    savefig(fig, "class_mean_gradcam")

    # ------------------------------------------------------------------ background for GradientSHAP
    train_ds = datasets.ImageFolder(ROOT / "brain-tumor-mri-dataset", transform=TRANSFORM)
    bg_idx = rng.choice(len(train_ds), size=24, replace=False)
    background = torch.stack([torch.zeros(3, 150, 150)] + [train_ds[int(i)][0] for i in bg_idx])

    def explain_all(x1, target, with_lime=True):
        """x1: (3,H,W). Returns dict of raw maps for the four methods."""
        xb = x1[None]
        out = {"Grad-CAM": gradcam_batched(model, xb, torch.tensor([target]))[0][0],
               "Integrated Gradients": integrated_gradients(model, xb, [target], n_steps=a.ig_steps)[0],
               "GradientSHAP": gradient_shap(model, xb, [target], background, n_samples=a.ig_steps, seed=a.seed)[0]}
        if with_lime:
            out["LIME"] = lime_explain(model, x1, target, num_samples=a.lime_samples, seed=a.seed)[0]
        return out

    def gallery(indices, name, title_fn):
        methods = ["Grad-CAM", "Integrated Gradients", "GradientSHAP", "LIME"]
        fig, axs = plt.subplots(len(indices), 5, figsize=(7.2, 1.5 * len(indices) + 0.3))
        axs = np.atleast_2d(axs)
        for row, i in enumerate(indices):
            x1 = load(i)
            maps = explain_all(x1, int(y_pred[i]))
            axs[row, 0].imshow(x1.mean(0), cmap="gray")
            axs[row, 0].set_ylabel(title_fn(i), fontsize=7)
            for col, mname in enumerate(methods, 1):
                mp = maps[mname]
                if mname in ("Integrated Gradients", "GradientSHAP"):  # display-only smoothing
                    mp = gaussian_filter(np.clip(mp, 0, None), 1.5)
                axs[row, col].imshow(overlay(x1, positive_norm(mp)))
                if row == 0:
                    axs[row, col].set_title(mname)
            if row == 0:
                axs[row, 0].set_title("Input MRI")
        for x_ in axs.ravel():
            x_.set_xticks([]), x_.set_yticks([])
        savefig(fig, name)

    # ------------------------------------------------------------------ E1 qualitative gallery
    print("[E1] qualitative explanation galleries")
    lab = lambda i: f"True: {NICE[CLASSES[y_true[i]]]}\nPred: {NICE[CLASSES[y_pred[i]]]} ({conf[i]*100:.1f}%)"
    picks = []
    for ci in range(4):
        pool = np.where((y_true == ci) & correct)[0]
        pool = pool if len(pool) else np.where(y_true == ci)[0]
        picks.append(int(rng.choice(pool)))
    gallery(picks, "xai_gallery_correct", lab)
    wrong = np.where(~correct)[0]
    if len(wrong):
        # most confident mistakes first: these are the ones an explanation must expose
        wpick = [int(i) for i in wrong[np.argsort(-conf[wrong])][:4]]
        gallery(wpick, "xai_gallery_misclassified", lab)
        R["E1"] = dict(correct_examples=[test_ds.samples[i][0].split("/")[-1] for i in picks],
                       misclassified_examples=[dict(file=test_ds.samples[i][0].split("/")[-1], true=CLASSES[y_true[i]],
                                                    pred=CLASSES[y_pred[i]], conf=r(conf[i])) for i in wpick])

    # ------------------------------------------------------------------ E3 faithfulness
    print(f"[E3] deletion / insertion on {a.n_faith} images (LIME on {a.n_lime})")
    fidx = stratified(y_true, a.n_faith, rng)
    lime_set = set(fidx[rng.permutation(len(fidx))[: a.n_lime]].tolist())
    scores = defaultdict(lambda: {"del": [], "ins": [], "dcurve": [], "icurve": []})
    for n_done, i in enumerate(fidx):
        x1 = load(i)
        t = int(y_pred[i])
        maps = explain_all(x1, t, with_lime=i in lime_set)
        maps["Random"] = rng.random((150, 150))
        for mname, mp in maps.items():
            d, ins, dc, ic = deletion_insertion(model, x1, mp, t)
            key = mname
            scores[key]["del"].append(d), scores[key]["ins"].append(ins)
            scores[key]["dcurve"].append(dc), scores[key]["icurve"].append(ic)
            if mname == "Random" and i in lime_set:  # random baseline on the LIME subset too
                scores["Random (LIME subset)"]["del"].append(d), scores["Random (LIME subset)"]["ins"].append(ins)
        if (n_done + 1) % 20 == 0:
            print(f"    {n_done + 1}/{len(fidx)}  ({time.time() - t0:.0f}s)")
    e3, rows = {}, ""
    order = ["Grad-CAM", "Integrated Gradients", "GradientSHAP", "LIME", "Random", "Random (LIME subset)"]
    for mname in order:
        if mname not in scores:
            continue
        s = scores[mname]
        dl, il = np.array(s["del"]), np.array(s["ins"])
        e3[mname] = dict(n=len(dl), deletion_auc=r(dl.mean()), deletion_sd=r(dl.std()),
                         insertion_auc=r(il.mean()), insertion_sd=r(il.std()), ins_minus_del=r((il - dl).mean()))
        rows += f"{mname} & {len(dl)} & {dl.mean():.3f} $\\pm$ {dl.std():.3f} & {il.mean():.3f} $\\pm$ {il.std():.3f} & {(il - dl).mean():.3f} \\\\\n"
    # paired comparison of Grad-CAM vs random (Wilcoxon)
    from scipy.stats import wilcoxon
    for mname in ("Grad-CAM", "Integrated Gradients", "GradientSHAP"):
        dd = np.array(scores[mname]["del"]) - np.array(scores["Random"]["del"])
        ii = np.array(scores[mname]["ins"]) - np.array(scores["Random"]["ins"])
        e3[mname]["wilcoxon_p_del_vs_random"] = float(wilcoxon(dd).pvalue) if np.any(dd) else None
        e3[mname]["wilcoxon_p_ins_vs_random"] = float(wilcoxon(ii).pvalue) if np.any(ii) else None
    R["E3"] = e3
    write_tex("tab_faithfulness", rows)

    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5))
    xs = np.linspace(0, 100, len(scores["Grad-CAM"]["dcurve"][0]))
    for mname in order[:5]:
        if mname in scores and scores[mname]["dcurve"]:
            ls = ":" if mname == "Random" else "-"
            axs[0].plot(xs, np.mean(scores[mname]["dcurve"], 0), ls, label=mname)
            axs[1].plot(xs, np.mean(scores[mname]["icurve"], 0), ls, label=mname)
    axs[0].set_title("Deletion (lower AUC = more faithful)"), axs[1].set_title("Insertion (higher AUC = more faithful)")
    for x_ in axs:
        x_.set_xlabel("% pixels removed / inserted"), x_.set_ylabel("p(predicted class)"), x_.grid(alpha=0.3)
    axs[1].legend(frameon=False, fontsize=7)
    savefig(fig, "deletion_insertion")

    # ------------------------------------------------------------------ E4 BraTS external localisation
    if not a.skip_brats:
        print("[E4] BraTS2020 external slices with expert masks")
        R["E4"] = brats_experiment(model, a)

    # ------------------------------------------------------------------ E5 perturbations
    print(f"[E5] explanation stability under perturbations ({a.n_pert} images)")
    pidx = stratified(y_true, a.n_pert, rng)
    X = torch.stack([load(i) for i in pidx])
    yt = y_true[pidx]
    base_cam, base_t = gradcam_batched(model, X)
    crop = int(round(150 * 0.65))
    off = (150 - crop) // 2

    def crop_resize(t):  # t: (B,C,H,W) tensor
        return F.interpolate(t[..., off:off + crop, off:off + crop], size=(150, 150), mode="bilinear", align_corners=False)

    perts = {
        "Horizontal flip": (lambda x: torch.flip(x, [-1]), lambda c: c[..., ::-1]),
        "Darker (0.5x)": (lambda x: x * 0.5, lambda c: c),
        "Brighter + contrast": (lambda x: ((x - 0.5) * 1.5 + 0.5 + 0.15).clamp(0, 1), lambda c: c),
        "Centre crop 65%": (crop_resize, None),
    }
    e5, rows = {}, ""
    acc_clean = float((base_t == yt).mean())
    e5["Clean"] = dict(accuracy=r(acc_clean))
    rows += f"Clean & {acc_clean*100:.1f} & -- & -- & {np.nanmean([energy_in(base_cam[k], head_mask(X[k])) for k in range(len(X))])*100:.1f} \\\\\n"
    examples = {}
    for pname, (fx, align) in perts.items():
        Xp = fx(X)
        cam_p, pred_p = gradcam_batched(model, Xp)
        acc = float((pred_p == yt).mean())
        flip_rate = float((pred_p != base_t).mean())
        if align is not None:
            ref = base_cam
            cmp = np.stack([align(c) for c in cam_p])
        else:  # crop: compare with the cropped+resized clean CAM
            ref = crop_resize(torch.from_numpy(base_cam)[:, None])[:, 0].numpy()
            cmp = cam_p
        corr = [np.corrcoef(ref[k].ravel(), cmp[k].ravel())[0, 1] for k in range(len(X))]
        he = [energy_in(cam_p[k], head_mask(Xp[k])) for k in range(len(X))]
        e5[pname] = dict(accuracy=r(acc), prediction_changed=r(flip_rate), cam_corr_mean=r(np.nanmean(corr)),
                         head_energy=r(np.nanmean(he)))
        rows += f"{pname.replace('%', chr(92) + '%')} & {acc*100:.1f} & {flip_rate*100:.1f} & {np.nanmean(corr):.2f} & {np.nanmean(he)*100:.1f} \\\\\n"
        examples[pname] = (Xp, cam_p, pred_p)
    R["E5"] = e5
    write_tex("tab_perturbation", rows)
    # figure: pick one image per class whose prediction changes under the most perturbations
    changes = sum((examples[p][2] != base_t).astype(int) for p in perts)
    show = [int(np.argmax(changes * (yt == ci) + (yt == ci) * 0.01)) for ci in (0, 3)]
    fig, axs = plt.subplots(2 * len(show), len(perts) + 1, figsize=(7.4, 2.9 * len(show)))
    for b, k in enumerate(show):
        cols = [("Clean", X[k], base_cam[k], base_t[k])] + [(p, examples[p][0][k], examples[p][1][k], examples[p][2][k]) for p in perts]
        for j, (pname, xi, ci_, pi) in enumerate(cols):
            axs[2 * b, j].imshow(xi.mean(0), cmap="gray", vmin=0, vmax=1)
            axs[2 * b, j].set_title(pname, fontsize=7)
            axs[2 * b + 1, j].imshow(overlay(xi, ci_))
            axs[2 * b + 1, j].set_title(f"pred: {NICE[CLASSES[pi]]}", fontsize=7,
                                        color="black" if pi == yt[k] else "red")
        axs[2 * b, 0].set_ylabel(f"true: {NICE[CLASSES[yt[k]]]}", fontsize=7)
    for x_ in axs.ravel():
        x_.set_xticks([]), x_.set_yticks([])
    savefig(fig, "perturbation_gradcam")

    # ------------------------------------------------------------------ E6 sanity check
    print(f"[E6] cascading parameter randomisation ({a.n_sanity} images)")
    sidx = stratified(y_true, a.n_sanity, rng)
    Xs = torch.stack([load(i) for i in sidx])
    ts = torch.from_numpy(y_pred[sidx])
    ref_gc, _ = gradcam_batched(model, Xs, ts)
    ref_ig = integrated_gradients(model, Xs, ts, n_steps=a.ig_steps)
    rand_model = copy.deepcopy(model)
    rl = [("fc2", rand_model.classifier[3]), ("fc1", rand_model.classifier[1]),
          ("conv3", rand_model.features[6]), ("conv2", rand_model.features[3]), ("conv1", rand_model.features[0])]
    torch.manual_seed(a.seed)
    e6 = {"steps": ["trained"], "gradcam_spearman": [1.0], "ig_spearman": [1.0]}

    def mean_spearman(A, B, absval=False):
        vals = []
        for k in range(len(A)):
            u, v = (np.abs(A[k]), np.abs(B[k])) if absval else (A[k], B[k])
            if np.std(u) < 1e-12 or np.std(v) < 1e-12:
                vals.append(0.0)
            else:
                vals.append(spearmanr(u.ravel(), v.ravel())[0])
        return float(np.nanmean(vals))

    for lname, layer in rl:
        layer.reset_parameters()
        g, _ = gradcam_batched(rand_model, Xs, ts)
        ig = integrated_gradients(rand_model, Xs, ts, n_steps=a.ig_steps)
        e6["steps"].append(f"+{lname}")
        e6["gradcam_spearman"].append(r(mean_spearman(ref_gc, g)))
        e6["ig_spearman"].append(r(mean_spearman(ref_ig, ig, absval=True)))
    R["E6"] = e6
    write_tex("tab_sanity", "".join(f"{s} & {g:.3f} & {i:.3f} \\\\\n" for s, g, i in
                                    zip(e6["steps"], e6["gradcam_spearman"], e6["ig_spearman"])))
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    ax.plot(e6["steps"], e6["gradcam_spearman"], "o-", label="Grad-CAM")
    ax.plot(e6["steps"], e6["ig_spearman"], "s--", label="Integrated Gradients (|attr|)")
    ax.set_ylabel("Spearman rank corr.\nwith trained-model map"), ax.set_xlabel("Layers randomised (top to bottom, cumulative)")
    ax.axhline(0, color="gray", lw=0.6), ax.grid(alpha=0.3), ax.legend(frameon=False, fontsize=7)
    savefig(fig, "sanity_randomisation")
    # visual: one image, maps after each randomisation step
    k = 0
    fig, axs = plt.subplots(1, 6, figsize=(7.2, 1.5))
    rm = copy.deepcopy(model)
    rl2 = [rm.classifier[3], rm.classifier[1], rm.features[6], rm.features[3], rm.features[0]]
    torch.manual_seed(a.seed)
    for j in range(6):
        if j > 0:
            rl2[j - 1].reset_parameters()
        g, _ = gradcam_batched(rm, Xs[k:k + 1], ts[k:k + 1])
        axs[j].imshow(overlay(Xs[k], g[0]))
        axs[j].set_title(e6["steps"][j], fontsize=7)
        axs[j].axis("off")
    savefig(fig, "sanity_example")

    R["runtime_sec"] = round(time.time() - t0, 1)
    OUT.mkdir(exist_ok=True)
    (OUT / "xai_results.json").write_text(json.dumps(R, indent=2))
    print(f"\nDone in {R['runtime_sec']}s -> xai_outputs/xai_results.json")


# --------------------------------------------------------------------------- #
BRATS = "https://huggingface.co/datasets/MaybeRichard/MedSeg-7D/resolve/main/BraTS2020"


def _fetch(url, dest):
    if dest.exists():
        return dest.read_bytes()
    for _ in range(3):
        try:
            data = urllib.request.urlopen(url, timeout=30).read()
            dest.write_bytes(data)
            return data
        except Exception:
            continue
    return None


def brats_experiment(model, a, n_tumour=40):
    cache = ROOT / "external_brats"
    cache.mkdir(exist_ok=True)
    items = []  # (name, PIL image, mask150 bool)
    for vol in range(1, 15):
        if len(items) >= n_tumour:
            break
        for s in range(20, 130, 2):
            if len(items) >= n_tumour:
                break
            name = f"volume_{vol}_slice_{s}.png"
            md = _fetch(f"{BRATS}/masks/volume_{vol}/{name}", cache / f"m_{vol}_{s}.png")
            if md is None:
                continue
            mask = np.array(Image.open(io.BytesIO(md)).convert("L"))
            if (mask > 0).mean() <= 0.005:
                continue
            idata = _fetch(f"{BRATS}/images/volume_{vol}/{name}", cache / f"i_{vol}_{s}.png")
            if idata is None:
                continue
            im = Image.open(io.BytesIO(idata)).convert("RGB")
            if np.array(im.convert("L")).std() < 1:
                continue
            m150 = np.array(Image.fromarray((mask > 0).astype(np.uint8) * 255).resize((150, 150), Image.NEAREST)) > 0
            items.append((f"vol{vol}/slice{s}", im, m150))
    if not items:
        print("  could not download BraTS slices - skipping E4")
        return {"error": "download failed"}
    X = torch.stack([TRANSFORM(im) for _, im, _ in items])
    masks = np.stack([m for _, _, m in items])
    with torch.no_grad():
        p = F.softmax(model(X.to(next(model.parameters()).device)), 1).cpu().numpy()
    pred = p.argmax(1)
    cam_pred, _ = gradcam_batched(model, X)
    cam_gl, _ = gradcam_batched(model, X, 0)  # explain the (correct) glioma class
    ig_gl = integrated_gradients(model, X, [0] * len(X), n_steps=a.ig_steps)
    res = dict(n=len(items), predictions={CLASSES[k]: int(v) for k, v in Counter(pred).items()},
               mean_conf=r(p.max(1).mean()), mean_p_glioma=r(p[:, 0].mean()),
               mask_area=r(masks.mean()))
    rows = f"Tumour-mask area (chance level) & {masks.mean()*100:.1f} & -- \\\\\n\\midrule\n"
    for nm, maps in (("Grad-CAM (predicted class)", cam_pred), ("Grad-CAM (glioma class)", cam_gl),
                     ("Integrated Gradients (glioma)", np.clip(ig_gl, 0, None))):
        e = np.array([energy_in(maps[k], masks[k]) for k in range(len(X))])
        pg = np.array([pointing_game(maps[k], masks[k]) for k in range(len(X))])
        res[nm] = dict(energy_in_mask=r(np.nanmean(e)), pointing_game=r(pg.mean()))
        rows += f"{nm} & {np.nanmean(e)*100:.1f} & {pg.mean()*100:.1f} \\\\\n"
    write_tex("tab_brats", rows)
    print(f"  predictions {res['predictions']}; Grad-CAM(glioma) energy-in-mask {res['Grad-CAM (glioma class)']['energy_in_mask']}")

    show = np.argsort(-masks.reshape(len(X), -1).mean(1))[:4]
    fig, axs = plt.subplots(len(show), 4, figsize=(6.4, 1.6 * len(show) + 0.5))
    for row, k in enumerate(show):
        axs[row, 0].imshow(X[k].mean(0), cmap="gray")
        axs[row, 0].contour(masks[k], levels=[0.5], colors="lime", linewidths=0.8)
        axs[row, 1].imshow(overlay(X[k], cam_pred[k]))
        axs[row, 1].contour(masks[k], levels=[0.5], colors="white", linewidths=0.6)
        axs[row, 2].imshow(overlay(X[k], cam_gl[k]))
        axs[row, 2].contour(masks[k], levels=[0.5], colors="white", linewidths=0.6)
        axs[row, 3].imshow(overlay(X[k], positive_norm(gaussian_filter(np.clip(ig_gl[k], 0, None), 1.5))))
        axs[row, 3].contour(masks[k], levels=[0.5], colors="white", linewidths=0.6)
        axs[row, 0].set_ylabel(f"pred: {NICE[CLASSES[pred[k]]]}\n({p[k].max()*100:.1f}%)", fontsize=7)
    for j, t in enumerate(["FLAIR + mask", "Grad-CAM\n(predicted class)", "Grad-CAM\n(glioma class)", "IG\n(glioma class)"]):
        axs[0, j].set_title(t, fontsize=8)
    for x_ in axs.ravel():
        x_.set_xticks([]), x_.set_yticks([])
    savefig(fig, "brats_localisation")
    return res


if __name__ == "__main__":
    main()
