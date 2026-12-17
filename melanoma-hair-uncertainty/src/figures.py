"""Paper / notebook figures. Usage: python -m src.figures grid|hair|gradcam|uq"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import config as C
from . import uncertainty as U
from .data import find_image, read_split
from .gradcam import GradCAM, overlay
from .hair import dullrazor, hair_mask, rng_for, synth_hair
from .inference import load_model
from .preprocess_cache import load_square

FIG = C.ROOT / "paper" / "figures"
rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _pick(df, n=5, seed=1, hairy_first=True):
    """5 samples: 2 melanoma + 3 non-melanoma, preferring images with visible hair."""
    rng = np.random.default_rng(seed)
    if n < 3:
        return df.sample(n, random_state=seed)
    mel, oth = df[df.label == 1], df[df.label == 0]
    return pd.concat([mel.sample(2, random_state=seed), oth.sample(n - 2, random_state=seed)])


def grid(img_dir=C.IMG_DIR, out=FIG / "fig_data_grid.png", split="train", n=5):
    """Data Summary Grid: original / detected hair mask / DullRazor output, with ground-truth label."""
    df = _pick(read_split(split), n)
    fig, ax = plt.subplots(3, n, figsize=(2.2 * n, 6.6), dpi=200)
    for j, (_, r) in enumerate(df.iterrows()):
        im = load_square(find_image(img_dir, r.image))
        clean, mask = dullrazor(im)
        for i, (x, t) in enumerate([(rgb(im), "Original"), (mask, "Hair mask"), (rgb(clean), "DullRazor")]):
            ax[i, j].imshow(x, cmap="gray" if i == 1 else None); ax[i, j].axis("off")
            if i == 0:
                ax[i, j].set_title(f"{r.class_name}  ({'melanoma' if r.label else 'benign/other'})", fontsize=8)
            if j == 0:
                ax[i, j].text(-0.08, 0.5, t, transform=ax[i, j].transAxes, rotation=90, va="center", ha="right", fontsize=9)
    plt.tight_layout(); out.parent.mkdir(parents=True, exist_ok=True); plt.savefig(out); plt.close()


def hair(img_dir=C.IMG_DIR, out=FIG / "fig_synthetic_hair.png"):
    r = _pick(read_split("test"), 1).iloc[0]
    im = load_square(find_image(img_dir, r.image))
    fig, ax = plt.subplots(2, 4, figsize=(9, 4.8), dpi=200)
    for j, sev in enumerate(["clean", "low", "medium", "high"]):
        x = im
        if sev != "clean":
            lo, hi = C.SEVERITY[sev]; rng = rng_for(r.image); x, _ = synth_hair(im, int(rng.integers(lo, hi + 1)), rng)
        ax[0, j].imshow(rgb(x)); ax[0, j].set_title(sev if sev == "clean" else f"{sev} hair", fontsize=9)
        ax[1, j].imshow(rgb(dullrazor(x)[0])); ax[0, j].axis("off"); ax[1, j].axis("off")
    ax[0, 0].text(-0.05, 0.5, "Input", transform=ax[0, 0].transAxes, rotation=90, va="center", ha="right")
    ax[1, 0].text(-0.05, 0.5, "+DullRazor", transform=ax[1, 0].transAxes, rotation=90, va="center", ha="right")
    plt.tight_layout(); plt.savefig(out); plt.close()


def gradcam(seed=C.SEED, sev="high", n=4, out=FIG / "fig_gradcam.png"):
    """Rows: clean-raw, hairy-raw (baseline), hairy-DullRazor. Title shows p(MEL) and MC mutual information."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    test = read_split("test"); pick = _pick(test, n, seed=3)
    from .data import ISICDataset
    mr, md = load_model(Path(__import__("os").environ.get("W_DIR", C.WEIGHT_DIR)) / f"raw_s{seed}.pt", dev), load_model(Path(__import__("os").environ.get("W_DIR", C.WEIGHT_DIR)) / f"dr_s{seed}.pt", dev)
    rows = [("Clean, no removal", mr, "raw"), (f"Hair ({sev}), no removal", mr, f"hair-{sev}-raw"), (f"Hair ({sev}) + DullRazor", md, f"hair-{sev}-dr")]
    fig, ax = plt.subplots(len(rows), n, figsize=(2.3 * n, 2.4 * len(rows)), dpi=200)
    for i, (title, model, var) in enumerate(rows):
        cam = GradCAM(model)
        ds = ISICDataset(pick, var)
        for j in range(n):
            x, y = ds[j]; c, p = cam(x[None].to(dev))
            _, pm = model.predict(x[None].to(dev), C.MC_PASSES); mi = U.decompose(pm.cpu().numpy())[3][0]
            im = cv2.cvtColor(cv2.imread(str(ds.dir / f"{pick.iloc[j].image}.jpg")), cv2.COLOR_BGR2RGB)
            im = im[(im.shape[0] - C.CROP) // 2:][:C.CROP, (im.shape[1] - C.CROP) // 2:][:, :C.CROP]
            ax[i, j].imshow(overlay(im, c)); ax[i, j].axis("off")
            ax[i, j].set_title(f"y={int(y)}  p={p:.2f}  MI={mi:.3f}", fontsize=7)
        ax[i, 0].text(-0.05, 0.5, title, transform=ax[i, 0].transAxes, rotation=90, va="center", ha="right", fontsize=7)
    plt.tight_layout(); plt.savefig(out); plt.close()


def uq(seed=C.SEED, sev="high", out_dir=FIG):
    """Reliability diagram, uncertainty histograms (clean vs hairy) and risk-coverage curve."""
    R = Path(__import__("os").environ.get("R_DIR", C.RESULT_DIR)) / "preds"; L = lambda s, v: np.load(R / f"{s}_{v}_s{seed}.npz")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2), dpi=200)
    s2 = f"hair-{sev}"
    for lab, sc, mv, ls in [("A clean", "clean", "raw", "--"), ("D clean", "clean", "dr", "-"), ("A hair", s2, "raw", "--"), ("D hair", s2, "dr", "-")]:
        z = L(sc, mv); y = z["y"]; p = z["det"] if lab.startswith("A") else z["mc"].mean(0)
        b = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, b) - 1, 0, 9)
        xs = [p[idx == k].mean() for k in range(10) if (idx == k).sum() > 5]; ys = [y[idx == k].mean() for k in range(10) if (idx == k).sum() > 5]
        ax[0].plot(xs, ys, ls, marker="o", ms=3, label=lab)
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8); ax[0].set(xlabel="Predicted P(MEL)", ylabel="Observed frequency", title="Reliability"); ax[0].legend(fontsize=7)
    for sc, col in [("clean", "tab:blue"), (s2, "tab:red")]:
        mi = U.decompose(L(sc, "dr")["mc"])[3]; ax[1].hist(mi, bins=40, alpha=0.55, color=col, label=sc, density=True)
    ax[1].set(xlabel="Mutual information (model D)", title="Epistemic uncertainty"); ax[1].legend(fontsize=7); ax[1].set_yscale("log")
    for lab, sc, mv, mc in [("A clean", "clean", "raw", False), ("D clean", "clean", "dr", True), ("A hair", s2, "raw", False), ("D hair", s2, "dr", True)]:
        z = L(sc, mv); p = z["mc"].mean(0) if mc else z["det"]; ent = U.decompose(z["mc"])[1]
        cov, acc = U.risk_coverage(ent, (p >= 0.5) == z["y"]); ax[2].plot(cov, acc, label=lab)
    ax[2].set(xlabel="Coverage", ylabel="Accuracy on retained", title="Selective prediction"); ax[2].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(Path(out_dir) / "fig_uncertainty.png"); plt.close()


if __name__ == "__main__":
    {"grid": grid, "hair": hair, "gradcam": gradcam, "uq": uq}[sys.argv[1]]()
