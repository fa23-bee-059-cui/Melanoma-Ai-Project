"""Uncertainty measures from T Monte-Carlo probabilities p_mc [T,N] (binary)."""
import numpy as np
from sklearn.metrics import roc_auc_score

EPS = 1e-8


def _H(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def decompose(p_mc):
    """Returns mean prob, predictive entropy H[E p], expected entropy E[H p], mutual information (BALD)."""
    pm = p_mc.mean(0)
    pred_ent = _H(pm)
    exp_ent = _H(p_mc).mean(0)
    return pm, pred_ent, exp_ent, pred_ent - exp_ent


def ece(p, y, bins=15):
    """Expected calibration error for the positive-class probability (equal-width bins)."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def nll(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def error_detection_auroc(unc, correct):
    """How well does uncertainty rank mistakes above correct predictions?"""
    err = (~correct).astype(int)
    return float(roc_auc_score(err, unc)) if 0 < err.sum() < len(err) else float("nan")


def ood_auroc(unc_in, unc_ood):
    """AUROC for separating in-distribution (clean) from OOD (hairy) images by uncertainty."""
    y = np.r_[np.zeros(len(unc_in)), np.ones(len(unc_ood))]
    return float(roc_auc_score(y, np.r_[unc_in, unc_ood]))


def risk_coverage(unc, correct, n=50):
    """Accuracy of the retained set when the most uncertain (1-c) fraction is referred to a clinician."""
    order = np.argsort(unc)
    cov = np.linspace(0.1, 1.0, n)
    acc = [correct[order[: max(1, int(c * len(unc)))]].mean() for c in cov]
    return cov, np.array(acc)
