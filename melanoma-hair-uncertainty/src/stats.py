"""Classification metrics and paired significance tests."""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score,
                             roc_curve)


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def cls_metrics(y, p, thr):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(auc=roc_auc_score(y, p), f1=f1_score(y, yh), acc=(yh == y).mean(),
                bal_acc=balanced_accuracy_score(y, yh), sens=tp / max(1, tp + fn),
                spec=tn / max(1, tn + fp), dice=2 * tp / max(1, 2 * tp + fp + fn))  # Dice == F1 for binary


def paired_bootstrap_auc(y, pa, pb, n=2000, seed=0):
    """Two-sided paired-bootstrap test of AUC(b) - AUC(a). Returns (delta, ci_lo, ci_hi, p)."""
    rng = np.random.default_rng(seed)
    N = len(y); d = []
    for _ in range(n):
        i = rng.integers(0, N, N)
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
    d = np.array(d)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(roc_auc_score(y, pb) - roc_auc_score(y, pa)), *np.percentile(d, [2.5, 97.5]), float(min(1.0, p))


def mcnemar(y, pa, pb, thr_a, thr_b):
    """Exact McNemar test on per-image correctness of two classifiers."""
    ca = ((pa >= thr_a).astype(int) == y); cb = ((pb >= thr_b).astype(int) == y)
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
