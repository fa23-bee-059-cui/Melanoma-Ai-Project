"""Full evaluation + ablation.

Configurations (ablation grid):
  A  baseline        raw images          deterministic head
  B  +DullRazor      DullRazor images    deterministic head
  C  +MC Dropout     raw images          T stochastic passes
  D  full pipeline   DullRazor images    T stochastic passes
Scenarios: `clean` test set, and `hair-<sev>` synthetic-hair OOD test set.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config as C
from . import inference, stats, uncertainty as U
from .data import read_split

CFG = {"A": ("raw", False), "B": ("dr", False), "C": ("raw", True), "D": ("dr", True)}
NAMES = {"A": "Baseline (ResNet-50)", "B": "+ DullRazor", "C": "+ MC Dropout", "D": "DullRazor + MC Dropout (ours)"}


def get_preds(out, tag, ckpt, df, variant, T, cache_dir):
    f = Path(out) / "preds" / f"{tag}.npz"
    if f.exists():
        z = np.load(f); return {k: z[k] for k in z.files}
    r = inference.run(ckpt, df, variant, T, cache_dir)
    f.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(f, **r)
    return r


def prob(r, mc):
    return r["mc"].mean(0) if mc else r["det"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[C.SEED])
    ap.add_argument("--severity", default="high")
    ap.add_argument("--T", type=int, default=C.MC_PASSES)
    ap.add_argument("--cache_dir", default=str(C.CACHE_DIR))
    ap.add_argument("--weights", default=str(C.WEIGHT_DIR))
    ap.add_argument("--out", default=str(C.RESULT_DIR))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    val, test = read_split("val"), read_split("test")
    scen = {"clean": {"raw": "raw", "dr": "dr"},
            f"hair-{a.severity}": {"raw": f"hair-{a.severity}-raw", "dr": f"hair-{a.severity}-dr"}}
    rows, pvals, extra = [], [], {}
    for seed in a.seeds:
        P = {}
        for mv in ("raw", "dr"):
            ck = Path(a.weights) / f"{mv}_s{seed}.pt"
            P[("val", mv)] = get_preds(out, f"val_{mv}_s{seed}", ck, val, mv, a.T, a.cache_dir)
            for s, vmap in scen.items():
                P[(s, mv)] = get_preds(out, f"{s}_{mv}_s{seed}", ck, test, vmap[mv], a.T, a.cache_dir)
        thr = {k: stats.youden_threshold(P[("val", mv)]["y"], prob(P[("val", mv)], mc))
               for k, (mv, mc) in CFG.items()}          # operating point fixed on CLEAN validation data
        for s in scen:
            y = P[(s, "raw")]["y"]
            pr = {k: prob(P[(s, mv)], mc) for k, (mv, mc) in CFG.items()}
            for k, (mv, mc) in CFG.items():
                p, m = pr[k], stats.cls_metrics(y, pr[k], thr[k])
                m.update(ece=U.ece(p, y), brier=U.brier(p, y), nll=U.nll(p, y))
                correct = (p >= thr[k]) == y
                if mc:
                    _, ent, _, mi = U.decompose(P[(s, mv)]["mc"])
                    m.update(err_auroc_mi=U.error_detection_auroc(mi, correct),
                             err_auroc_ent=U.error_detection_auroc(ent, correct), mean_mi=float(mi.mean()))
                    keep = np.argsort(ent)[: int(0.8 * len(y))]            # refer 20% most uncertain
                    m["f1_at_80cov"] = stats.cls_metrics(y[keep], p[keep], thr[k])["f1"]
                rows.append(dict(seed=seed, scenario=s, config=k, name=NAMES[k], **m))
            if seed == a.seeds[0]:
                for ref, tgt in [("A", "B"), ("A", "C"), ("A", "D"), ("B", "D"), ("C", "D")]:
                    d, lo, hi, p_auc = stats.paired_bootstrap_auc(y, pr[ref], pr[tgt])
                    p_mc = stats.mcnemar(y, pr[ref], pr[tgt], thr[ref], thr[tgt])
                    pvals.append(dict(scenario=s, ref=ref, vs=tgt, d_auc=d, ci_lo=lo, ci_hi=hi,
                                      p_auc_bootstrap=p_auc, p_mcnemar=p_mc))
        # OOD detection by uncertainty + hair-coverage correlation (seed-level)
        c, h = P[("clean", "raw")], P[(f"hair-{a.severity}", "raw")]
        for k in ("C", "D"):
            mv = CFG[k][0]
            _, e1, _, m1 = U.decompose(P[("clean", mv)]["mc"]); _, e2, _, m2 = U.decompose(P[(f"hair-{a.severity}", mv)]["mc"])
            extra[f"seed{seed}_{k}_ood_auroc_mi"] = U.ood_auroc(m1, m2)
            extra[f"seed{seed}_{k}_ood_auroc_entropy"] = U.ood_auroc(e1, e2)
            st = pd.read_csv(Path(a.cache_dir) / f"hair-{a.severity}-raw_stats.csv").set_index("image").loc[test.image]
            rho, p = spearmanr(st["hair_frac"].values, m2)
            extra[f"seed{seed}_{k}_spearman_hairfrac_vs_MI"] = [float(rho), float(p)]
    df = pd.DataFrame(rows); df.to_csv(out / "metrics_all.csv", index=False)
    pd.DataFrame(pvals).to_csv(out / "pvalues.csv", index=False)
    json.dump(extra, open(out / "uncertainty_extra.json", "w"), indent=2)
    write_tables(df, pd.DataFrame(pvals), out, a.severity)
    print(df.groupby(["scenario", "config"])[["auc", "f1", "sens", "spec", "ece"]].mean().round(4))


def write_tables(df, pv, out, sev):
    """Writes LaTeX tables that paper/main.tex \\input{}s automatically."""
    t = Path(out) / "tables"; t.mkdir(exist_ok=True)
    g = df.drop(columns="name").groupby(["scenario", "config"]).agg(["mean", "std"])
    def cell(s, k, m, f="{:.3f}"):
        mu, sd = g.loc[(s, k), (m, "mean")], g.loc[(s, k), (m, "std")]
        return f.format(mu) + (f" $\\pm$ {sd:.3f}" if np.isfinite(sd) and sd > 0 else "")
    L = ["\\begin{tabular}{llcccccc}", "\\toprule",
         "Test set & Config. & AUC & F1/Dice & Sens. & Spec. & ECE$\\downarrow$ & NLL$\\downarrow$\\\\", "\\midrule"]
    for s in ["clean", f"hair-{sev}"]:
        for k in "ABCD":
            lab = "Clean" if s == "clean" else f"Hair ({sev})"
            L.append(f"{lab if k=='A' else ''} & {k} & " + " & ".join(cell(s, k, m) for m in
                     ["auc", "f1", "sens", "spec", "ece", "nll"]) + "\\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule"; L.append("\\end{tabular}")
    (t / "table_ablation.tex").write_text("\n".join(L))
    P = ["\\begin{tabular}{llcccc}", "\\toprule", "Test set & Comparison & $\\Delta$AUC & 95\\% CI & $p$ (bootstrap) & $p$ (McNemar)\\\\", "\\midrule"]
    for _, r in pv.iterrows():
        P.append(f"{r.scenario} & {r.vs} vs {r.ref} & {r.d_auc:+.3f} & [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & {r.p_auc_bootstrap:.3g} & {r.p_mcnemar:.3g}\\\\")
    P += ["\\bottomrule", "\\end{tabular}"]
    (t / "table_pvalues.tex").write_text("\n".join(P))


if __name__ == "__main__":
    main()
