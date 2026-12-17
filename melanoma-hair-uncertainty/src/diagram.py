"""Architectural block diagram of the proposed pipeline -> paper/figures/fig_pipeline.{png,pdf}"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import config as C


def box(ax, x, y, w, h, text, fc, fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, c="#333"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1.1, color=c))


def main():
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=220)
    ax.set_xlim(0, 10.8); ax.set_ylim(0, 4.6); ax.axis("off")
    blue, green, orange, red, grey = "#dbe9f7", "#dff0d8", "#fdebd0", "#f8d7da", "#eeeeee"
    box(ax, 0.1, 1.9, 1.3, 0.9, "ISIC 2019\ndermoscopy\n(25,331 imgs)\nMEL vs rest", grey)
    box(ax, 1.75, 1.9, 1.3, 0.9, "Centre crop\n+ resize 256\nLesion-grouped\n80/10/10 split", blue)
    box(ax, 3.4, 3.25, 1.55, 0.8, "Synthetic hair\ngenerator (test only)\nlow / med / high\n= OOD stress test", red)
    box(ax, 3.4, 1.9, 1.55, 0.9, "DullRazor\nblack-hat, 4 angles\nthreshold → mask\nTelea inpaint + median", green)
    box(ax, 3.4, 0.45, 1.55, 0.8, "Bypass\n(raw baseline)", grey)
    box(ax, 5.3, 1.9, 1.3, 0.9, "Augmentation\n(train): flip, rot,\nelastic, colour", blue)
    box(ax, 6.95, 1.9, 1.35, 0.9, "ResNet-50\nbackbone\n(ImageNet init.)\n2048-d features", orange)
    box(ax, 8.65, 2.55, 1.35, 0.75, "MC-Dropout head\np=0.3, T=20\nstochastic passes", orange)
    box(ax, 8.65, 1.35, 1.35, 0.75, "Deterministic\nhead (dropout off)", grey)
    box(ax, 5.3, 0.1, 4.9, 0.75, "Outputs: p(MEL)=mean_t p_t,  entropy,  mutual information (BALD)\n→ refer-to-clinician rule, calibration (ECE), Grad-CAM", green, 7.2)
    box(ax, 5.3, 3.5, 3.0, 0.8, "Hair coverage ρ = |mask| / |image|\n(correlated with uncertainty)", blue, 7.2)
    for a, b in [((1.4, 2.35), (1.75, 2.35)), ((3.05, 2.35), (3.4, 2.35)), ((4.95, 2.35), (5.3, 2.35)),
                 ((6.6, 2.35), (6.95, 2.35)), ((8.3, 2.55), (8.65, 2.85)), ((8.3, 2.2), (8.65, 1.85)),
                 ((9.3, 1.35), (9.3, 0.85)), ((3.05, 2.1), (3.4, 0.9)), ((4.95, 0.85), (5.3, 2.0)),
                 ((4.2, 3.25), (4.2, 2.8)), ((4.2, 2.8), (4.2, 2.8))]:
        arrow(ax, a, b)
    arrow(ax, (4.2, 2.8), (6.0, 3.5), "#888")
    ax.plot([10.0, 10.4, 10.4], [2.9, 2.9, 0.48], color="#333", lw=1.1); arrow(ax, (10.4, 0.48), (10.2, 0.48))
    plt.savefig(C.ROOT / "paper/figures/fig_pipeline.png", bbox_inches="tight"); plt.savefig(C.ROOT / "paper/figures/fig_pipeline.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
