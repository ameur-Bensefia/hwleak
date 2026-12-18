"""Step 22: Figures 2-4 from the tables written by scripts 07 and 20 (PDF and 600-dpi PNG in <output_dir>/figures)."""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

from _common import load_cfg, out

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paths.yaml")
args = ap.parse_args()
cfg = load_cfg(args.config)
R = os.path.join(cfg["output_dir"], "tables")
OUT = os.path.dirname(out(cfg, "figures", "x"))
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9, "axes.linewidth": 0.8,
                     "mathtext.fontset": "dejavuserif"})
BLUE, RED, GREY = "#2166ac", "#b2182b", "#7f7f7f"

# Fig. 2: leakage gap
gs = pd.read_csv(f"{R}/table4_gap_samplelevel.csv").set_index(["dataset", "pipeline"])
gp = pd.read_csv(f"{R}/table4_gap_subjectlevel.csv").set_index(["dataset", "pipeline"])
rows = [("PaHaW, SVM", "pahaw", "P1_svm", "f"), ("PaHaW, RF", "pahaw", "P1_rf", "f"), ("PaHaW, XGBoost", "pahaw", "P2_xgb", "f"),
        ("PaHaW, CNN-BiGRU", "pahaw", "P8", "n"), ("NHPD pen, SVM", "newhandpdsig", "P1_svm", "f"),
        ("NHPD pen, RF", "newhandpdsig", "P1_rf", "f"), ("NHPD pen, XGBoost", "newhandpdsig", "P2_xgb", "f"),
        ("NHPD pen, CNN-BiGRU", "newhandpdsig", "P8", "n"), ("NHPD released, SVM", "newhandpd", "P1_svm", "f"),
        ("NHPD released, RF", "newhandpd", "P1_rf", "f"), ("NHPD released, XGBoost", "newhandpd", "P2_xgb", "f"),
        ("NHPD img, ResNet-50", "newhandpd", "P4", "n"), ("NHPD img, identity-only", "newhandpd", "P4_identity_only", "i"),
        ("HandPD, ResNet-50", "handpd", "P4", "n"), ("HandPD, identity-only", "handpd", "P4_identity_only", "i")]
STY = {"f": (BLUE, "o"), "n": (RED, "o"), "i": (GREY, "D")}
fig, axes = plt.subplots(1, 2, figsize=(6.3, 4.6), sharey=True)
y = np.arange(len(rows))[::-1]
for ax, g, title in ((axes[0], gs, "Per sample"), (axes[1], gp, "Per participant")):
    for yi, (lab, ds, pl, k) in zip(y, rows):
        r = g.loc[(ds, pl)]
        c, m = STY[k]
        ax.errorbar(100 * r.delta, yi, xerr=[[100 * (r.delta - r.delta_lo)], [100 * (r.delta_hi - r.delta)]], fmt=m,
                    color=c, ms=4.5, capsize=2.5, lw=1.1)
    ax.axvline(0, ls=":", color="k", lw=0.8)
    ax.set_title(title, fontsize=9.5)
    ax.grid(axis="x", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_yticks(y)
axes[0].set_yticklabels([r[0] for r in rows])
fig.supxlabel("Δ balanced accuracy (sample-wise minus subject-wise, points)", fontsize=9, y=0.085)
h = [Line2D([], [], color=BLUE, marker="o", ls="", label="Handcrafted features"),
     Line2D([], [], color=RED, marker="o", ls="", label="Disease-trained network"),
     Line2D([], [], color=GREY, marker="D", ls="", label="Identity-only network")]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.55, 0.0))
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(f"{OUT}/Figure_2.png", dpi=600)
fig.savefig(f"{OUT}/Figure_2.pdf")
plt.close(fig)

# Fig. 3: adversarial variants
w = pd.read_csv(f"{R}/table8_adversarial_subjectlevel.csv").set_index(["dataset", "pipeline"])
groups = [("HandPD\nResNet-50", "handpd", "P4"), ("NHPD images\nResNet-50", "newhandpd", "P4"),
          ("NHPD pen\nCNN-BiGRU", "newhandpdsig", "P8"), ("PaHaW\nCNN-BiGRU", "pahaw", "P8")]
vs = [("erm", "ERM", "#4d4d4d"), ("dann", "DANN", "#4393c3"), ("controls_only", "Controls-only", "#92c5de"),
      ("wade_nocon", "WADE−con", "#f4a582"), ("wade", "WADE", "#b2182b")]
fig, ax = plt.subplots(figsize=(6.3, 3.3))
bw = 0.16
for gi, (lab, ds, net) in enumerate(groups):
    for vi, (v, name, col) in enumerate(vs):
        r = w.loc[(ds, f"{net}_{v}")]
        x = gi + (vi - 2) * bw
        ax.bar(x, 100 * r.bacc, bw * 0.92, color=col, label=name if gi == 0 else None)
        ax.errorbar(x, 100 * r.bacc, yerr=[[100 * (r.bacc - r.bacc_lo)], [100 * (r.bacc_hi - r.bacc)]], fmt="none",
                    ecolor="k", capsize=1.8, lw=0.8)
ax.axhline(50, ls=":", color="k", lw=0.8)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels([g[0] for g in groups])
ax.set_ylim(40, 100)
ax.set_ylabel("Balanced accuracy (%)")
ax.grid(axis="y", color="#dddddd", lw=0.6)
ax.set_axisbelow(True)
ax.legend(ncol=5, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.14))
fig.tight_layout()
fig.savefig(f"{OUT}/Figure_3.png", dpi=600)
fig.savefig(f"{OUT}/Figure_3.pdf")
plt.close(fig)

# Fig. 4: cross-dataset transfer
t9 = pd.read_csv(f"{R}/table9_cross_subjectlevel.csv")
dirs = [("NewHandPD → HandPD\n(61 unseen participants)", "cross:newhandpd->handpd+testexcl"),
        ("NewHandPD + HandPD →\nPaHaW spirals", "cross:newhandpd+handpd->pahaw")]
fig, ax = plt.subplots(figsize=(5.2, 3.1))
bw = 0.24
for gi, (lab, d) in enumerate(dirs):
    for vi, (v, name, col) in enumerate([("P4_erm", "ERM", "#4d4d4d"), ("P4_dann", "DANN", "#4393c3"),
                                         ("P4_wade", "WADE", "#b2182b")]):
        q = t9[(t9.protocol == d) & (t9.pipeline == v)].iloc[0]
        x = gi + (vi - 1) * bw
        ax.bar(x, 100 * q.bacc, bw * 0.9, color=col, label=name if gi == 0 else None)
        ax.errorbar(x, 100 * q.bacc, yerr=[[100 * (q.bacc - q.bacc_lo)], [100 * (q.bacc_hi - q.bacc)]], fmt="none",
                    ecolor="k", capsize=2, lw=0.8)
ax.axhline(50, ls=":", color="k", lw=0.8)
ax.set_xticks(range(len(dirs)))
ax.set_xticklabels([d[0] for d in dirs], fontsize=8.5)
ax.set_ylim(40, 100)
ax.set_ylabel("Balanced accuracy (%)")
ax.grid(axis="y", color="#dddddd", lw=0.6)
ax.set_axisbelow(True)
ax.legend(ncol=3, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15))
fig.tight_layout()
fig.savefig(f"{OUT}/Figure_4.png", dpi=600)
fig.savefig(f"{OUT}/Figure_4.pdf")
plt.close(fig)
print("figures written to", OUT)
