"""Author: Sunusi Ibrahim Muhammad (https://github.com/MSunusi) -- MIT License.

Regenerate the data figures of the ArtEmotion-28 system paper.

Usage:
    python make_figures.py --repo path/to/artemotion-28 \
                           --final-results path/to/ALL_RESULTS/results \
                           --exp4-log path/to/exp4_pipeline_log.txt

--final-results is the results/ folder of the final (Exp 5) run's ALL_RESULTS.zip.
Writes progression.pdf, per_language_final.pdf, confusion.pdf, holdout_grid.pdf and
per_language_gain.pdf (Exp 4, appendix) into figures/ next to this script.
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

OUT = Path(__file__).resolve().parent / "figures"
EMOTIONS = ["amusement", "anger", "awe", "contentment", "disgust", "excitement", "fear", "sadness"]
GREY, BLUE, ORANGE, BLUE_TEXT = "#6B6B6B", "#1F6FB2", "#C1661C", "#1A5E99"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def progression():
    """ST1 dev macro-F1 of the submitted runs, Exp 1-5 (values from each run's results table)."""
    exps = ["Exp 1", "Exp 2", "Exp 3", "Exp 4", "Exp 5"]
    text = [0.548, 0.551, 0.577, 0.580, 0.598]
    mm = [0.559, 0.574, 0.584, 0.588, 0.595]
    passed = [True, True, False, True, True]
    x = np.arange(len(exps))
    fig, ax = plt.subplots(figsize=(2.9, 2.3))
    ax.plot(x, text, "-s", color=GREY, ms=4, lw=1.2)
    ax.plot(x, mm, "-", color=BLUE, lw=1.2)
    for xi, v, ok in zip(x, mm, passed):
        ax.plot(xi, v, "o", ms=5, color=BLUE, mfc=BLUE if ok else "white", mew=1.2)
    ax.text(0.12, 0.5445, "text-only", fontsize=8, color="#555555", va="center")
    ax.text(-0.27, 0.5785, "multimodal", fontsize=8, color=BLUE_TEXT, va="center")
    ax.axhline(0.550, color=GREY, ls="--", lw=0.8)
    ax.axhline(0.535, color=BLUE, ls="--", lw=0.8)
    ax.text(4.25, 0.5512, "text-only baseline", va="bottom", ha="right", fontsize=7, color="#555555")
    ax.text(4.25, 0.5362, "multimodal baseline", va="bottom", ha="right", fontsize=7, color=BLUE_TEXT)
    ax.annotate("fails decoy test", xy=(2, 0.584), xytext=(0.55, 0.594), fontsize=7, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555"))
    ax.set_xticks(x)
    ax.set_xticklabels(exps)
    ax.set_ylabel("Dev macro-F1 (ST1)")
    ax.set_xlim(-0.3, 4.3)
    ax.set_ylim(0.528, 0.605)
    ax.set_title("Each change raised the dev score", loc="right")
    fig.savefig(OUT / "progression.pdf")
    plt.close(fig)


def exp4_table(exp4_log):
    """Per-language dev macro-F1 of Exp 4, parsed from its pipeline log."""
    txt = Path(exp4_log).read_text(encoding="utf-8")
    block = txt[txt.index("--- ST1 per language"):txt.index("multimodal > text-only")]
    rows = re.findall(r"^\s*\d*\t?\s*([A-Za-z]+)\s+([\d.]+)\s+([\d.]+)\s+(-?[\d.]+)\s*$", block, re.M)
    return pd.DataFrame(rows, columns=["language", "f1_text", "f1_mm", "delta"]).astype(
        {"f1_text": float, "f1_mm": float, "delta": float})


def per_language(d, filename):
    """Per-language dev macro-F1, text-only vs multimodal (columns language, f1_text, f1_mm, delta)."""
    d = d.sort_values("delta").reset_index(drop=True)
    y = np.arange(len(d))
    up = (d.delta > 0).to_numpy()
    fig, ax = plt.subplots(figsize=(2.45, 4.6))
    for i, r in d.iterrows():
        ax.plot([r.f1_text, r.f1_mm], [i, i], color=BLUE if r.delta > 0 else ORANGE, lw=1.2, zorder=1)
    ax.scatter(d.f1_text, y, s=14, facecolor="white", edgecolor=GREY, lw=1, zorder=2, label="text-only")
    ax.scatter(d.f1_mm[up], y[up], s=14, color=BLUE, zorder=3, label="+image, gain")
    ax.scatter(d.f1_mm[~up], y[~up], s=16, marker="D", color=ORANGE, zorder=3, label="+image, loss")
    ax.set_yticks(y)
    ax.set_yticklabels(d.language)
    ax.set_xlabel("Dev macro-F1")
    ax.set_title(f"Image prior helps in {int(up.sum())} of {len(d)} languages", loc="right")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.11), ncol=1, handletextpad=0.2, borderaxespad=0)
    ax.margins(x=0.04, y=0.02)
    fig.savefig(OUT / filename)
    plt.close(fig)


def confusion(repo, text_pred):
    """Row-normalised confusion matrix of the final text-only run on real (non-decoy) dev rows."""
    repo = Path(repo)
    ann = pd.read_csv(repo / "annotations" / "artelingo28_train_val.csv", low_memory=False)
    ann["emotion"] = ann.emotion.astype(str).str.strip().str.lower()
    ann["caption"] = ann.caption.astype(str)
    val = ann[(ann.split == "val") & ann.emotion.isin(EMOTIONS)]
    gold = val[["language", "caption", "image_name", "emotion"]].drop_duplicates(["language", "caption", "image_name"])
    test = pd.read_csv(repo / "phase_inputs" / "dev" / "st1_test.csv")
    pred = pd.read_csv(text_pred).rename(columns={"label": "pred"})
    m = test.merge(gold.rename(columns={"image_name": "image"}), on=["language", "caption", "image"], how="left")
    m = m.merge(pred, on="id")
    real = m[m.emotion.notna()]
    cm = confusion_matrix(real.emotion, real.pred, labels=EMOTIONS)
    cm = cm / cm.sum(1, keepdims=True)
    order = ["amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness"]
    short = ["amu", "awe", "con", "exc", "ang", "dis", "fea", "sad"]
    M = pd.DataFrame(cm, index=EMOTIONS, columns=EMOTIONS).loc[order, order].to_numpy() * 100
    fig, ax = plt.subplots(figsize=(2.9, 2.75))
    ax.imshow(M, cmap="Blues", vmin=0, vmax=100)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > 55 else "black")
    ax.set_xticks(range(8))
    ax.set_xticklabels(short, rotation=90)
    ax.set_yticks(range(8))
    ax.set_yticklabels(short)
    ax.axhline(3.5, color="black", lw=0.8)
    ax.axvline(3.5, color="black", lw=0.8)
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("Gold emotion")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Positive misses stay positive", loc="right")
    fig.savefig(OUT / "confusion.pdf")
    plt.close(fig)
    print(f"confusion matrix from {len(real)} dev rows")


def holdout_grid(grid_csv):
    """Holdout macro-F1 of the final multimodal system over image features x beta x gamma."""
    g = pd.read_csv(grid_csv)
    feats = [("clip_l14", "CLIP ViT-L/14"), ("siglip_so400m", "SigLIP so400m"), ("clip_l14+siglip_so400m", "CLIP + SigLIP")]
    betas, gammas = sorted(g.beta.unique()), sorted(g.gamma.unique())
    best = g.loc[g.holdout_f1.idxmax()]
    lo, hi = g.holdout_f1.min() * 100, g.holdout_f1.max() * 100
    fig, axes = plt.subplots(3, 1, figsize=(5.6, 3.9), sharex=True)
    for ax, (f, name) in zip(axes, feats):
        Z = g[g.features == f].pivot(index="gamma", columns="beta", values="holdout_f1").loc[gammas, betas].to_numpy() * 100
        im = ax.imshow(Z, cmap="viridis", vmin=lo, vmax=hi, aspect="auto")
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                ax.text(j, i, f"{Z[i, j]:.1f}", ha="center", va="center", fontsize=7, color="black" if Z[i, j] > 59 else "white")
        ax.set_yticks(range(len(gammas)))
        ax.set_yticklabels([f"{x:g}" for x in gammas])
        ax.set_ylabel(r"$\gamma$")
        ax.set_title(name, loc="left")
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if f == best.features:
            ax.add_patch(plt.Rectangle((betas.index(best.beta) - 0.5, gammas.index(best.gamma) - 0.5), 1, 1, fill=False, ec="red", lw=1.4))
    axes[-1].set_xticks(range(len(betas)))
    axes[-1].set_xticklabels([f"{b:g}" for b in betas])
    axes[-1].set_xlabel(r"Image weight $\beta$")
    fig.subplots_adjust(hspace=0.55)
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label("Holdout macro-F1 (x100)")
    fig.savefig(OUT / "holdout_grid.pdf")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--final-results", required=True)
    ap.add_argument("--exp4-log", required=True)
    a = ap.parse_args()
    res = Path(a.final_results)
    OUT.mkdir(exist_ok=True)
    progression()
    final = pd.read_csv(res / "st1_per_language_val.csv").rename(columns={"f1_multimodal": "f1_mm"})
    per_language(final, "per_language_final.pdf")
    per_language(exp4_table(a.exp4_log), "per_language_gain.pdf")
    confusion(a.repo, res / "st1_dev_predictions_text.csv")
    holdout_grid(res / "st1_beta_gamma_grid_holdout.csv")
