"""Figures for the report (matplotlib, Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..common.stats import roc_auc  # noqa: E402


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score_distributions(df: pd.DataFrame, out: Path) -> None:
    """Fig 1: z-score distributions, watermarked vs normal, per detector (no attack)."""
    base = df[(df.attack == "none") & (df.boundary == "auto")]
    dets = sorted(base.detector.unique())
    fig, axes = plt.subplots(1, len(dets), figsize=(4.2 * len(dets), 3.4), squeeze=False)
    for ax, det in zip(axes[0], dets):
        sub = base[base.detector == det]
        for flag, label in ((False, "normal"), (True, "watermarked")):
            ax.hist(sub[sub.watermarked == flag].z_score, bins=15, alpha=0.6, label=label)
        ax.set(title=det, xlabel="z-score", ylabel="documents")
        ax.legend()
    _save(fig, out / "fig1_score_distributions.png")


def roc_curves(df: pd.DataFrame, out: Path) -> None:
    base = df[(df.attack == "none") & (df.boundary == "auto")]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for det in sorted(base.detector.unique()):
        sub = base[base.detector == det]
        pos, neg = sub[sub.watermarked].z_score.values, sub[~sub.watermarked].z_score.values
        if not len(pos) or not len(neg):
            continue
        thr = np.unique(np.concatenate([pos, neg, [-np.inf, np.inf]]))[::-1]
        ax.plot([(neg >= t).mean() for t in thr], [(pos >= t).mean() for t in thr],
                label=f"{det} (AUC {roc_auc(pos, neg):.2f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set(xlabel="FPR", ylabel="TPR", title="ROC, no attack")
    ax.legend()
    _save(fig, out / "fig_roc.png")


def robustness_heatmap(summary: pd.DataFrame, out: Path, boundary: str = "auto") -> None:
    """Fig 4: TPR for detector x transformation."""
    s = summary[summary.boundary == boundary].pivot_table(index="attack", columns="detector", values="tpr")
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(1.6 * len(s.columns) + 3, 0.34 * len(s) + 1.5))
    im = ax.imshow(s.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(s.columns)), s.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(s.index)), s.index)
    for i in range(s.shape[0]):
        for j in range(s.shape[1]):
            if not np.isnan(s.values[i, j]):
                ax.text(j, i, f"{s.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if s.values[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=ax, label="TPR")
    ax.set_title(f"Detection rate under transformations ({boundary} boundaries)")
    _save(fig, out / f"fig4_robustness_heatmap_{boundary}.png")


def paraphrase_curve(df: pd.DataFrame, out: Path) -> None:
    """Fig 2: TPR and FPR by paraphrase level."""
    levels = ["none", "paraphrase:P1", "paraphrase:P2", "paraphrase:P3"]
    sub = df[(df.boundary == "auto") & df.attack.isin(levels)]
    if sub.empty or (sub.attack != "none").sum() == 0:
        return
    fig, ax = plt.subplots(figsize=(5, 3.8))
    for det in sorted(sub.detector.unique()):
        d = sub[sub.detector == det]
        tpr = [d[(d.attack == l) & d.watermarked].detected.mean() for l in levels]
        fpr = [d[(d.attack == l) & ~d.watermarked].detected.mean() for l in levels]
        line, = ax.plot(range(len(levels)), tpr, "o-", label=f"{det} TPR")
        ax.plot(range(len(levels)), fpr, "x--", color=line.get_color(), alpha=0.6, label=f"{det} FPR")
    ax.set_xticks(range(len(levels)), ["P0", "P1", "P2", "P3"])
    ax.set(ylim=(-0.05, 1.05), ylabel="rate", title="Paraphrase robustness")
    ax.legend(fontsize=7)
    _save(fig, out / "fig2_paraphrase_robustness.png")


def similarity_vs_score(df: pd.DataFrame, out: Path) -> None:
    """Fig 3: evaluation-encoder similarity against z-score for watermarked documents."""
    sub = df[(df.boundary == "auto") & df.watermarked & df.similarity.notna() & (df.attack != "none")]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for det in sorted(sub.detector.unique()):
        d = sub[sub.detector == det]
        ax.scatter(d.similarity, d.z_score, s=10, alpha=0.5, label=det)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="semantic similarity to original (eval encoder)", ylabel="z-score",
           title="Meaning preserved vs detection score")
    ax.legend()
    _save(fig, out / "fig3_similarity_vs_detection.png")


def overhead_bars(tables: Path, out: Path) -> None:
    path = tables / "generation_overhead.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    axes[0].bar(df.method, df.generation_seconds)
    axes[0].set(ylabel="seconds per document", title="Generation time (CPU)")
    if "attempts_per_accepted_sentence" in df:
        axes[1].bar(df.method, df.attempts_per_accepted_sentence.fillna(1.0))
        axes[1].set(ylabel="candidates per accepted sentence", title="Rejection-sampling cost")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    _save(fig, out / "fig5_generation_overhead.png")


def length_sensitivity(df: pd.DataFrame, out: Path) -> None:
    """Fig 7: detection against number of scored sentences or tokens."""
    sub = df[(df.boundary == "auto") & df.evaluated.notna()]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for det in sorted(sub.detector.unique()):
        d = sub[(sub.detector == det) & sub.watermarked]
        if det == "kgw" or d.empty:
            continue
        bins = pd.cut(d.evaluated, bins=[0, 3, 5, 7, 9, 12, 20, 1000])
        ax.plot(range(bins.nunique()), d.groupby(bins, observed=True).detected.mean().values, "o-", label=det)
    ax.set(xlabel="scored-transition bin (sentence count)", ylabel="detection rate", ylim=(-0.05, 1.05),
           title="Detection vs number of sentences")
    ax.legend()
    _save(fig, out / "fig7_length_sensitivity.png")


def make_all_plots(df: pd.DataFrame, summary: pd.DataFrame, tables: Path, out: Path) -> None:
    score_distributions(df, out)
    roc_curves(df, out)
    robustness_heatmap(summary, out, "auto")
    if (summary.boundary == "oracle").any():
        robustness_heatmap(summary, out, "oracle")
    paraphrase_curve(df, out)
    similarity_vs_score(df, out)
    overhead_bars(tables, out)
    length_sensitivity(df, out)
