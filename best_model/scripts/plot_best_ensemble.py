#!/usr/bin/env python3
"""Create the public figure for the frozen four-model ensemble result."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, precision_recall_curve


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(args.predictions, sep="\t")
    required = {"label", "ensemble_score", "ensemble_rank"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(frame.columns))}")
    if len(frame) != 16_261 or int(frame.label.sum()) != 161:
        raise AssertionError("Unexpected fixed evaluation counts")

    frame = frame.sort_values("ensemble_rank", kind="mergesort")
    labels = frame.label.to_numpy(dtype=int)
    scores = frame.ensemble_score.to_numpy(dtype=float)
    precision, recall, _ = precision_recall_curve(labels, scores)
    average_precision = float(average_precision_score(labels, scores))
    prevalence = float(labels.mean())

    curve = pd.DataFrame({"recall": recall, "precision": precision})
    curve.to_csv(args.output_dir.parent / "results" / "precision_recall_curve.csv", index=False)

    ks = np.array([10, 50, 100, 161, 500])
    hits = np.array([int(labels[:k].sum()) for k in ks])
    p_at_k = hits / ks
    topk = pd.DataFrame({"k": ks, "hits": hits, "precision_at_k": p_at_k, "recall_at_k": hits / labels.sum()})
    topk.to_csv(args.output_dir.parent / "results" / "topk_metrics.csv", index=False)

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    blue = "#0072B2"
    orange = "#D55E00"
    gray = "#6B7280"

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.20, top=0.76, wspace=0.26)
    ax = axes[0]
    ax.plot(recall, precision, color=blue, linewidth=2.2, label=f"Ensemble (AP = {average_precision:.3f})")
    ax.axhline(prevalence, color=gray, linewidth=1.2, linestyle=(0, (4, 3)), label=f"Prevalence = {prevalence:.3f}")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision", title="A  Precision–recall curve")
    ax.grid(axis="both", color="#E5E7EB", linewidth=0.7)
    ax.legend(frameon=False, loc="upper right", fontsize=8)

    ax = axes[1]
    positions = np.arange(len(ks))
    colors = [blue, blue, blue, orange, blue]
    edges = ["#004E7A", "#004E7A", "#004E7A", "#8A3D00", "#004E7A"]
    bars = ax.bar(positions, p_at_k, width=0.68, color=colors, edgecolor=edges, linewidth=0.7)
    ax.axhline(prevalence, color=gray, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.set_xticks(positions)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set(xlabel="Number of top-ranked candidates (K)", ylabel="Precision at K", ylim=(0, 1.04), title="B  Precision under fixed screening budgets")
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
    for index, (bar, hit, k, value) in enumerate(zip(bars, hits, ks, p_at_k)):
        label = f"{hit}/{k}"
        color = "#111827"
        weight = "normal"
        if index == 3:
            label = f"{hit}/{k}\n{value:.1%}"
            color = "#8A3D00"
            weight = "bold"
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.025, label, ha="center", va="bottom", fontsize=8, color=color, fontweight=weight)

    fig.suptitle("Four-model LAMAR rank ensemble on a retrospective 1:100 evaluation", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.055, "161 computational positives and 16,100 strict computational negatives; descriptive fixed-set results.", ha="center", fontsize=8, color="#4B5563")

    stem = args.output_dir / "best_ensemble_performance"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)

    provenance = {
        "source": str(args.predictions),
        "source_sha256": sha256(args.predictions),
        "rows": len(frame),
        "positives": int(labels.sum()),
        "negatives": int((labels == 0).sum()),
        "transformations": ["sort by frozen ensemble_rank", "sklearn precision_recall_curve", "descriptive top-K counts"],
        "uncertainty": "not shown; one fixed retrospective evaluation set",
        "python": platform.python_version(),
        "matplotlib": mpl.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    (args.output_dir / "best_ensemble_performance.provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (args.output_dir / "best_ensemble_performance.alt.txt").write_text(
        "Two-panel performance figure for the four-model LAMAR ensemble on 161 computational positives and 16,100 strict computational negatives. "
        f"The precision-recall curve has average precision {average_precision:.3f}. Precision at K is 0.90 at 10, 0.84 at 50, 0.66 at 100, "
        "0.509 at 161, and 0.228 at 500.\n"
    )


if __name__ == "__main__":
    main()
