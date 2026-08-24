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
    green = "#009E73"
    gray = "#6B7280"

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.35))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.22, top=0.75, wspace=0.30)
    ax = axes[0]
    ax.plot(recall, precision, color=blue, linewidth=2.2, label=f"Ensemble (AP = {average_precision:.3f})")
    ax.axhline(prevalence, color=gray, linewidth=1.2, linestyle=(0, (4, 3)), label=f"Prevalence = {prevalence:.3f}")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision", title="A  Precision–recall curve")
    ax.grid(axis="both", color="#E5E7EB", linewidth=0.7)
    ax.legend(frameon=False, loc="upper right", fontsize=8)

    ax = axes[1]
    recall_at_k = hits / labels.sum()
    ax.plot(ks, p_at_k, color=blue, marker="o", linewidth=2.0, label="Precision at K")
    ax.plot(ks, recall_at_k, color=green, marker="s", linewidth=2.0, linestyle="--", label="Recall at K")
    ax.scatter([161], [p_at_k[3]], s=60, facecolor=orange, edgecolor="#8A3D00", zorder=4)
    ax.annotate("82/161", xy=(161, p_at_k[3]), xytext=(18, 12), textcoords="offset points", color="#8A3D00", fontweight="bold", arrowprops={"arrowstyle": "-", "color": "#8A3D00", "lw": 0.8})
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set(xlabel="Screening budget K (log scale)", ylabel="Fraction", ylim=(0, 1.04), title="B  Yield changes with candidate budget")
    ax.grid(axis="both", color="#E5E7EB", linewidth=0.7)
    ax.legend(frameon=False, loc="upper right", fontsize=8)

    ax = axes[2]
    ranks = np.arange(1, len(labels) + 1)
    cumulative_hits = np.cumsum(labels)
    ideal_hits = np.minimum(ranks, labels.sum())
    ax.plot(ranks, ideal_hits, color=gray, linewidth=1.2, linestyle=(0, (4, 3)), label="Ideal ordering")
    ax.plot(ranks, cumulative_hits, color=blue, linewidth=2.2, label="LAMAR ensemble")
    ax.scatter([161], [cumulative_hits[160]], s=60, facecolor=orange, edgecolor="#8A3D00", zorder=4)
    ax.annotate("82 recovered", xy=(161, cumulative_hits[160]), xytext=(16, -24), textcoords="offset points", color="#8A3D00", fontweight="bold", arrowprops={"arrowstyle": "-", "color": "#8A3D00", "lw": 0.8})
    ax.set_xscale("log")
    ax.set(xlim=(1, len(labels)), ylim=(0, labels.sum() * 1.04), xlabel="Candidates screened (log scale)", ylabel="Cumulative positives recovered", title="C  Candidate recovery curve")
    ax.grid(axis="both", color="#E5E7EB", linewidth=0.7)
    ax.legend(frameon=False, loc="lower right", fontsize=8)

    fig.suptitle("Four-model LAMAR rank ensemble on a retrospective 1:100 evaluation", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.055, "161 computational positives and 16,100 strict computational negatives; descriptive fixed-set results.", ha="center", fontsize=8, color="#4B5563")

    stem = args.output_dir / "best_ensemble_performance"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    svg_path = stem.with_suffix(".svg")
    fig.savefig(svg_path, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n")

    try:
        source_display = str(Path("..") / args.predictions.resolve().relative_to(args.output_dir.parent.resolve()))
    except ValueError:
        source_display = str(args.predictions)

    provenance = {
        "source": source_display,
        "source_sha256": sha256(args.predictions),
        "rows": len(frame),
        "positives": int(labels.sum()),
        "negatives": int((labels == 0).sum()),
        "transformations": ["sort by frozen ensemble_rank", "sklearn precision_recall_curve", "descriptive top-K counts", "cumulative sum of fixed labels by ensemble rank"],
        "uncertainty": "not shown; one fixed retrospective evaluation set",
        "python": platform.python_version(),
        "matplotlib": mpl.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    (args.output_dir / "best_ensemble_performance.provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (args.output_dir / "best_ensemble_performance.alt.txt").write_text(
        "Three-panel performance figure for the four-model LAMAR ensemble on 161 computational positives and 16,100 strict computational negatives. "
        f"The precision-recall curve has average precision {average_precision:.3f}. Precision and recall are shown across five screening budgets. "
        "At a budget of 161 candidates, the ensemble recovered 82 positives, giving precision and recall of 0.509. A cumulative recovery curve shows how positives entered the ranked shortlist.\n"
    )


if __name__ == "__main__":
    main()
