#!/usr/bin/env python3
"""Plot source-backed train and development loss for frozen ensemble members."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


MEMBERS = ["original_final", "new_rank4", "new_rank2", "old_rank4_1to50"]
DISPLAY = {
    "original_final": "Original R4 · train 1:10",
    "new_rank4": "Mixed-NC R4 · train 1:100",
    "new_rank2": "Mixed-NC R2 · train 1:100",
    "old_rank4_1to50": "Random R4 · train 1:50",
}
COLORS = {
    "original_final": "#0072B2",
    "new_rank4": "#D55E00",
    "new_rank2": "#009E73",
    "old_rank4_1to50": "#7A4EAB",
}
MARKERS = {"original_final": "o", "new_rank4": "s", "new_rank2": "^", "old_rank4_1to50": "D"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--best-model-dir", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.best_model_dir.resolve()
    history_path = root / "results/training_histories/ensemble_training_history.csv"
    frame = pd.read_csv(history_path)
    if set(frame.member) != set(MEMBERS):
        raise AssertionError("Training-history members do not match the frozen ensemble")

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.75))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.25, top=0.73, wspace=0.28)

    for member in MEMBERS:
        rows = frame[frame.member == member].sort_values("epoch")
        axes[0].plot(
            rows.epoch,
            rows.train_loss,
            color=COLORS[member],
            marker=MARKERS[member],
            linewidth=1.9,
            markersize=5,
            label=DISPLAY[member],
        )
        if rows.dev_loss.notna().any():
            axes[1].plot(
                rows.epoch,
                rows.dev_loss,
                color=COLORS[member],
                marker=MARKERS[member],
                linewidth=1.9,
                markersize=5,
                label=DISPLAY[member],
            )

    axes[0].set(xlabel="Epoch", ylabel="Training BCE loss", title="A  Training loss")
    axes[1].set(xlabel="Epoch", ylabel="Development BCE loss", title="B  Validation loss")
    axes[1].text(
        0.97,
        0.06,
        "Original R4 validation loss\nwas not logged",
        transform=axes[1].transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#4B5563",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 2},
    )
    for ax in axes:
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        ax.grid(color="#E5E7EB", linewidth=0.7)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.suptitle("Loss trajectories for the frozen LAMAR ensemble members", fontsize=12, fontweight="bold")
    fig.text(
        0.5,
        0.07,
        "Members used different negative-sampling ratios; curves audit convergence and overfitting, not controlled performance differences.",
        ha="center",
        fontsize=8,
        color="#4B5563",
    )

    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    stem = out / "ensemble_loss_curves"
    png_path = stem.with_suffix(".png")
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    with Image.open(png_path) as raster:
        raster.convert("RGB").save(png_path, dpi=(300, 300), optimize=True)
    svg = stem.with_suffix(".svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")

    stem.with_suffix(".alt.txt").write_text(
        "Two-panel loss figure for the four frozen LAMAR ensemble members. All four training-loss curves decrease over their recorded epochs. "
        "Validation loss is shown for the mixed-NC Rank-4, mixed-NC Rank-2, and random Rank-4 1:50 members; the original Rank-4 validation loss was not logged and is explicitly omitted. "
        "The validation-loss curves reach their minima before rising, consistent with later-epoch overfitting in those runs.\n"
    )
    provenance = {
        "source": "../results/training_histories/ensemble_training_history.csv",
        "source_sha256": sha256(history_path),
        "source_manifest": "../results/training_histories/source_manifest.json",
        "transformations": ["none", "no smoothing", "missing validation loss retained as missing"],
        "uncertainty": "not shown; seed 42 training trajectories",
        "python": platform.python_version(),
        "matplotlib": mpl.__version__,
        "pandas": pd.__version__,
        "pillow": Image.__version__,
    }
    stem.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
