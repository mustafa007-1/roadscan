"""Matplotlib charts for the app, reports and evaluation."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from roadscan.classes import CLASS_CODES, CLASS_NAMES, SEVERITY_HEX, Severity  # noqa: E402

CLASS_COLORS = ["#2E6DB4", "#6C4AB6", "#1B998B", "#D7263D"]


def class_distribution(counts: dict[str, int], title: str = "Unique defects by class"):
    fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=120)
    values = [counts.get(c, 0) for c in CLASS_CODES]
    bars = ax.bar([f"{c}\n{CLASS_NAMES[c]}" for c in CLASS_CODES], values, color=CLASS_COLORS)
    ax.bar_label(bars)
    ax.set_title(title)
    ax.set_ylabel("count")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def severity_distribution(counts: dict[str, int], title: str = "Severity of confirmed defects"):
    order = [Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.UNMEASURED]
    fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=120)
    bars = ax.bar([s.value for s in order], [counts.get(s.value, 0) for s in order], color=[SEVERITY_HEX[s] for s in order])
    ax.bar_label(bars)
    ax.set_title(title)
    ax.set_ylabel("count")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def instances_per_split(instances: dict[str, dict[str, int]], title: str = "Instances per class"):
    splits = list(instances)
    x = np.arange(len(CLASS_CODES))
    width = 0.8 / max(1, len(splits))
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=120)
    for i, split in enumerate(splits):
        bars = ax.bar(x + i * width, [instances[split].get(c, 0) for c in CLASS_CODES], width, label=split)
        ax.bar_label(bars, fontsize=7)
    ax.set_xticks(x + width * (len(splits) - 1) / 2, [f"{c}\n{CLASS_NAMES[c]}" for c in CLASS_CODES])
    ax.set_title(title)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def confusion_matrix_plot(matrix: np.ndarray, labels: list[str], title: str, xlabel: str = "predicted", ylabel: str = "reference"):
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=120)
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def metric_comparison(rows: list[dict], metrics: list[str], title: str = "Model comparison"):
    """Grouped bars: one group per metric, one bar per model (``rows`` have a 'model' key)."""
    x = np.arange(len(metrics))
    width = 0.8 / max(1, len(rows))
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=120)
    for i, row in enumerate(rows):
        vals = [row.get(m) if row.get(m) is not None else 0 for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=row["model"])
        ax.bar_label(bars, fmt="%.3f", fontsize=7)
    ax.set_xticks(x + width * (len(rows) - 1) / 2, metrics)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def save(fig, path) -> None:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
