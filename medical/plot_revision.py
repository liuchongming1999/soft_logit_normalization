"""Recreate the three diagnostic figures of the revised MedMNIST experiments."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, LogLocator, MaxNLocator, NullFormatter
import numpy as np

RECORDS = Path(__file__).resolve().parent / "records" / "revision"
GEOMETRY_DATASETS = {
    "pneumoniamnist": r"PneumoniaMNIST ($K=2$)",
    "bloodmnist": r"BloodMNIST ($K=8$)",
}
GEOMETRY_METHODS = {"ce": ("CE", "#266c9e"), "sln": ("SLN", "#c74b23"), "ln": ("LN", "#258a74")}
EPOCHS = np.arange(101)
SCORE_DATASETS = {"pneumoniamnist": "PneumoniaMNIST", "bloodmnist": "BloodMNIST", "pathmnist": "PathMNIST"}


def draw_trajectory_panel(ax, points, dataset, metric):
    ax.set(xlim=(-1, 101), xticks=[0, 25, 50, 75, 100], yscale="log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8 if metric == "cdnv" else 7))
    ax.yaxis.set_minor_formatter(NullFormatter())
    for method, (label, color) in GEOMETRY_METHODS.items():
        runs = np.array([[points[dataset, method, seed, epoch][metric] for epoch in EPOCHS] for seed in range(5)])
        assert np.isfinite(runs).all() and np.all(runs > 0)
        for run in runs:
            ax.plot(EPOCHS, run, color=color, alpha=0.21, linewidth=0.65)
        ax.plot(EPOCHS, runs.mean(axis=0), color=color, linewidth=1.35, label=label)
    for epoch in (50, 75):
        ax.axvline(epoch, color="#707070", linestyle=":", linewidth=0.65, zorder=0)
    ax.grid(visible=True, axis="y", linewidth=0.35, alpha=0.23)


def save_trajectories(out_dir):
    fields = ("cdnv", "separation", "within_class_variance")
    with (RECORDS / "training_logit_trajectories.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    points = {(r["dataset"], r["method"], int(r["seed"]), int(r["epoch"])):
              {key: float(r[key]) for key in fields} for r in rows}
    assert len(points) == len(rows) == 3030
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.75), sharex=True, layout="constrained")
    for ax, (dataset, title) in zip(axes, GEOMETRY_DATASETS.items()):
        ax.set(title=title, xlabel="Epoch")
        draw_trajectory_panel(ax, points, dataset, "cdnv")
    axes[0].set_ylim(axes[1].get_ylim())
    axes[0].set_ylabel(r"Empirical CDNV $\widehat V$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, handlelength=2.2)
    fig.savefig(out_dir / "Fig7_MedicalCDNV.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(6.65, 3.95), sharex=True, sharey="row", layout="constrained")
    for col, (dataset, title) in enumerate(GEOMETRY_DATASETS.items()):
        axes[0, col].set_title(title)
        axes[1, col].set_xlabel("Epoch")
        for row, metric in enumerate(("separation", "within_class_variance")):
            draw_trajectory_panel(axes[row, col], points, dataset, metric)
    axes[0, 0].set_ylabel("Class-mean distance")
    axes[1, 0].set_ylabel("Within-class variance")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, handlelength=2.2)
    fig.savefig(out_dir / "Fig15_MedicalLogitGeometry.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def spread_points(values, spacing):
    """Spread nearby points vertically without changing their scores."""
    offsets = np.zeros(len(values))
    placed = []
    slots = [0]
    for level in range(1, len(values)):
        slots.extend([level, -level])
    for index in np.argsort(values, kind="stable"):
        for slot in slots:
            if all(abs(values[index] - x) >= spacing or slot != y for x, y in placed):
                offsets[index] = slot
                placed.append((values[index], slot))
                break
    return offsets * min(0.17, 0.50 / max(1, np.max(np.abs(offsets))))


def save_seed_distributions(out_dir):
    metrics = ("test_acc", "test_auc")
    with (RECORDS / "selected_per_seed.csv").open(newline="") as stream:
        scores = {(r["dataset"], r["method"], int(r["seed"])): {k: float(r[k]) for k in metrics}
                  for r in csv.DictReader(stream)}
    assert len(scores) == 135
    colors, centers = ("#3b73a6", "#6977a1", "#177f72"), (2.5, 1.25, 0.0)
    ink = "#1d2b38"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.3, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
    })
    fig, axes = plt.subplots(3, 2, figsize=(4.67, 4.45))
    fig.subplots_adjust(left=0.115, right=0.957, bottom=0.052, top=0.852, wspace=0.25, hspace=0.63)
    for col, title in enumerate(("Test accuracy (%)", "Test AUC (%)")):
        bounds = axes[0, col].get_position()
        fig.text(bounds.x0 + bounds.width / 2, 0.954, title, ha="center", color=ink, size=8.7, weight="bold")
    for row, (dataset, title) in enumerate(SCORE_DATASETS.items()):
        bounds = axes[row, 0].get_position()
        fig.text(bounds.x0, bounds.y1 + 0.017, f"{title} (seeds 0–14)", color=ink, size=8, weight="bold")
        for col, ax in enumerate(axes[row]):
            series = [np.array([scores[dataset, method, seed][metrics[col]] for seed in range(15)])
                      for method in ("ce", "ln", "sln")]
            values = np.concatenate(series)
            pad = max(0.10 * (values.max() - values.min()), 0.001)
            lo, hi = values.min() - pad, values.max() + pad
            candidates = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
            ticks = [x for x in candidates if lo <= x <= hi]
            digits = next(d for d in range(7) if np.allclose(ticks, np.round(ticks, d), rtol=0, atol=1e-8))
            for data, color, center in zip(series, colors, centers):
                q1, median, q3 = np.quantile(data, (0.25, 0.5, 0.75))
                ax.add_patch(Rectangle((q1, center - 0.37), q3 - q1, 0.74,
                                       facecolor=color, alpha=0.15, edgecolor="none", zorder=1))
                ax.vlines(median, center - 0.37, center + 0.37, color=color, lw=0.8, alpha=0.75)
                offsets = spread_points(data, (hi-lo)*0.034)
                ax.scatter(data, center + offsets, s=9.6, color=color, edgecolors="white", linewidths=0.33, zorder=3)
            ax.set(xlim=(lo, hi), ylim=(-0.66, 3.16), xticks=ticks)
            ax.xaxis.set_major_formatter(FormatStrFormatter(f"%.{digits}f"))
            ax.set_yticks(centers, ("CE", "LN", "SLN") if col == 0 else ("", "", ""))
            ax.tick_params(axis="x", length=2.3, width=0.45, labelsize=7, pad=2)
            ax.tick_params(axis="y", length=0, labelsize=7.3, pad=2)
            ax.grid(axis="x", color="#dce4eb", lw=0.5)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#92a1ad")
            ax.spines["bottom"].set_linewidth(0.5)
    fig.savefig(out_dir / "Fig14_MedicalSeedDistributions.pdf",
                metadata={"Title": "MedMNIST test scores from training seeds 0–14"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RECORDS.parent.parent / "generated" / "revision")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_trajectories(args.output_dir)
    save_seed_distributions(args.output_dir)


if __name__ == "__main__":
    main()
