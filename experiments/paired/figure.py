"""Rebuild Figure 8 from the public validation histories and paired estimates."""

import argparse
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from pathlib import Path
from ..design import RESULTS, SEEDS


def rows(name):
    with (RESULTS / "paired" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#8b9ba1")
    ax.set_axisbelow(True)
    ax.tick_params(length=2.1, width=0.5, pad=2, color="#5f6d71")


def plot(a):
    training = rows("training.csv")

    def curves(m):
        groups = [
            [
                float(r["val_dice"])
                for r in training
                if r["arm"] == m and int(r["seed"]) == seed and r["val_dice"]
            ]
            for seed in SEEDS
        ]
        assert all(len(g) == 40 for g in groups)
        return np.array(groups)

    ink = "#163f5d"
    teal = "#096f66"
    rust = "#a95521"
    muted = "#858e92"
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 8.25,
            "axes.linewidth": 0.55,
            "ps.fonttype": 3,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": True,
            "savefig.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(6.34, 3.41))
    fig.text(0.006, 0.953, "(a)   DeepCrack validation", weight="bold", fontsize=10)
    fig.legend(
        handles=[
            Line2D([0], [0], color=muted, ls="--", lw=1.2, label="Original"),
            Line2D([0], [0], color=teal, lw=1.45, label="New fit"),
            Line2D([0], [0], color="#bfddd9", lw=4.5, label="Seed range"),
        ],
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1.01, 1.017),
        ncols=3,
        columnspacing=0.9,
        handletextpad=0.4,
        handlelength=1.6,
    )
    methods = ["mixed", "scale", "joint", "broadcast"]
    labels = ["Mixed cells", "Scale consistency", "Joint", "Joint, shared"]
    own = curves("own")
    ys = [curves(m) for m in methods]
    lo = 5 * np.floor(min(q.min() for q in [own] + ys) / 5)
    hi = 5 * np.ceil(max(q.max() for q in [own] + ys) / 5)
    x = np.arange(5, 201, 5)
    for j, (m, title) in enumerate(zip(methods, labels)):
        ax = fig.add_axes([0.081 + 0.234 * j, 0.604, 0.195, 0.233])
        style(ax)
        y = ys[j]
        ax.grid(axis="y", color="#e2e9eb", lw=0.5)
        ax.fill_between(x, y.min(0), y.max(0), lw=0, color="#cde6e2")
        ax.plot(x, own.mean(0), color="#747b82", lw=0.9, ls=(0, (3, 2)))
        ax.plot(x, y.mean(0), color=teal, lw=1.15)
        ax.set_xlim(0, 200)
        ax.set_xticks([0, 100, 200])
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.set_title(title, fontweight="bold", fontsize=8.5, pad=3)
        if j == 0:
            ax.set_ylabel("Dice (%)", labelpad=1)
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Epoch", labelpad=0)
    fig.text(
        0.006, 0.421, "(b)   External Dice differences", weight="bold", fontsize=10
    )
    fig.text(
        0.996,
        0.421,
        "Adjusted 95% intervals within each study",
        style="italic",
        ha="right",
        fontsize=8.5,
    )
    data = rows("effects.csv")
    effects = ["joint-own", "scale_effect", "joint-broadcast"]
    for j, (c, title, color) in enumerate(
        [("edm", "Edmonton", rust), ("trans", "CrackTrans", ink)]
    ):
        ax = fig.add_axes([0.247 + 0.394 * j, 0.133, 0.326, 0.19])
        style(ax)
        ax.axvline(0, color="#67757e", lw=0.8, ls="--")
        ax.grid(axis="x", color="#e0e5e5", lw=0.6)
        items = [
            next(r for r in data if r["cohort"] == c and r["effect"] == h)
            for h in effects
        ]
        for i, v in enumerate(items):
            point, l, u = [float(v[k]) for k in ["pp", "lower", "upper"]]
            ax.hlines(2 - i, l, u, color=color, linewidth=1.15)
            ax.vlines([l, u], 2 - i - 0.12, 2 - i + 0.12, color=color, linewidth=0.85)
            ax.plot(
                point,
                2 - i,
                "o",
                mec=color,
                mfc=color if l * u > 0 else "white",
                markersize=4.8,
            )
        ax.set_ylim(-0.5, 2.5)
        ax.set_yticks([2, 1, 0])
        ax.tick_params(axis="y", length=0)
        ax.set_yticklabels(
            ["Joint − original", "Scale effect", "Joint − joint (shared)"]
            if j == 0
            else ["", "", ""]
        )
        ax.set_title(title, weight="bold", fontsize=9, pad=2.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(x=0.09)
        ax.set_xlabel("Dice difference (percentage points)", labelpad=1)
    for ext in ["svg", "png", "eps", "pdf"]:
        fig.savefig(a / ("Figure_08." + ext), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    plot(args.out)
