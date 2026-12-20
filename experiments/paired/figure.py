"""Redraw Figure 8 using the archived histories and adjusted contrasts."""

import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from pathlib import Path
from ..design import RESULTS
from ..replay import rows as read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    D = parser.parse_args().out
    D.mkdir(exist_ok=False, parents=True)
    history = read_csv(RESULTS / "paired" / "training.csv")

    def curve(m, s):
        v = [
            float(r["val_dice"])
            for r in history
            if r["val_dice"] and r["arm"] == m and int(r["seed"]) == s
        ]
        assert len(v) == 40
        return v

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 8.35,
            "axes.linewidth": 0.55,
            "ps.fonttype": 3,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": True,
            "savefig.facecolor": "white",
            "axes.titlepad": 3,
        }
    )

    def style(ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#98a6ab")
        ax.set_axisbelow(True)
        ax.tick_params(length=2.2, width=0.5, pad=2, color="#66757e")

    blue = "#204e72"
    teal = "#036b61"
    rust = "#a94c1d"
    muted = "#535e67"
    fig = plt.figure(figsize=(6.35, 3.50))
    fig.text(0.008, 0.949, "(a)   DeepCrack validation", weight="bold", fontsize=10.2)
    fig.legend(
        handles=[
            Line2D([0], [0], color=teal, lw=1.5, label="First"),
            Line2D([0], [0], color=muted, ls="--", lw=1.2, label="Control"),
            Line2D([0], [0], color="#c7e5df", lw=4.9, label="First model, min–max"),
        ],
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1.01, 1.019),
        ncols=3,
        columnspacing=1,
        handletextpad=0.4,
        handlelength=1.5,
    )
    data = []
    for arm, ctrl, ns, title in [
        ("joint", "broadcast", 5, "Joint vs. joint shared"),
        ("scale", "view", 3, "Scale vs. views only"),
        ("joint", "mixedview", 3, "Joint vs. mixed + views"),
    ]:
        seeds = (17, 29, 47, 71, 89)[:ns]
        data.append(
            (
                np.array([curve(arm, s) for s in seeds]),
                np.array([curve(ctrl, s) for s in seeds]),
                title,
            )
        )
    lo = 5 * np.floor(min(min(m.min(), n.min()) for m, n, _ in data) / 5)
    hi = 5 * np.ceil(max(max(m.max(), n.max()) for m, n, _ in data) / 5)
    x = np.arange(5, 201, 5)
    for j, (y, z, t) in enumerate(data):
        ax = fig.add_axes([0.077 + 0.316 * j, 0.612, 0.276, 0.22])
        style(ax)
        ax.grid(axis="y", color="#e2e9eb", lw=0.5)
        ax.fill_between(x, y.min(0), y.max(0), lw=0, color="#c7e5df")
        ax.plot(x, y.mean(0), color=teal, lw=1.15)
        ax.plot(x, z.mean(0), color=muted, lw=0.98, ls=(0, (3, 2)))
        ax.set_xlim(0, 200)
        ax.set_xticks([0, 50, 100, 150, 200])
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.set_title(t, fontweight="bold", fontsize=8.7, pad=3)
        if j == 0:
            ax.set_ylabel("Dice (%)", labelpad=1)
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Epoch", labelpad=0)
    fig.text(
        0.008, 0.431, "(b)   External Dice differences", weight="bold", fontsize=10.2
    )
    fig.text(
        0.996,
        0.431,
        "Paired estimates with adjusted 95% intervals",
        style="italic",
        ha="right",
        fontsize=8.5,
    )
    rows = read_csv(RESULTS / "paired" / "followup" / "effects.csv")
    fx = ["Dice", "views", "loss"]
    ext = [r for r in rows if r["cohort"] in ("edm", "trans")]
    mx = max(abs(float(v[s])) for v in ext for s in ("lower", "upper"))
    lim = max(4, np.ceil(mx / 2) * 2)
    for j, (c, title) in enumerate([("edm", "Edmonton"), ("trans", "CrackTrans")]):
        ax = fig.add_axes([0.248 + 0.39 * j, 0.137, 0.328, 0.206])
        style(ax)
        ax.axvline(0, color="#67757e", lw=0.8, ls="--")
        ax.grid(axis="x", color="#e0e5e5", lw=0.6)
        for i, (h, col) in enumerate(zip(fx, [blue, rust, teal])):
            v = next(r for r in ext if r["cohort"] == c and r["effect"] == h)
            point, l, u = [float(v[k]) for k in ["pp", "lower", "upper"]]
            ax.hlines(2 - i, l, u, color=col, linewidth=1.2)
            ax.vlines([l, u], 2 - i - 0.115, 2 - i + 0.115, color=col, linewidth=0.9)
            ax.plot(
                point,
                2 - i,
                "o",
                mec=col,
                mfc=col if l * u > 0 else "white",
                markersize=4.8,
            )
        ax.set_ylim(-0.5, 2.5)
        ax.set_xlim(-lim * 1.05, lim * 1.05)
        ax.set_yticks([2, 1, 0])
        ax.tick_params(axis="y", length=0)
        ax.set_yticklabels(
            ["Separate − shared", "Extra views alone", "Loss at fixed views"]
            if j == 0
            else ["", "", ""]
        )
        ax.set_title(title, weight="bold", fontsize=9, pad=3.6)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_xlabel("Dice difference (percentage points)", labelpad=1)
    for ext in ["svg", "png", "eps", "pdf"]:
        fig.savefig(D / ("Figure_08." + ext), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
