"""plot_results.py: draws results/bandwidth_t4.png from results/bench_t4.csv (written by bench_all.py)."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = [  # fixed colour per kernel, in categorical order
    ("cuda_1pass", "CUDA 1-pass (registers)", "#257de0"),
    ("triton", "Triton", "#f47230"),
    ("torch", "torch.softmax", "#00b894"),
    ("cuda_online", "CUDA online", "#f2a600"),
    ("cuda_3pass", "CUDA 3-pass", "#ee7fac"),
]


def main() -> None:
    data = {}
    with open(os.path.join(HERE, "results", "bench_t4.csv")) as f:
        for r in csv.DictReader(f):
            data.setdefault(r["kernel"], []).append((int(r["cols"]), float(r["median_gbps"])))
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    for key, label, colour in SERIES:
        pts = sorted(data[key])
        ax.plot([c for c, _ in pts], [g for _, g in pts], color=colour, lw=2, marker="o", ms=5,
                mec="white", mew=1.5, label=label, zorder=3)
    cols = sorted({c for pts in data.values() for c, _ in pts})
    ax.axhline(320, color=ink2, lw=1, ls="--", zorder=1)
    ax.text(cols[0], 324, "T4 peak 320 GB/s", color=ink2, fontsize=9, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks(cols)
    ax.set_xticklabels([f"{c:,}" for c in cols], color=ink2, fontsize=9)
    ax.tick_params(axis="y", colors=ink2, labelsize=9)
    ax.tick_params(length=0)
    ax.set_ylim(0, 345)
    ax.set_xlabel("Columns per row (4,096 rows, float32)", color=ink2, fontsize=10)
    ax.set_ylabel("Effective bandwidth, GB/s (median of 5 runs)", color=ink2, fontsize=10)
    ax.grid(axis="y", color=grid, lw=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Row softmax on a Tesla T4, same timer for every kernel, L2 cleared",
                 color=ink, fontsize=12, loc="left", pad=12)
    ax.legend(frameon=False, fontsize=9, labelcolor=ink, loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results", "bandwidth_t4.png"), facecolor="white")


if __name__ == "__main__":
    main()
