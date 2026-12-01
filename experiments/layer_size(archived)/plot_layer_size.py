"""
Figure for the layer-size sweep: val accuracy of the MLP and the CNN for each head size.

    python3 experiments/layer_size/plot_layer_size.py

Reads mlp_results.csv and cnn_results.csv (next to this file, one row per head size,
mean / std over 3 seeds) and writes layer_size_results.png:
  left   val top-1 accuracy vs head size (n1-n2), the same head for both models
  right  the same points against the number of parameters (log scale)
Accuracy is over all 3,922 classes (the MLP table has no Chinese-only column).
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, MUTED = "#0b0b0b", "#52514e"
# same colors in every figure of the report: CNN / conv = blue, MLP / FC = orange
SERIES = [
    ("cnn_results.csv", "CNN", "CNN (3 conv blocks + head)", "#2a78d6", "o"),
    ("mlp_results.csv", "MLP", "MLP (head only)", "#eb6834", "s"),
]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [
        {
            "head": f"{r['n1']}-{r['n2']}",
            "params": float(r["params_M"]),
            "acc": float(r["val_acc_mean"]) * 100,
            "std": float(r["val_acc_std"]) * 100,
        }
        for r in sorted(rows, key=lambda r: int(r["n1"]))
    ]


def note(ax, x, y, text, offset):
    ax.annotate(text, (x, y), textcoords="offset points", xytext=offset, fontsize=7.5, color=INK)


def main():
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9))
    data = {name: read(HERE / name) for name, *_ in SERIES}
    heads = [r["head"] for r in data["mlp_results.csv"]]

    for name, short, label, color, marker in SERIES:
        rows = data[name]
        acc, std = [r["acc"] for r in rows], [r["std"] for r in rows]
        params = [r["params"] for r in rows]
        style = dict(marker=marker, ms=6, lw=1.5, color=color, ecolor=color, capsize=3)
        left.errorbar(range(len(rows)), acc, yerr=std, label=label, **style)
        right.errorbar(params, acc, yerr=std, label=label, **style)
        note(right, params[-1], acc[-1], short, (6, 6))  # direct label at the line end

    # the two points the text refers to: the best MLP and the smallest CNN
    best = max(data["mlp_results.csv"], key=lambda r: r["acc"])
    small = data["cnn_results.csv"][0]
    note(right, best["params"], best["acc"], f"best MLP {best['acc']:.1f}%", (6, -14))
    note(right, small["params"], small["acc"], f"smallest CNN {small['acc']:.1f}%", (6, -14))

    left.set_xticks(range(len(heads)))
    left.set_xticklabels(heads, fontsize=8)
    left.set_xlabel("head size n1-n2 (same for both models)", fontsize=9, color=INK)
    right.set_xscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20, 40]
    right.xaxis.set_major_locator(FixedLocator(ticks))
    right.xaxis.set_minor_locator(NullLocator())
    right.set_xticklabels([f"{t:g}" for t in ticks])
    right.set_xlim(0.4, 60)
    right.set_xlabel("parameters (millions, log scale)", fontsize=9, color=INK)
    for ax in (left, right):
        ax.set_ylabel("val top-1 accuracy (%)", fontsize=9, color=INK)
        ax.tick_params(labelsize=8, colors=MUTED)
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    left.legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle(
        "Layer-size sweep: val top-1 over all 3,922 classes, mean ± std over 3 seeds",
        fontsize=9,
        color=MUTED,
    )
    fig.tight_layout()
    out = HERE / "layer_size_results.png"
    fig.savefig(out, dpi=150)
    print(f">> saved {out}")


if __name__ == "__main__":
    main()
