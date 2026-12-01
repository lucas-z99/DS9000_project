"""
Summarize the augmentation / ResNet experiment: one table, one figure.

    python3 experiments/aug_resnet/summarize_aug_resnet.py

Compares three versions of the 4-block CNN with the 512-256 head (b4k0):
  plain    no augmentation, plain conv blocks   (reused from experiments/depth/runs)
  aug      + small augmentation on half of the train images (rotation, whole-pixel shift)
  res      ResNet-style blocks, no augmentation

Writes (next to this file)
  aug_resnet_results.csv   one row per version, mean / std over seeds, and the paired
                           difference to plain (same seed, so the same start weights)
  aug_resnet_results.png   val top-1, val top-5 and train - val gap, mean +- std and each seed

Each best.pt is evaluated once in eval mode (on val, and on the first 20 train writers
for train accuracy). Uses the same code as the depth summary; cached in runs/eval_cache.pt.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/depth"))

from summarize_depth import evaluate_runs, mean_std, run_info  # noqa: E402

HEAD = (512, 256)
# (key, label, color). Same colors in every figure of the report: CNN = blue (orange is
# taken by MLP / FC), augmentation = aqua, ResNet = yellow. This trio passes the
# color-blind checks; aqua and yellow are light on white, so every point is labeled too.
VARIANTS = [
    ("plain", "plain CNN", "#2a78d6"),
    ("aug", "+ augmentation", "#1baf7a"),
    ("res", "ResNet blocks", "#eda100"),
]


def variant(r):
    if r["residual"]:
        return "res"
    if r["augment"]:
        return "aug"
    return "plain"


def collect(runs_dir, plain_dir):
    """finished b4k0 runs of this experiment + the plain b4k0 runs of the depth experiment"""
    found, unfinished = [], []
    for folder in (runs_dir, plain_dir):
        for d in sorted(Path(folder).glob("cnn_48_*_b4k0*_512-256_s*")):
            if not d.is_dir():
                continue
            info = run_info(d, folder.name)
            if info is None:
                unfinished.append(d.name)
            elif (info["model_type"], info["head"], info["class_set"]) == ("cnn", HEAD, None) and (
                info["n_blocks"],
                info["n_front_fc"],
            ) == (4, 0):
                found.append(info)
    return found, unfinished


def build_rows(runs):
    groups = {}
    for r in runs:
        r["val_acc_all"] = r["correct"].sum().item() / r["appear"].sum().item()
        groups.setdefault(variant(r), []).append(r)
    plain = {r["seed"]: r for r in groups.get("plain", [])}

    rows = []
    for key, label, _ in VARIANTS:
        runs_v = sorted(groups.get(key, []), key=lambda r: r["seed"] or 0)
        if not runs_v:
            continue
        row = {
            "variant": key,
            "label": label,
            "params_M": round(runs_v[0]["params"] / 1e6, 2),
            "seeds": " ".join(str(r["seed"]) for r in runs_v),
            "runs": runs_v,
        }
        for k in (
            "val_acc_all",
            "val_top5",
            "val_acc_cn",
            "val_loss",
            "train_acc",
            "best_epoch",
            "stop_epoch",
            "minutes",
        ):
            row[f"{k}_mean"], row[f"{k}_std"] = mean_std([r.get(k) for r in runs_v])
        gaps = [r["train_acc"] - r["val_acc_all"] for r in runs_v]
        row["gap_mean"], row["gap_std"] = mean_std(gaps)
        if key != "plain":  # same seed = same start weights, so compare seed by seed
            diffs = [
                r["val_acc_all"] - plain[r["seed"]]["val_acc_all"]
                for r in runs_v
                if r["seed"] in plain
            ]
            row["diff_top1_mean"], row["diff_top1_std"] = mean_std(diffs)
            diffs5 = [
                r["val_top5"] - plain[r["seed"]]["val_top5"] for r in runs_v if r["seed"] in plain
            ]
            row["diff_top5_mean"], row["diff_top5_std"] = mean_std(diffs5)
            row["paired_seeds"] = len(diffs)
        rows.append(row)
    return rows


COLUMNS = [
    "variant",
    "params_M",
    "seeds",
    "val_acc_all_mean",
    "val_acc_all_std",
    "diff_top1_mean",
    "diff_top1_std",
    "val_top5_mean",
    "val_top5_std",
    "diff_top5_mean",
    "diff_top5_std",
    "val_acc_cn_mean",
    "val_acc_cn_std",
    "val_loss_mean",
    "val_loss_std",
    "train_acc_mean",
    "gap_mean",
    "gap_std",
    "best_epoch_mean",
    "stop_epoch_mean",
    "minutes_mean",
]


def write_table(rows, path):
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.4f}" if abs(v) < 10 else f"{v:.0f}"
        return "" if v is None else v

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow([fmt(row.get(c)) for c in COLUMNS])

    print(
        f"\n{'variant':16s} {'params':>7s} {'seeds':>5s} {'top-1 (all)':>14s} {'vs plain':>14s} "
        f"{'top-5':>14s} {'train-val':>9s} {'epochs':>6s} {'min':>5s}"
    )
    for r in rows:
        diff = ""
        if r.get("diff_top1_mean") is not None:
            diff = f"{r['diff_top1_mean'] * 100:+.2f} ± {r['diff_top1_std'] * 100:.2f}"
        print(
            f"{r['label']:16s} {r['params_M']:6.2f}M {len(r['runs']):5d} "
            f"{r['val_acc_all_mean'] * 100:7.2f} ± {r['val_acc_all_std'] * 100:4.2f} {diff:>14s} "
            f"{r['val_top5_mean'] * 100:7.2f} ± {r['val_top5_std'] * 100:4.2f} "
            f"{r['gap_mean'] * 100:9.1f} {r['best_epoch_mean']:6.0f} {r['minutes_mean']:5.0f}"
        )
    print(f">> saved {path}")


def plot(rows, path):
    """dot plot (accuracies sit near 88%, so no bars from zero): mean +- std, and each seed"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    colors = {k: c for k, _, c in VARIANTS}
    panels = [
        ("val_acc_all", "val top-1 accuracy (%)", lambda r: r["val_acc_all"]),
        ("val_top5", "val top-5 accuracy (%)", lambda r: r["val_top5"]),
        ("gap", "train - val accuracy (points)", lambda r: r["train_acc"] - r["val_acc_all"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, (key, title, per_run) in zip(axes, panels):
        for i, row in enumerate(rows):
            c = colors[row["variant"]]
            seeds = [per_run(r) * 100 for r in row["runs"]]
            ax.scatter(
                [i + 0.18] * len(seeds), seeds, s=14, color=c, alpha=0.45, linewidths=0, zorder=2
            )
            mean, std = row[f"{key}_mean"] * 100, row[f"{key}_std"] * 100
            ax.errorbar(
                i,
                mean,
                yerr=std,
                fmt="o",
                ms=8,
                color=c,
                ecolor=c,
                elinewidth=2,
                capsize=4,
                zorder=3,
            )
            ax.annotate(
                f"{mean:.2f}",
                (i, mean),
                textcoords="offset points",
                xytext=(-10, 0),
                ha="right",
                va="center",
                fontsize=8,
                color=ink,
            )
        ax.set_xticks(range(len(rows)))
        short = {"plain": "plain CNN", "aug": "+ augmentation", "res": "ResNet"}
        ax.set_xticklabels([short[r["variant"]] for r in rows], fontsize=8, color=ink)
        ax.set_xlim(-0.7, len(rows) - 0.4)
        ax.set_title(title, fontsize=9, color=ink)
        ax.tick_params(axis="y", labelsize=8, colors=muted)
        ax.grid(axis="y", alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(
        "4 conv blocks, 512-256 head: mean ± std over seeds (small dots = single seeds)",
        fontsize=9,
        color=muted,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f">> saved {path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", default=HERE / "runs", type=Path, help="runs of this experiment")
    parser.add_argument(
        "--plain",
        default=ROOT / "experiments/depth/runs",
        type=Path,
        help="where the plain b4k0 runs are",
    )
    parser.add_argument("--out", default=HERE, type=Path, help="folder for the csv / png outputs")
    args = parser.parse_args()
    runs_dir, plain_dir, out_dir = args.runs.resolve(), args.plain.resolve(), args.out.resolve()
    os.chdir(ROOT)  # data paths are relative to the project root

    runs, unfinished = collect(runs_dir, plain_dir)
    if unfinished:
        print(f">> not finished (left out): {', '.join(unfinished)}")
    if not runs:
        print(">> no finished runs yet. Start the sweep:")
        print("   bash experiments/aug_resnet/sweep_aug_resnet.sh")
        return
    evaluate_runs(runs, runs_dir / "eval_cache.pt")

    rows = build_rows(runs)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_table(rows, out_dir / "aug_resnet_results.csv")
    plot(rows, out_dir / "aug_resnet_results.png")


if __name__ == "__main__":
    main()
