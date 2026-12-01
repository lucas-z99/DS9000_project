"""
Summarize the 35-layer experiment: one table, one figure.

    python3 experiments/resnet34/summarize_resnet34.py

Three networks with the ResNet-34 body (3-4-6-3 ResBlocks of two conv3x3 each, 32 conv
layers, channels 32/64/128/256, a maxpool after each stage) and the shared 512-256 head:
  noskip     the same blocks without shortcuts (a plain 35-layer network)
  res        with shortcuts
  res_aug    with shortcuts + the small augmentation (--augment)
1 seed each (about 5 to 9 h per run).

Writes (next to this file)
  resnet34_results.csv   one row per run, plus the 7- and 11-layer reference rows
                         (mean over 3 seeds) from experiments/aug_resnet/aug_resnet_results.csv
  resnet34_results.png   left: training loss per epoch, middle: val top-1 per epoch
                         (from the TensorBoard logs), right: val top-1 of every model

Each best.pt is evaluated once in eval mode (on val, and on the first 20 train writers for
train accuracy), with the depth summary's code; cached in runs/eval_cache.pt.
"""

import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/depth"))

from summarize_depth import evaluate_runs, run_info  # noqa: E402

STEPS_PER_EPOCH = 841  # 860,551 train samples / batch 1024, rounded up
# (key, label, color): no skip = orange (like the FC / MLP side of earlier figures),
# ResNet = yellow (as in the aug_resnet figure), ResNet + augmentation = aqua.
VARIANTS = [
    ("noskip", "35 layers, no skip", "#e8590c"),
    ("res", "35 layers, ResNet", "#eda100"),
    ("res_aug", "35 layers, ResNet + aug", "#1baf7a"),
]
# reference rows from the aug_resnet experiment (4 conv blocks, 3 seeds)
REFERENCES = [
    ("plain", "7 layers, plain CNN", 7),
    ("aug", "7 layers, plain CNN + aug", 7),
    ("res", "11 layers, ResNet", 11),
]


def variant(cfg):
    if not cfg.get("skip", True):
        return "noskip"
    return "res_aug" if cfg.get("augment") else "res"


def collect(runs_dir):
    found, unfinished = [], []
    for d in sorted(runs_dir.glob("cnn_48_*_b4k0_*3463*_s*")):
        info = run_info(d, runs_dir.name)
        if info is None:
            unfinished.append(d.name)
            continue
        cfg = json.loads((d / "config_preview.json").read_text(encoding="utf-8"))
        info["variant"] = variant(cfg)
        found.append(info)
    return found, unfinished


def curves(run_dir):
    """(train loss per epoch, mean of the logged steps), (val acc points) from TensorBoard"""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    per_epoch = {}
    for e in ea.Scalars("loss/train"):
        per_epoch.setdefault(e.step // STEPS_PER_EPOCH, []).append(e.value)
    train = sorted((ep + 1, sum(v) / len(v)) for ep, v in per_epoch.items())
    val = [(e.step / STEPS_PER_EPOCH, e.value) for e in ea.Scalars("acc/val")]
    return train, val


COLUMNS = [
    "model",
    "layers",
    "seeds",
    "params_M",
    "val_top1",
    "val_top1_std",
    "val_top5",
    "val_loss",
    "train_acc",
    "train_val_gap",
    "best_epoch",
    "stop_epoch",
    "minutes",
]


def write_table(runs, path):
    rows = []
    ref_csv = ROOT / "experiments/aug_resnet/aug_resnet_results.csv"
    if ref_csv.is_file():
        ref = {r["variant"]: r for r in csv.DictReader(open(ref_csv, encoding="utf-8"))}
        for key, label, layers in REFERENCES:
            if key in ref:
                r = ref[key]
                rows.append(
                    {
                        "model": label,
                        "layers": layers,
                        "seeds": r["seeds"],
                        "params_M": float(r["params_M"]),
                        "val_top1": float(r["val_acc_all_mean"]),
                        "val_top1_std": float(r["val_acc_all_std"]),
                        "val_top5": float(r["val_top5_mean"]),
                        "val_loss": float(r["val_loss_mean"]),
                        "train_acc": float(r["train_acc_mean"]),
                        "train_val_gap": float(r["gap_mean"]),
                        "best_epoch": float(r["best_epoch_mean"]),
                        "stop_epoch": float(r["stop_epoch_mean"]),
                        "minutes": float(r["minutes_mean"]),
                    }
                )
    labels = {k: label for k, label, _ in VARIANTS}
    for key, _, _ in VARIANTS:
        for r in runs:
            if r["variant"] != key:
                continue
            top1 = r["correct"].sum().item() / r["appear"].sum().item()
            rows.append(
                {
                    "model": labels[key],
                    "layers": 35,
                    "seeds": str(r["seed"]),
                    "params_M": r["params"] / 1e6,
                    "val_top1": top1,
                    "val_top1_std": None,
                    "val_top5": r["val_top5"],
                    "val_loss": r["val_loss"],
                    "train_acc": r["train_acc"],
                    "train_val_gap": r["train_acc"] - top1,
                    "best_epoch": r["best_epoch"],
                    "stop_epoch": r["stop_epoch"],
                    "minutes": r["minutes"],
                }
            )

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
        f"\n{'model':28s} {'seeds':>6s} {'params':>7s} {'top-1':>14s} {'top-5':>6s} "
        f"{'loss':>6s} {'gap':>5s} {'best ep':>7s} {'hours':>5s}"
    )
    for r in rows:
        std = f" ± {r['val_top1_std'] * 100:.2f}" if r["val_top1_std"] is not None else ""
        print(
            f"{r['model']:28s} {r['seeds']:>6s} {r['params_M']:6.2f}M "
            f"{r['val_top1'] * 100:6.2f}{std:8s} {r['val_top5'] * 100:6.2f} "
            f"{r['val_loss']:6.3f} {r['train_val_gap'] * 100:5.1f} {r['best_epoch']:7.0f} "
            f"{r['minutes'] / 60:5.1f}"
        )
    print(f">> saved {path}")
    return rows


def plot(runs, rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for key, label, color in VARIANTS:
        for r in (r for r in runs if r["variant"] == key):
            train, val = curves(r["dir"])
            axes[0].plot(*zip(*train), color=color, lw=1.8, label=label)
            axes[1].plot(*zip(*[(x, y * 100) for x, y in val]), color=color, lw=1.4, label=label)
            axes[1].scatter(
                r["best_epoch"], r["val_acc"] * 100, color=color, s=30, zorder=3, edgecolor="white"
            )
    axes[0].set_title("training loss per epoch (log scale)", fontsize=9)
    axes[0].set_xlabel("epoch", fontsize=8)
    axes[0].set_yscale("log")
    axes[1].set_title("val top-1 accuracy (%), dot = kept checkpoint", fontsize=9)
    axes[1].set_xlabel("epoch", fontsize=8)
    axes[1].set_ylim(80, 95)
    axes[0].legend(fontsize=8, frameon=False)

    ax = axes[2]
    colors = {label: c for _, label, c in VARIANTS}
    ref_colors = {
        "7 layers, plain CNN": "#2a78d6",
        "7 layers, plain CNN + aug": "#7fb8e6",
        "11 layers, ResNet": "#c9a23a",
    }
    for i, row in enumerate(rows):
        c = colors.get(row["model"], ref_colors.get(row["model"], muted))
        y = row["val_top1"] * 100
        err = row["val_top1_std"] * 100 if row["val_top1_std"] is not None else 0
        ax.barh(i, y - 85, left=85, color=c, height=0.6, xerr=err or None, ecolor=ink, capsize=3)
        ax.text(y + err + 0.15, i, f"{y:.2f}", va="center", fontsize=8, color=ink)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(
        [f"{r['model']} ({'1 seed' if r['val_top1_std'] is None else '3 seeds'})" for r in rows],
        fontsize=8,
    )
    ax.invert_yaxis()
    ax.set_xlim(85, 96)
    ax.set_title("val top-1 accuracy (%), best checkpoint", fontsize=9)
    for a in axes:
        a.tick_params(labelsize=8, colors=muted)
        a.grid(alpha=0.25)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f">> saved {path}")


def main():
    runs_dir = HERE / "runs"
    os.chdir(ROOT)  # data paths are relative to the project root
    runs, unfinished = collect(runs_dir)
    if unfinished:
        print(f">> not finished (left out): {', '.join(unfinished)}")
    if not runs:
        print(">> no finished runs yet: bash experiments/resnet34/sweep_resnet34.sh")
        return
    evaluate_runs(runs, runs_dir / "eval_cache.pt")
    rows = write_table(runs, HERE / "resnet34_results.csv")
    plot(runs, rows, HERE / "resnet34_results.png")


if __name__ == "__main__":
    main()
