"""
Summarize the depth experiment: one table, one figure, one per-character table.

    python3 experiments/depth/summarize_depth.py

Reads
  experiments/depth/runs/cnn_*                           the new runs (see sweep_depth.sh)
  experiments/layer_size/runs/cnn_48_3922_512-256_s*     reused as 3 conv blocks (b3k0)
Writes (next to this file)
  depth_results.csv   one row per config, mean / std over seeds
  depth_results.png   val accuracy vs number of layers: "+ conv" line vs "+ FC" line
  char_gain.csv       per Chinese character: accuracy with 0 vs 3 conv blocks (and 3 FC layers)

Each best.pt is evaluated once, dropout off: on the val set (Chinese-only accuracy,
per-character counts) and on the first 20 train writers (train accuracy, for the
train - val gap). Cached in experiments/depth/runs/eval_cache.pt, so re-running is fast.
Works with a half-finished sweep: configs without finished runs are left out.
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a1_prepare_data import CLASS_DICT_DIR  # noqa: E402
from dataloader import DeviceLoader, ShardDataset  # noqa: E402
from evaluate import DEVICE, CN_begin, load_model  # noqa: E402

HEAD = (512, 256)  # the head every model in this experiment shares
HEAD_LAYERS = 3  # n1, n2 and the output layer
# (line, n_blocks, n_front_fc). The base point b0k0 starts both lines.
CONFIGS = [
    ("base", 0, 0),
    ("conv", 1, 0),
    ("conv", 2, 0),
    ("conv", 3, 0),
    ("conv", 4, 0),
    ("fc", 0, 1),
    ("fc", 0, 2),
    ("fc", 0, 3),
]


# ---------------------------------   read runs   ---------------------------------


def run_info(run_dir, source):
    """numbers of one finished run (best.pt = lowest val loss). None if not finished."""
    cfg_path, best_path = run_dir / "config_preview.json", run_dir / "best.pt"
    if not cfg_path.is_file() or not best_path.is_file():
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not cfg.get("finished"):
        return None
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    started = datetime.strptime("_".join(run_dir.name.split("_")[-2:]), "%Y%m%d_%H%M%S")
    return {
        "run": run_dir.name,
        "dir": run_dir,
        "source": source,
        "model_type": best.get("model_type", "mlp"),
        "n_blocks": best.get("n_blocks", 3),  # older cnn checkpoints: 3 blocks
        "n_front_fc": best.get("n_front_fc", 0),
        "residual": best.get("residual", False),
        "augment": best.get("augment"),
        "head": (best["n1"], best["n2"]),
        "class_set": best.get("class_set"),
        "n_class": best["n_class"],
        "image_size": best["image_size"],
        "seed": best.get("seed"),
        "params": best["n_params"],
        "val_loss": best["val_loss"],
        "val_acc": best["val_acc"],
        "val_top5": best["val_top5"],
        "best_epoch": best["epoch"],
        "best_step": best["step"],
        "stop_epoch": cfg["epoch"],
        "minutes": (cfg_path.stat().st_mtime - started.timestamp()) / 60,
    }


def collect(runs_dir, reuse_dir):
    """finished runs of this experiment + the reused 3-block CNNs, and names of unfinished ones"""
    found, unfinished = [], []
    sources = [
        (runs_dir, "cnn_*", "depth"),
        (reuse_dir, f"cnn_48_*_{HEAD[0]}-{HEAD[1]}_s*", "layer_size"),
    ]
    for folder, pattern, source in sources:
        for d in sorted(Path(folder).glob(pattern)):
            if not d.is_dir():
                continue
            info = run_info(d, source)
            if info is None:
                unfinished.append(d.name)
            elif (info["model_type"], info["head"], info["class_set"]) == (
                "cnn",
                HEAD,
                None,
            ) and not (info["residual"] or info["augment"]):  # plain conv blocks, no augmentation
                found.append(info)
    return found, unfinished


def group_runs(runs):
    """{(n_blocks, n_front_fc): [runs]} and the b3k0 reproduce-check runs"""
    groups, check = {}, []
    for r in runs:
        key = (r["n_blocks"], r["n_front_fc"])
        if key == (3, 0) and r["source"] == "depth":
            check.append(r)  # compared with the layer-size runs, not averaged in
        else:
            groups.setdefault(key, []).append(r)
    if (3, 0) not in groups and check:  # layer-size runs not on this computer
        groups[(3, 0)], check = check, []
    return groups, check


# ---------------------------------   evaluate   ---------------------------------


TRAIN_WRITERS = 20  # train accuracy is measured on the first 20 train writers (same size as val)


def per_class_counts(model, loader, n):
    correct = torch.zeros(n, dtype=torch.long)
    appear = torch.zeros(n, dtype=torch.long)
    with torch.no_grad():
        for x, y in loader:
            pred = model(x).argmax(dim=1)
            appear += torch.bincount(y, minlength=n).cpu()
            correct += torch.bincount(y[pred == y], minlength=n).cpu()
    return correct, appear


def evaluate_runs(runs, cache_path):
    """
    For every best.pt, in eval mode (dropout off):
      per-class correct / total on val, and accuracy on a fixed part of the train set
      (the train accuracy logged during training has dropout on, so it reads too low).
    Cached by best.pt file time.
    """
    cache = torch.load(cache_path, weights_only=False) if cache_path.is_file() else {}

    def stale(r):
        entry = cache.get(r["run"], {})
        return (
            entry.get("mtime") != (r["dir"] / "best.pt").stat().st_mtime
            or "train_correct" not in entry
        )

    todo = [r for r in runs if stale(r)]
    if todo:
        print(f">> evaluating {len(todo)} model(s) on val + part of train (cached for next time)")
        image_size = todo[0]["image_size"]
        val_loader = DeviceLoader(
            ShardDataset("val", image_size=image_size), 1024, False, DEVICE, flatten=False
        )
        train_part = ShardDataset("train", image_size=image_size)
        train_part.index = train_part.index[
            train_part.index[:, 0] < TRAIN_WRITERS
        ]  # first 20 shards
        train_loader = DeviceLoader(train_part, 1024, False, DEVICE, flatten=False)
        for r in todo:
            model, _ = load_model(r["dir"] / "best.pt")
            correct, appear = per_class_counts(model, val_loader, r["n_class"])
            train_correct, train_appear = per_class_counts(model, train_loader, r["n_class"])
            cache[r["run"]] = {
                "mtime": (r["dir"] / "best.pt").stat().st_mtime,
                "correct": correct,
                "appear": appear,
                "train_correct": train_correct.sum().item(),
                "train_total": train_appear.sum().item(),
            }
            print(
                f"   {r['run']}: val acc={correct.sum().item() / appear.sum().item():.4f}, "
                f"train acc={train_correct.sum().item() / train_appear.sum().item():.4f}"
            )
            del model
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, cache_path)

    cn = slice(CN_begin, None)
    for r in runs:
        entry = cache[r["run"]]
        r["correct"], r["appear"] = entry["correct"], entry["appear"]
        r["val_acc_cn"] = r["correct"][cn].sum().item() / r["appear"][cn].sum().item()
        r["train_acc"] = entry["train_correct"] / entry["train_total"]


# ---------------------------------   outputs   ---------------------------------


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def build_rows(groups):
    rows = {}
    for line, b, k in CONFIGS:
        runs = groups.get((b, k))
        if not runs:
            continue
        row = {
            "line": line,
            "n_blocks": b,
            "n_front_fc": k,
            "layers": HEAD_LAYERS + b + k,
            "params_M": round(runs[0]["params"] / 1e6, 2),
            "seeds": " ".join(str(r["seed"]) for r in sorted(runs, key=lambda r: r["seed"] or 0)),
        }
        for key in (
            "val_acc_cn",
            "val_acc",
            "val_top5",
            "val_loss",
            "train_acc",
            "best_epoch",
            "stop_epoch",
            "minutes",
        ):
            row[f"{key}_mean"], row[f"{key}_std"] = mean_std([r.get(key) for r in runs])
        tr, va = row["train_acc_mean"], row["val_acc_mean"]
        row["gap_mean"] = tr - va if tr is not None else None  # train acc - val acc
        rows[(b, k)] = row

    for (b, k), row in rows.items():  # gain over the previous point on the same line
        prev = (b - 1, 0) if b > 0 else (0, k - 1) if k > 0 else None
        if prev in rows:
            row["gain_vs_prev"] = row["val_acc_cn_mean"] - rows[prev]["val_acc_cn_mean"]
    return list(rows.values())


COLUMNS = [
    "line",
    "n_blocks",
    "n_front_fc",
    "layers",
    "params_M",
    "seeds",
    "val_acc_cn_mean",
    "val_acc_cn_std",
    "gain_vs_prev",
    "val_acc_mean",
    "val_acc_std",
    "val_top5_mean",
    "val_loss_mean",
    "val_loss_std",
    "train_acc_mean",
    "gap_mean",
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
        f"\n{'config':8s} {'layers':>6s} {'params':>7s} {'seeds':>6s} {'acc(CN)':>14s} "
        f"{'gain':>7s} {'train-val':>9s} {'epochs':>6s} {'min':>5s}"
    )
    for r in rows:
        gain = f"{r['gain_vs_prev'] * 100:+.2f}" if r.get("gain_vs_prev") is not None else ""
        gap = f"{r['gap_mean'] * 100:.1f}" if r.get("gap_mean") is not None else ""
        print(
            f"b{r['n_blocks']}k{r['n_front_fc']:<5d} {r['layers']:6d} {r['params_M']:6.2f}M "
            f"{len(r['seeds'].split()):6d} "
            f"{r['val_acc_cn_mean'] * 100:7.2f} ± {r['val_acc_cn_std'] * 100:4.2f} "
            f"{gain:>7s} {gap:>9s} {r['best_epoch_mean']:6.0f} {r['minutes_mean']:5.0f}"
        )
    print(f">> saved {path}")


def plot(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    # same colors in every figure of the report: conv = blue, FC / MLP = orange
    for line, label, marker, color in (
        ("conv", "+ conv blocks", "o", "#2a78d6"),
        ("fc", "+ FC layers (width 512)", "s", "#eb6834"),
    ):
        points = sorted((r for r in rows if r["line"] in ("base", line)), key=lambda r: r["layers"])
        if len(points) < 2:
            continue
        x = [r["layers"] for r in points]
        y = [r["val_acc_cn_mean"] * 100 for r in points]
        err = [r["val_acc_cn_std"] * 100 for r in points]
        ax.errorbar(
            x, y, yerr=err, marker=marker, ms=6, lw=1.5, capsize=3, color=color, label=label
        )
        for r, xi, yi in zip(points, x, y):
            if r["line"] != "base":
                ax.annotate(
                    f"{r['params_M']:.1f}M",
                    (xi, yi),
                    textcoords="offset points",
                    xytext=(6, -12),
                    fontsize=8,
                    color="gray",
                )
    base = [r for r in rows if r["line"] == "base"]
    if base:
        ax.annotate(
            f"start: head only\n{base[0]['params_M']:.1f}M",
            (3, base[0]["val_acc_cn_mean"] * 100),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
            color="gray",
        )
    ax.set_xlabel("number of weight layers (the 512-256 head counts 3)")
    ax.set_ylabel("val accuracy, Chinese characters (%)")
    ax.set_title("Adding conv layers vs adding FC layers (mean ± std over seeds)")
    ax.set_xticks(range(HEAD_LAYERS, HEAD_LAYERS + 5))
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:  # nothing to label before both lines have 2 points
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f">> saved {path}")


def char_gain(groups, path):
    """per Chinese character: accuracy pooled over seeds, 0 vs 3 conv blocks (and 3 FC layers)"""
    if (0, 0) not in groups or (3, 0) not in groups:
        print(">> char_gain.csv skipped (needs b0k0 and b3k0 runs)")
        return

    def pooled_acc(key):
        runs = groups.get(key)
        if not runs:
            return None
        correct = sum(r["correct"] for r in runs).double()
        appear = sum(r["appear"] for r in runs).double()
        return correct / appear.clamp(min=1)

    labels = CLASS_DICT_DIR.read_text(encoding="utf-8").splitlines()
    a0, a3, fc3 = pooled_acc((0, 0)), pooled_acc((3, 0)), pooled_acc((0, 3))
    rows = []
    for i in range(CN_begin, len(a0)):
        row = [
            i,
            labels[i],
            round(a0[i].item(), 3),
            round(a3[i].item(), 3),
            round((a3[i] - a0[i]).item(), 3),
        ]
        if fc3 is not None:
            row += [round(fc3[i].item(), 3), round((fc3[i] - a0[i]).item(), 3)]
        rows.append(row)
    rows.sort(key=lambda r: -r[4])  # biggest gain from conv first

    header = ["label", "char", "acc_b0", "acc_b3", "gain_conv"]
    if fc3 is not None:
        header += ["acc_k3", "gain_fc"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    top = " ".join(f"{r[1]}({r[2]:.2f}->{r[3]:.2f})" for r in rows[:12])
    print(f">> biggest gain from 3 conv blocks: {top}")
    print(f">> saved {path}")


# ---------------------------------   main   ---------------------------------


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", default=HERE / "runs", type=Path, help="runs of this experiment")
    parser.add_argument(
        "--reuse",
        default=ROOT / "experiments/layer_size/runs",
        type=Path,
        help="where the 3-block CNN 512-256 runs are",
    )
    parser.add_argument("--out", default=HERE, type=Path, help="folder for the csv / png outputs")
    args = parser.parse_args()
    runs_dir, reuse_dir, out_dir = args.runs.resolve(), args.reuse.resolve(), args.out.resolve()
    os.chdir(ROOT)  # data paths (data/prepared/, data/label_to_class.txt) are relative to the root

    runs, unfinished = collect(runs_dir, reuse_dir)
    if unfinished:
        print(f">> not finished (left out): {', '.join(unfinished)}")
    if not runs:
        print(">> no finished runs yet. Start the sweep:  bash experiments/depth/sweep_depth.sh")
        return
    evaluate_runs(runs, runs_dir / "eval_cache.pt")

    groups, check = group_runs(runs)
    rows = build_rows(groups)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_table(rows, out_dir / "depth_results.csv")
    plot(rows, out_dir / "depth_results.png")
    char_gain(groups, out_dir / "char_gain.csv")

    for r in check:  # same config + seed as a layer-size run: should land close
        ref = [g for g in groups.get((3, 0), []) if g["seed"] == r["seed"]]
        if ref:
            diff = (r["val_acc_cn"] - ref[0]["val_acc_cn"]) * 100
            print(
                f">> reproduce check b3k0 seed {r['seed']}: {r['val_acc_cn'] * 100:.2f}% "
                f"vs layer-size {ref[0]['val_acc_cn'] * 100:.2f}% ({diff:+.2f})"
            )


if __name__ == "__main__":
    main()
