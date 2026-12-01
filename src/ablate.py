import csv
import time

import torch

from a1_prepare_data import CLASS_DICT_DIR
from evaluate import count_correct, load_loader, load_model, make_ablate_hook

# ----------------    can I poke your brain?    ----------------

# The copies in archive/ (ablation_layer1.pt / .csv) came from an earlier 512-unit MLP run that
# is no longer in the repo; this is the closest model kept (MLP 512-256, seed 1). Re-running
# writes new ones to the project folder.
RESUME = "experiments/layer_size/runs/48_3922_512-256_s1_20261124_162311/best.pt"
SPLIT = "val"
CN_begin = 155  # before this are symbols and letters
LAYER = 1  # model.model[1] = first ReLU

if __name__ == "__main__":
    model, cfg = load_model(RESUME)
    n_class, n_units = cfg["n_class"], cfg["n1"]
    if cfg["model_type"] != "mlp":
        raise ValueError("ablate.py pokes the MLP hidden units; cnn not supported yet")
    loader = load_loader(SPLIT, cfg)
    c_dict = CLASS_DICT_DIR.read_text(encoding="utf-8").splitlines()

    print("[Notice] Baseline...")
    base = count_correct(model, loader, n_class)

    print("[Warning] Brain poking...")
    table = torch.zeros(n_class, n_units, dtype=torch.long)
    for unit in range(n_units):
        t0 = time.time()
        handle = model.model[LAYER].register_forward_hook(make_ablate_hook(unit))
        try:
            table[:, unit] = count_correct(model, loader, n_class)
        finally:
            handle.remove()
        print(f"unit {unit + 1}/{n_units}  {time.time() - t0:.1f}s", flush=True)

    torch.save({"base": base, "table": table}, f"ablation_layer{LAYER}.pt")

    with open(f"ablation_layer{LAYER}.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "char", "base"] + [f"u{u}" for u in range(n_units)])
        writer.writerow(
            ["", "TOTAL", int(base[CN_begin:].sum())] + table[CN_begin:].sum(dim=0).tolist()
        )
        for i in range(CN_begin, n_class):
            writer.writerow([i, c_dict[i], int(base[i])] + table[i].tolist())
