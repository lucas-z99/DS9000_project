"""
CNN training file. Same data, optimizer, early stopping and seeds as the MLP
(NN_Classifier.py); everything that can be shared is imported from there.

    python3 src/CNN_Classifier.py --n1 1024 --n2 512 --seed 1
    python3 src/CNN_Classifier.py --n1 512 --n2 256 --n-blocks 0 --n-front-fc 2 \
        --runs-dir experiments/depth/runs
    python3 src/CNN_Classifier.py --n1 512 --n2 256 --n-blocks 4 --augment    # small augmentation
    python3 src/CNN_Classifier.py --n1 512 --n2 256 --n-blocks 4 --residual \
        --stage-blocks 3,4,6,3                                                 # 35-layer ResNet
"""

import argparse
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from dataloader import (
    DeviceLoader,
    ShardDataset,
    n_labels,
    resolve_class_set,
    run_tag,
)
from NN_Classifier import NN_Classifier, model_checkpoint, resume_file, save_run
from util import get_device, stay_awake

# small augmentation: random rotation (+-5 deg) and whole-pixel shift (+-2 px), applied to a
# random half of the train images; the other half stay exactly as they are. Whole-pixel
# shifts do not blur the strokes (only rotation interpolates), so train images look like
# the sharp val images. Gaussian noise and augmenting every image both made val worse.
AUGMENT = {"rot_deg": 5.0, "shift_px": 2.0, "p": 0.5, "int_shift": True}


def aug_tag(augment):
    """run-name tag: '' (no augmentation) or '_aug'"""
    return "_aug" if augment else ""


def res_tag(residual, stage_blocks, skip):
    """run-name tag: '' (plain conv blocks), '_res' (one ResBlock per stage),
    '_res3463' / '_noskip3463' (ResBlocks per stage, with / without shortcuts)"""
    if not residual:
        return ""
    deep = stage_blocks and set(stage_blocks) != {1}
    if not skip:
        return "_noskip" + ("".join(map(str, stage_blocks)) if deep else "")
    return "_res" + ("".join(map(str, stage_blocks)) if deep else "")


def augment_batch(x, rot_deg, shift_px, p=1.0, int_shift=False):
    """
    Random rotation (+-rot_deg) and translation (+-shift_px), one draw per image. Each image
    is augmented with probability p; the others get the identity transform, which
    grid_sample reproduces exactly (align_corners=False samples the pixel centers).
    int_shift rounds the shift to whole pixels. Runs on the GPU batch. Background is 0, so
    the zero padding of grid_sample fills new borders with blank paper.
    x: (batch, H, W) or (batch, 1, H, W)
    """
    squeeze = x.dim() == 3
    if squeeze:
        x = x.unsqueeze(1)
    b, _, h, w = x.shape

    def uniform(limit):
        return (torch.rand(b, device=x.device) * 2 - 1) * limit

    keep = (torch.rand(b, device=x.device) < p).float()  # 1 = augment this image
    angle = uniform(math.radians(rot_deg)) * keep
    sx, sy = uniform(shift_px) * keep, uniform(shift_px) * keep  # in pixels
    if int_shift:
        sx, sy = sx.round(), sy.round()
    tx, ty = sx * 2 / w, sy * 2 / h  # grid coords run -1..1
    cos, sin = angle.cos(), angle.sin()
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return x.squeeze(1) if squeeze else x


class ResBlock(nn.Module):
    """
    Basic residual block (He et al. 2016): conv3x3 -> BN -> ReLU -> conv3x3 -> BN, added
    to a shortcut, then ReLU. The shortcut is a 1x1 conv + BN where the channel count
    changes (first block of a stage), the identity otherwise.
    skip=False drops the shortcut: the same two conv layers as a plain network (the
    "plain" baseline of He et al.).
    """

    def __init__(self, c_in, c_out, skip=True):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(),
            nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.skip = skip
        if skip and c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=1, bias=False),
                nn.BatchNorm2d(c_out),
            )
        else:
            self.shortcut = nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.body(x)
        if self.skip:
            out = out + self.shortcut(x)
        return self.relu(out)


class CNN_Classifier(nn.Module):
    """
    n_blocks conv blocks + n_front_fc FC layers + the SAME fully connected head as the MLP.

    input 1 x 48 x 48
      -> conv block x n_blocks: [conv3x3 -> BN -> ReLU -> maxpool]
           channels 32 -> 64 -> 128 -> 256 (doubles while height/width halve)
           48x48 -> 24x24 -> 12x12 -> 6x6 -> 3x3
      -> flatten -> BatchNorm1d (only after conv blocks)
      -> front FC x n_front_fc: [Linear(n1) -> BN -> ReLU]   (no dropout, like a conv block)
      -> NN_Classifier head: n1 -> n2 -> n_class (with the same dropout)

    n_blocks=3, n_front_fc=0 (default) is the CNN of the layer-size experiment,
    layer for layer, so its old checkpoints load and the same seed gives the same start.
    n_blocks=0, n_front_fc=0 is the head alone on raw pixels: an MLP, and the shared
    starting point of the depth experiment (add conv blocks vs add FC layers).
    residual=True swaps each conv block for a ResBlock (then maxpool), same channels and
    head: a small ResNet with the same layout.
    stage_blocks (residual only): ResBlocks per stage, before its maxpool. Default one each.
    (3, 4, 6, 3) gives the 32 conv layers of ResNet-34 (+ the 3 FC layers of the head).
    skip=False: the same ResBlocks without their shortcuts (plain deep network).
    """

    channels = (32, 64, 128, 256)  # the first n_blocks are used

    def __init__(
        self,
        n_class,
        image_size,
        n1,
        n2,
        dropout_p=0,
        input_mean=0.0,
        input_std=1.0,
        n_blocks=3,
        n_front_fc=0,
        residual=False,
        stage_blocks=None,
        skip=True,
    ):
        super().__init__()
        stage_blocks = tuple(stage_blocks or (1,) * n_blocks)
        if len(stage_blocks) != n_blocks or (stage_blocks != (1,) * n_blocks and not residual):
            raise ValueError(f"stage_blocks {stage_blocks} needs residual and {n_blocks} stages")
        if not 0 <= n_blocks <= len(self.channels):
            raise ValueError(f"n_blocks must be 0..{len(self.channels)}, got {n_blocks}")
        if n_front_fc < 0:
            raise ValueError(f"n_front_fc must be >= 0, got {n_front_fc}")
        if image_size % 2**n_blocks != 0:
            raise ValueError(
                f"image_size must be a multiple of {2**n_blocks} for {n_blocks} blocks, "
                f"got {image_size}"
            )
        self.n_blocks = n_blocks
        self.n_front_fc = n_front_fc
        self.residual = residual

        # input standardization (computed from the train set, saved with the model).
        # Without it the first BatchNorm sees variance ~1e-4 (near its eps) and
        # val accuracy jumps around wildly in eval mode.
        # b0k0 has no BatchNorm, so it gets the raw pixels, exactly like the MLP:
        # standardizing (std ~0.057) multiplies the input ~17x, which for a plain
        # Linear layer acts like a ~17x larger step size (val acc ~55% instead of the
        # MLP's ~69%). Every other config has a BatchNorm right after its first layer,
        # which cancels the shift and scale, so for them the choice makes no difference.
        if n_blocks == 0 and n_front_fc == 0:
            input_mean, input_std = 0.0, 1.0
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))

        blocks = []
        c_in = 1
        for c_out, n_res in zip(self.channels[:n_blocks], stage_blocks):
            if residual:
                for i in range(n_res):
                    blocks += [ResBlock(c_in if i == 0 else c_out, c_out, skip)]
                blocks += [nn.MaxPool2d(2)]
            else:
                blocks += [
                    nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),  # BN has the bias
                    nn.BatchNorm2d(c_out),
                    nn.ReLU(),
                    nn.MaxPool2d(2),  # halves height and width
                ]
            c_in = c_out
        side = image_size // 2**n_blocks  # one pool per block
        n_flat = c_in * side * side
        # normalize the flattened conv features before the head. Without it the
        # features are large (max ~20) and ~95% of the head's first ReLU units die.
        # eps=1e-2 (not 1e-5): ~60% of features have variance ~1e-6, the default
        # eps blows them up and eval mode breaks.
        # Only after conv blocks: on raw pixels (n_blocks=0) it normalizes every pixel
        # on its own, so a rare stroke on a nearly always blank edge pixel becomes a
        # huge value and training diverges in epoch 2.
        blocks += [nn.Flatten()]
        if n_blocks > 0:
            blocks += [nn.BatchNorm1d(n_flat, eps=1e-2)]
        self.features = nn.Sequential(*blocks)

        # extra FC layers in front of the head (the FC counterpart of a conv block).
        # Empty when n_front_fc = 0: no parameters, no random numbers used.
        front = []
        n_in = n_flat
        for _ in range(n_front_fc):
            front += [nn.Linear(n_in, n1, bias=False), nn.BatchNorm1d(n1), nn.ReLU()]
            n_in = n1
        self.front = nn.Sequential(*front)

        self.head = NN_Classifier(
            n_class=n_class,
            n_input=n_in,
            n1=n1,
            n2=n2,
            dropout_p=dropout_p,
        )

    def forward(self, x):
        if x.dim() == 3:  # (batch, H, W) -> (batch, 1, H, W)
            x = x.unsqueeze(1)
        x = (x - self.input_mean) / self.input_std
        return self.head(self.front(self.features(x)))


def eval_and_log(step, epoch, loss_value, train_acc):
    """
    evaluate and log for dashboard (same as NN_Classifier.py)
    """
    global t
    model.eval()  # eval mode: dropout off, BatchNorm uses running stats
    correct, top5, total = 0, 0, 0
    loss_sum = 0.0
    with torch.no_grad():
        for x, y in val_loader:
            logits = model(x)
            loss_sum += loss_fn(logits, y).item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            top = logits.topk(min(5, logits.size(1)), dim=1).indices
            top5 += (top == y.unsqueeze(1)).any(dim=1).sum().item()
            total += len(y)
    model.train()
    val_acc = correct / total
    val_loss = loss_sum / total
    val_top5 = top5 / total

    now = time.time()
    print(
        f"[{step}] epoch={epoch} loss={loss_value:.3f}, acc={train_acc:.3f}, "
        f"val_loss={val_loss:.3f}, val_acc={val_acc:.3f}, val_top5={val_top5:.3f}, t={now - t:.1f}"
    )
    tb.add_scalar("loss/val", val_loss, step)
    tb.add_scalar("acc/val", val_acc, step)
    tb.add_scalar("acc/val_top5", val_top5, step)
    tb.flush()
    t = now

    return loss_value, val_acc, val_loss, val_top5


if __name__ == "__main__":
    # ---------------------------    RESUME training    ---------------------------

    """
    RESUME = None                           // create a new model
    RESUME = "runs/cnn_12345/model.pt"      // load a model and continue training
    """
    RESUME = None

    # ---------------------------    Dynamic Config    ---------------------------
    # keep these the same as NN_Classifier.py for a fair comparison

    epochs = 200
    lr = 1e-3
    patience_max = 5

    batch_size = 1024
    batch_size_val = 1024
    eval_per = 500  # eval_and_log() every X batches

    # ---------------------------    Fixed Config    ---------------------------

    image_size = 48
    n1 = 1024  # head layer size (same meaning as the MLP)
    n2 = 512
    dropout_p = 0.3  # in the head only, same as the MLP
    n_blocks = 3  # conv blocks (0..4)
    n_front_fc = 0  # extra FC layers (width n1) between the conv part and the head
    residual = False  # ResNet-style blocks instead of plain conv blocks
    stage_blocks = None  # residual only: ResBlocks per stage, e.g. (3, 4, 6, 3); None = 1 each
    skip = True  # residual only: False removes the shortcuts
    augment = None  # None, or AUGMENT: small random rotation / shift on train batches
    seed = 1
    use_class_set = None
    runs_dir = "runs"  # each run gets a folder in here

    # ---------------------------    command line    ---------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument("--n1", type=int)
    parser.add_argument("--n2", type=int)
    parser.add_argument("--n-blocks", type=int)
    parser.add_argument("--n-front-fc", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--runs-dir")
    parser.add_argument("--residual", action="store_true", help="ResNet-style blocks")
    parser.add_argument(
        "--stage-blocks", help="ResBlocks per stage, comma separated, e.g. 3,4,6,3 (ResNet-34)"
    )
    parser.add_argument("--no-skip", action="store_true", help="ResBlocks without shortcuts")
    parser.add_argument("--augment", action="store_true", help=f"augment train batches: {AUGMENT}")
    args = parser.parse_args()
    residual = residual or args.residual
    if args.stage_blocks:
        stage_blocks = tuple(int(v) for v in args.stage_blocks.split(","))
    skip = skip and not args.no_skip
    if args.augment:
        augment = AUGMENT
    n1 = args.n1 if args.n1 is not None else n1
    n2 = args.n2 if args.n2 is not None else n2
    n_blocks = args.n_blocks if args.n_blocks is not None else n_blocks
    n_front_fc = args.n_front_fc if args.n_front_fc is not None else n_front_fc
    seed = args.seed if args.seed is not None else seed
    epochs = args.epochs if args.epochs is not None else epochs
    runs_dir = args.runs_dir if args.runs_dir is not None else runs_dir

    # ---------------------------    load model    ---------------------------

    t0 = t = time.time()
    device = get_device()
    print(f">> Device:  {device}")
    label_n = n_labels()
    if RESUME is None:
        class_ids = resolve_class_set(use_class_set, label_n)
        n_class = label_n if class_ids is None else len(class_ids)
        run_dir = Path(runs_dir) / (
            f"cnn_{image_size}_{run_tag(class_ids, label_n)}_b{n_blocks}k{n_front_fc}"
            f"{res_tag(residual, stage_blocks, skip)}{aug_tag(augment)}_"
            f"{n1}-{n2}_s{seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        model_path = run_dir / "model.pt"
        next_epoch, step, best_val_loss = 0, 0, None
        torch.manual_seed(seed)
        stats = ShardDataset("train", image_size=image_size, class_set=class_ids)
        sample = DeviceLoader(stats, 200_000, False, device, flatten=False)
        x_mean, x_std = (lambda x: (x.mean().item(), x.std().item()))(next(iter(sample))[0])
        del stats, sample
        model = CNN_Classifier(
            n_class,
            image_size,
            n1,
            n2,
            dropout_p,
            x_mean,
            x_std,
            n_blocks=n_blocks,
            n_front_fc=n_front_fc,
            residual=residual,
            stage_blocks=stage_blocks,
            skip=skip,
        ).to(device)
        raw = n_blocks == 0 and n_front_fc == 0
        print(
            f">> Input:   mean={model.input_mean.item():.4f}, std={model.input_std.item():.4f}"
            + ("  (raw pixels, like the MLP)" if raw else "")
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        patience = patience_max
        print("\n------------------   NEW CNN MODEL   ------------------")
    else:
        model_path = resume_file(RESUME)
        run_dir = model_path.parent
        saved = torch.load(model_path, map_location="cpu", weights_only=False)
        n_class, image_size = saved["n_class"], saved["image_size"]
        n1, n2, dropout_p = saved["n1"], saved["n2"], saved["dropout_p"]
        class_ids = resolve_class_set(saved.get("class_set"), label_n)
        seed = saved.get("seed", seed)
        torch.manual_seed(seed + saved["epoch"])
        next_epoch, step = saved["epoch"], saved["step"]
        patience = saved.get("patience", patience_max)
        patience_max = saved.get("patience_max", patience_max)
        best_val_loss = saved.get("best_val_loss")
        n_blocks = saved.get("n_blocks", 3)  # older checkpoints: 3 blocks, no front FC
        n_front_fc = saved.get("n_front_fc", 0)
        residual = saved.get("residual", False)
        stage_blocks = saved.get("stage_blocks")
        skip = saved.get("skip", True)
        augment = saved.get("augment")
        model = CNN_Classifier(
            n_class,
            image_size,
            n1,
            n2,
            dropout_p,
            n_blocks=n_blocks,
            n_front_fc=n_front_fc,
            residual=residual,
            stage_blocks=stage_blocks,
            skip=skip,
        )
        model.load_state_dict(saved["model"])
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        optimizer.load_state_dict(saved["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        print("\n------------------   RESUME CNN   ------------------")

    loss_fn = nn.CrossEntropyLoss()
    n_input = image_size * image_size
    n_params = sum(p.numel() for p in model.parameters())

    print(f">> Path:    {model_path}")
    print(
        f">> Config:  {n_class=}, {n_blocks=}, {n_front_fc=}, {residual=}, {stage_blocks=}, {skip=}, "
        f"{n1=}, {n2=}, {dropout_p=}, {seed=}"
    )
    print(f">> Augment: {augment}")
    print(f">> Params:  {n_params:,}")
    print(f">> Model:\n{model}\n")

    # ---------------------------    load dataset    ---------------------------
    # same loader as the MLP, but keep the 2D image (no flatten)
    dataset = ShardDataset("train", image_size=image_size, class_set=class_ids)
    loader = DeviceLoader(dataset, batch_size, True, device, flatten=False)
    val_set = ShardDataset("val", image_size=image_size, class_set=class_ids)
    val_loader = DeviceLoader(val_set, batch_size_val, False, device, flatten=False)

    tb = SummaryWriter(run_dir)
    train_loss = val_acc = val_loss = val_top5 = None
    finished = False

    # ---------------------------    training loop    ---------------------------
    print(">> Training start:")
    print(f'(to stop after this epoch, create a "STOP" file in: {run_dir})\n')

    def checkpoint_args():
        checkpoint = model_checkpoint(
            model,
            optimizer,
            n_class,
            class_ids,
            image_size,
            n_input,
            n1,
            n2,
            batch_size,
            batch_size_val,
            dropout_p,
            step,
            next_epoch,
            train_loss,
            val_acc,
            val_loss,
            val_top5,
            patience,
            patience_max,
            best_val_loss,
            finished,
        )
        checkpoint["seed"] = seed
        checkpoint["model_type"] = "cnn"
        checkpoint["n_blocks"] = n_blocks
        checkpoint["n_front_fc"] = n_front_fc
        checkpoint["residual"] = residual
        checkpoint["stage_blocks"] = stage_blocks
        checkpoint["skip"] = skip
        checkpoint["augment"] = augment
        checkpoint["n_params"] = n_params
        return checkpoint

    def write_progress(write_model):
        save_run(run_dir, model_path, checkpoint_args(), write_model)

    with stay_awake():
        try:
            write_progress(False)
            for epoch in range(next_epoch, next_epoch + epochs):
                last_logged = None
                for x, y in loader:
                    if augment:  # train batches only; val stays clean
                        x = augment_batch(x, **augment)
                    optimizer.zero_grad()
                    y_hat = model(x)
                    loss = loss_fn(y_hat, y)
                    loss.backward()
                    optimizer.step()

                    loss_value = loss.item()
                    train_acc = (y_hat.argmax(dim=1) == y).float().mean().item()
                    tb.add_scalar("loss/train", loss_value, step)
                    tb.add_scalar("acc/train", train_acc, step)
                    tb.add_scalar("lr", lr, step)
                    if step % eval_per == 0:
                        train_loss, val_acc, val_loss, val_top5 = eval_and_log(
                            step, epoch, loss_value, train_acc
                        )
                        last_logged = step
                    step += 1

                if last_logged != step - 1:
                    train_loss, val_acc, val_loss, val_top5 = eval_and_log(
                        step - 1, epoch, loss_value, train_acc
                    )
                next_epoch = epoch + 1

                # patience. one epoch, one count. (same rule as the MLP)
                if best_val_loss is None or val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience = patience_max
                    torch.save(checkpoint_args(), run_dir / "best.pt")
                    print(f">> Best val_loss={best_val_loss:.3f}, saved best.pt")
                else:
                    patience -= 1

                write_progress(False)
                if patience <= 0:
                    print(f">> Patience {patience_max} reached, STOP training")
                    break

                stop_file = run_dir / "STOP"
                if stop_file.is_file():
                    stop_file.unlink()
                    print(">> STOP found, ending...")
                    break

            finished = True
        finally:
            write_progress(True)
            tb.close()

    print(f"Total t={(time.time() - t0) / 60:.1f} min")
