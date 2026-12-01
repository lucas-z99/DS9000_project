# Handwritten Chinese Character Recognition (DS9000 project)

Classifying isolated handwritten Chinese characters from CASIA-HWDB1.1 (3,922 classes) with
fully connected networks (MLP) and convolutional networks (CNN), trained from scratch in PyTorch.
The experiments ask what makes the CNN better than the MLP: more width, more depth, or the
convolution itself, and whether small data augmentation or residual blocks help on writers the
model has never seen.


## Setup

Python 3.9+ with PyTorch, NumPy, Pillow, Matplotlib and TensorBoard:

    pip install torch numpy pillow matplotlib tensorboard

Training picks the fastest device on its own: CUDA, then Apple MPS, then CPU. The whole split
(about 2 GB at 48x48) is loaded onto that device once, so an epoch needs no disk reads.

Run every command from the project folder (`DS9000_project/`); the scripts are in `src/` and
find `data/` from there.


## Data

Download HWDB1.1 from [Hugging Face](https://huggingface.co/datasets/OrkaZeta/HWDB1/tree/main)
([TrainPart1](https://huggingface.co/datasets/OrkaZeta/HWDB1/resolve/main/Gnt1.1TrainPart1.zip),
[TrainPart2](https://huggingface.co/datasets/OrkaZeta/HWDB1/resolve/main/Gnt1.1TrainPart2.zip),
[Test](https://huggingface.co/datasets/OrkaZeta/HWDB1/resolve/main/Gnt1.1Test.zip)) and unzip into:

```text
DS9000_project/
└── data/
    └── raw_dataset/
        ├── HWDB1.1trn_gnt/   240 writers, one .gnt file each
        └── HWDB1.1tst_gnt/    60 writers
```

The data has 3,922 classes: 3,755 Chinese characters and 167 other symbols (digits, letters,
punctuation; 11 of their GBK codes do not decode to a readable character). The class order is in
`data/label_to_class.txt`. Splits are made **by writer**, never by sample, so validation and
test writers are people the model has never seen:

| split | writers | samples | source |
|---|---:|---:|---|
| train | 220 | 860,551 | official training writers, minus the 20 below |
| val | 20 | 78,128 | picked from the training writers with `random.seed(42)`, listed in `data/val_set.txt` |
| test | 60 | 234,228 | official test writers |

The validation set is used for early stopping, for keeping the best checkpoint and for choosing
model sizes. The test set is kept for the final numbers only.

### Prepare

    python3 src/a1_prepare_data.py

Each character (largest raw image 215x253, see `figures/image-dim-plot.png`) is centered on a
white 256x256 canvas, which keeps its aspect ratio, then box-resized to 128, 96, 64, 48, 32 and
24 pixels. The result is one shard per writer in `data/prepared/<size>/<split>/`: `x_<writer>.npy`
(images, uint8), `y_<writer>.npy` (class ids) and `w_<writer>.npy` (writer). The models read
`1 - pixel / 255`, so ink is high and paper is 0. All experiments use 48x48 (see *Image size*).

Helpers: `src/a0_eyeball_image_dim.py` plots the raw image sizes, and `src/a2_check_shard.py`
saves one writer's characters as PNG files in `debug/` (set `writer` and `image_size` at the top).


## Models

Both models share the same classifier head and training setup, so they differ only in what sits
in front of the head.

- **MLP** (`src/NN_Classifier.py`): flattened 48x48 image -> Linear(n1) -> ReLU -> Dropout ->
  Linear(n2) -> ReLU -> Dropout -> Linear(3,922). Dropout 0.3.
- **CNN** (`src/CNN_Classifier.py`): `n_blocks` conv blocks [conv 3x3 -> BatchNorm -> ReLU ->
  max-pool 2], channels 32, 64, 128, 256 -> flatten -> BatchNorm -> optional `n_front_fc` extra
  FC layers [Linear(n1) -> BatchNorm -> ReLU] -> the same head as the MLP.
  - `--residual` replaces each conv block by residual blocks (two conv 3x3 + a shortcut);
    `--stage-blocks 3,4,6,3` sets how many per stage, and `--no-skip` removes the shortcuts.
  - `--augment` randomly rotates (±5°) and shifts (±2 whole pixels) half of the training
    images; the other half stay unchanged. Validation images are never augmented.
  - With 0 blocks and 0 extra layers the CNN is exactly the MLP (same weights, same results).

**Training** (both): Adam, learning rate 1e-3, batch 1024, up to 200 epochs. The validation set
is scored every 500 steps and at the end of each epoch. Training stops after 5 epochs without a
lower validation loss.

    python3 src/NN_Classifier.py --n1 1024 --n2 512 --seed 1
    python3 src/CNN_Classifier.py --n1 512 --n2 256 --n-blocks 4 --seed 1
    python3 src/CNN_Classifier.py --n1 512 --n2 256 --n-blocks 0 --n-front-fc 2 --seed 1
    python3 src/CNN_Classifier.py --n1 512 --n2 256 --n-blocks 4 --augment --seed 1

Each run gets a folder (in `runs/`, or `--runs-dir`) with:

- `config_preview.json`: settings and progress; `"finished": true` once the run ended
- `best.pt`: the checkpoint with the lowest validation loss (used for every result)
- `model.pt`: the last epoch
- TensorBoard logs

To stop a run after the current epoch, create an empty file named `STOP` in its folder. To
continue a run, set `RESUME` at the top of the training script to its `model.pt`.


## Experiments

Each experiment keeps its sweep script, runs and results in one folder under `experiments/`. All
use 3 seeds per setting and report mean ± standard deviation. Sweeps skip finished runs, so they
can be stopped and restarted.

| folder | question | settings | reproduce |
|---|---|---|---|
| `layer_size/` | Does a wider head help, and can a wide MLP catch up with a CNN? | heads 128-64 to 4096-2048, MLP and 3-block CNN | `bash experiments/layer_size/sweep_mlp.sh`, `sweep_cnn.sh`, then `python3 experiments/layer_size/plot_layer_size.py` |
| `depth/` | Is adding a conv block worth more than adding an FC layer? | 512-256 head plus 0-4 conv blocks or 0-3 FC layers | `bash experiments/depth/sweep_depth.sh`, then `python3 experiments/depth/summarize_depth.py` |
| `augmentation/` | Does small augmentation help the best CNN? | 4 conv blocks: plain, `--augment` | `bash experiments/augmentation/sweep_augmentation.sh`, then `python3 experiments/augmentation/summarize_augmentation.py` |

Results (`*_results.csv` and `*_results.png`) are written next to each script. Main validation
results so far:

- **Width**: the best MLP reaches 75.7% top-1 (1024-512, 4.9M parameters), and wider MLPs do
  worse. The smallest CNN already reaches 79.9% (0.96M parameters); the best CNN, 86.6%.
- **Depth** (Chinese characters): from the MLP's 69.1%, conv blocks give 80.5, 85.3, 86.7 and
  87.7%. FC layers give 75.9, 75.4 and 73.7%. At the same number of layers, conv leads by 4.7 to
  13.1 points, with fewer parameters.
- `depth/char_gain.csv` lists, per character, the accuracy without and with conv blocks.
- `depth/runs_b0k0_standardized/` keeps a first version of the MLP baseline that standardized
  the input. Without BatchNorm to absorb it, this cost about 15 points, so the baseline now uses
  raw pixels.

Only `config_preview.json`, the TensorBoard logs and a few `best.pt` files are in git; the
other model files stay local.


## Evaluation

- `src/evaluate.py`: set `RESUME` (a `best.pt`) and `testset_name` (`val` or `test`) at the top,
  then run. Writes `eval_result_<run>_<split>.csv` next to the experiment, one row per Chinese
  character, worst first. Works for MLP and CNN checkpoints.
- `src/ablate.py`: switches off one first-layer unit of an MLP at a time and records
  per-character accuracy on the validation set (`ablation_layer1.csv` / `.pt`; the first
  results are in `archive/`).
- TensorBoard curves for every run: `tensorboard --logdir experiments`, then open
  http://localhost:6006/.


## Image size

48x48 was chosen from a short study on 200 classes (classes 1000-1199) with the MLP, comparing
inputs from 24 to 128 pixels (`figures/size-study-y200.png`). Larger inputs give the first layer
more weights to fit the same characters: the 128-pixel model's validation loss starts rising
early, while 64 overfits later and 48 not within the run. Inputs of 24 and 32 pixels learn more
slowly and reach a lower validation accuracy. 48 is the largest size that does not overfit early.

<img src="./figures/size-study-y200.png" alt="Validation curves for input sizes 24 to 128" width="700">


## Code style

Formatted and linted with [ruff](https://docs.astral.sh/ruff/) (settings in `ruff.toml`):

    ruff format .
    ruff check .


## Layout

```text
README.md  ruff.toml  .gitignore
src/                        all code; run as python3 src/<script>.py from the project folder
  a0_eyeball_image_dim.py   raw image sizes
  a1_prepare_data.py        raw .gnt files -> data/prepared/<size>/<split>/ shards, val split
  a2_check_shard.py         save one writer's characters as images
  dataloader.py             shard dataset and the on-device batch loader
  NN_Classifier.py          MLP model and training
  CNN_Classifier.py         CNN model (conv / residual blocks, augmentation) and training
  models.py                 builds either model from a checkpoint's settings
  evaluate.py               per-character results of one checkpoint
  ablate.py                 MLP hidden-unit ablation
  util.py                   device choice, keep-awake
data/                       label_to_class.txt, val_set.txt; raw_dataset/ and prepared/ (not in git)
experiments/                one folder per experiment (scripts, runs, results)
figures/                    figures used above
docs/                       proposal, rubric, proposal feedback, data download notes
archive/                    early results (first MLP runs, ablation, brain-poke sheet), scratch
```
